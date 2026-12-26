"""Write model/voice.bin, the weights of the network that finds voices.

    python tools/export_voice.py Kim_Vocal_2.onnx model/voice.bin tests/data/voice.bin
    python tools/export_voice.py UVR_MDXNET_2_9682.onnx model/voice-small.bin tests/data/voice-small.bin

Reads the ONNX file directly. The format of the result is the one described in
export_weights.py. The last file holds reference output for the Rust tests
(needs onnxruntime): every 13th bin for the input made by ``example``.
"""
import struct
import sys
import numpy as np

FRAMES, EPS = 256, 1e-5


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << s
        s += 7
        if c < 128:
            return r, i


def fields(b):
    """Splits a protobuf message into (field number, value)."""
    i = 0
    while i < len(b):
        t, i = varint(b, i)
        if t & 7 == 0:
            v, i = varint(b, i)
            yield t >> 3, v
        else:
            n, i = varint(b, i) if t & 7 == 2 else ({1: 8, 5: 4}[t & 7], i)
            yield t >> 3, b[i:i + n]
            i += n


def read(data):
    """Returns the layers and the weights; the weights are views into `data`."""
    graph = next(v for f, v in fields(memoryview(data)) if f == 7)
    layers, weights = [], {}
    for f, v in fields(graph):
        if f == 1:
            q = list(fields(v))
            op = next(bytes(w).decode() for k, w in q if k == 4)
            layers.append((op, [bytes(w).decode() for k, w in q if k == 1]))
        elif f == 5:
            shape, raw, name = [], None, ""
            for k, w in fields(v):
                if k == 1:
                    i = 0
                    while not isinstance(w, int) and i < len(w):
                        d, i = varint(w, i)
                        shape.append(d)
                    if isinstance(w, int):
                        shape.append(w)
                elif k == 2:
                    assert w == 1, "only 32-bit floats are expected"
                elif k == 8:
                    name = bytes(w).decode()
                elif k == 9:
                    raw = w
            weights[name] = np.frombuffer(raw, "<f4").reshape(shape)
    return layers, weights


def example(bins, frames):
    n = 4 * bins * frames
    x = (np.arange(n, dtype=np.int64) * 7919 % 10007).astype(np.float32) / 10007 - 0.5
    fall = 20 / (1 + np.arange(bins, dtype=np.float32) / 32)
    return x.reshape(1, 4, bins, frames) * fall[None, None, :, None]


def main():
    src, dst, fixture = sys.argv[1:]
    data = bytearray(open(src, "rb").read())
    layers, w = read(data)
    bins = next(w[i[1]].shape[0] for op, i in layers if op == "MatMul")
    out, worst = [], 0.0

    def store(name, view, value):
        nonlocal worst
        half = value.astype(np.float16)
        assert np.isfinite(half).all(), name
        worst = max(worst, float(np.abs(half - value).max() / np.abs(value).max()))
        view[...] = half
        out.append((name, half))

    def norm(inputs):
        g, b, mean, var = (w[i] for i in inputs[1:])
        k = g / np.sqrt(var + EPS)
        k, shift = k.copy(), b - mean * k
        mean[...], var[...] = 0, 1 - EPS
        return g, b, k, shift

    n = 0
    for i, (op, inputs) in enumerate(layers):
        if op == "Conv":
            store(f"{n}.w", w[inputs[1]], w[inputs[1]].copy())
            store(f"{n}.b", w[inputs[2]], w[inputs[2]].copy())
        elif op == "ConvTranspose":  # with the normalisation after it built in
            assert layers[i + 1][0] == "BatchNormalization"
            g, b, k, shift = norm(layers[i + 1][1])
            g[...], b[...] = 1, 0
            a, c = w[inputs[1]], w[inputs[2]]
            store(f"{n}.w", a, a * k[None, :, None, None])
            store(f"{n}.b", c, c * k + shift)
        elif op == "MatMul":
            assert layers[i + 1][0] == "BatchNormalization"
            g, b, k, shift = norm(layers[i + 1][1])
            store(f"{n}.w", w[inputs[1]], w[inputs[1]].copy())
            store(f"{n}.k", g, k)
            store(f"{n}.b", b, shift)
        else:
            continue
        n += 1
    with open(dst, "wb") as f:
        f.write(b"MMW1" + struct.pack("<I", len(out)))
        for name, v in out:
            f.write(struct.pack("<B", len(name)) + name.encode() + struct.pack("<B", v.ndim))
            f.write(struct.pack(f"<{v.ndim}I", *v.shape) + v.astype("<f2").tobytes())
    print(f"{n} layers, {sum(v.size for _, v in out) / 1e6:.2f} M numbers, worst float16 rounding {worst:.1e} of peak")

    import onnxruntime
    frames = 32

    def dims(t):  # the size of the picture, as it stands in the file
        return b"".join(b"\x0a\x03\x08" + bytes([d & 127 | 128, d >> 7]) for d in (bins, t))
    model = bytes(data)
    assert model.count(dims(FRAMES)) == 2
    # Same length on purpose, so nothing else in the file moves.
    model = model.replace(dims(FRAMES), dims(bins)[:5] + b"\x0a\x03\x08" + bytes([frames | 128, 0]))
    y = onnxruntime.InferenceSession(model).run(None, {"input": example(bins, frames)})[0][0]
    y[:, ::13].astype("<f4").tofile(fixture)


if __name__ == "__main__":
    main()
