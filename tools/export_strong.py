"""Makes the file of the strong voice model, for `--strong`:

    python tools/export_strong.py MelBandRoformer.ckpt [strong.bin]

Without a second name it goes to where the program looks for it. Needs numpy and
PyTorch. The file has the format of tools/weights.py, all in
float16. Matrices are turned (inputs x outputs), and both sizes are rounded up
to a multiple of 16 with zeros.
"""
import os
import struct
import sys
import numpy as np
import torch


def bands(n=60, size=2048, rate=44100):
    """First bin and number of bins of each band, as in librosa's mel filters."""
    f = np.arange(size // 2 + 1) * rate / size
    line, step = 200 / 3, np.log(6.4) / 27
    top = rate / 2
    e = np.linspace(0, 1000 / line + np.log(top / 1000) / step, n + 2)
    e = np.where(e >= 1000 / line, 1000 * np.exp(step * (e - 1000 / line)), e * line)
    d, r = np.diff(e), e[:, None] - f
    w = np.maximum(0, np.minimum(-r[:-2] / d[:-1, None], r[2:] / d[1:, None]))
    w[0, 0] = w[-1, -1] = 1
    at = [np.flatnonzero(v) for v in w]
    assert all(np.all(np.diff(a) == 1) for a in at)
    return np.array([[a[0], len(a)] for a in at])


def main():
    source, *rest = sys.argv[1:]
    env = os.environ
    data = env.get("XDG_DATA_HOME") or env.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    target = rest[0] if rest else os.path.join(data, "mute-music", "strong.bin")
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    d = torch.load(source, map_location="cpu", weights_only=True)
    d = d.get("state_dict", d)
    out = {"bands": bands().astype("<f2")}
    angles = 1 / 10000 ** (np.arange(32) / 32)
    for name, v in d.items():
        v = v.float().numpy()
        if name.endswith("rotary_embed.freqs"):
            assert np.abs(v - angles).max() < 1e-6, "other positions"
            continue
        if v.ndim == 2:
            v = np.pad(v.T, [(0, -n % 16) for n in v.shape[::-1]])
        out[name.replace("mask_estimators.0.to_freqs", "mask").replace("band_split.to_features", "split")] = v.astype("<f2")
    with open(target, "wb") as f:
        f.write(b"MMW2" + struct.pack("<I", len(out)))
        for name, v in out.items():
            assert np.isfinite(v).all(), name
            f.write(struct.pack("<B", len(name)) + name.encode() + struct.pack("<B", v.ndim) + struct.pack(f"<{v.ndim}I", *v.shape) + b"\0" + v.tobytes())
    print(target)


if __name__ == "__main__":
    main()
