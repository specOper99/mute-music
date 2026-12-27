"""The weight files compiled into the program.

Format: b"MMW2", u32 count, then per tensor: u8 name length, name, u8 rank,
u32 dims, u8 kind and the numbers, all little-endian. Kind 0: float16. Kind 1:
whole multiples of one step, squeezed with an entropy coder (rANS): f32 step,
i32 smallest multiple, u16 count of multiples, how often each occurs (parts of
2^14; one byte, or two with the high bit set in the first), u32 number of u16
words, the words. The first two words are the coder's state.
"""
import struct
import numpy as np

BITS = 14
#: Tensors with fewer numbers than this stay in float16.
SMALL = 2000


def shares(count):
    """Scales counts to a sum of 2^BITS, with at least 1 where there is any."""
    total = 1 << BITS
    f = np.where(count > 0, np.maximum(1, np.round(count * (total / count.sum()))), 0).astype(np.int64)
    while f.sum() != total:
        # Change what costs least: the numbers with the largest share.
        d = total - f.sum()
        i = np.argsort(-f)[:min(abs(d), max(1, int((f > 1).sum()) // 4))]
        f[i] += np.sign(d)
    return f


def squeeze(q):
    low = int(q.min())
    q = (q - low).ravel()
    f = shares(np.bincount(q))
    start = np.concatenate([[0], np.cumsum(f)[:-1]])
    f_, s_ = f.tolist(), start.tolist()
    words, x = [], 1 << 16
    for s in reversed(q.tolist()):
        n = f_[s]
        if x >= n << (32 - BITS):
            words.append(x & 0xffff)
            x >>= 16
        x = (x // n << BITS) + x % n + s_[s]
    words += [x & 0xffff, x >> 16]
    table = b"".join(bytes([n]) if n < 128 else bytes([n & 127 | 128, n >> 7]) for n in f_)
    return struct.pack("<iH", low, len(f_)) + table + struct.pack("<I", len(words)) + np.array(words[::-1], "<u2").tobytes()


def store(name, value, db):
    """Bytes of one tensor and the numbers the program will read from them, with
    the rounding error `db` below the numbers."""
    value = np.asarray(value, np.float32)
    head = struct.pack("<B", len(name)) + name.encode() + struct.pack("<B", value.ndim) + struct.pack(f"<{value.ndim}I", *value.shape)
    if value.size < SMALL:
        half = value.astype("<f2")
        assert np.isfinite(half).all(), name
        return head + b"\0" + half.tobytes(), half.astype(np.float32)
    step = np.float32(np.sqrt(12 * np.square(value, dtype=np.float64).mean() * 10 ** (-db / 10)))
    q = np.round(value / step).astype(np.int64)
    return head + b"\1" + struct.pack("<f", step) + squeeze(q), q.astype(np.float32) * step


def write(path, tensors):
    """Writes the bytes that `store` made."""
    with open(path, "wb") as f:
        f.write(b"MMW2" + struct.pack("<I", len(tensors)) + b"".join(tensors))
