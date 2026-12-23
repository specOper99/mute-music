"""Write model/music.bin, the weight file compiled into the program.

    python tools/export_weights.py model.safetensors model/music.bin

Format: b"MMW1", u32 count, then per tensor: u8 name length, name, u8 rank,
u32 dims, little-endian float16 data.
``--fixture`` also writes a reference input/output pair for the Rust tests.
"""
import argparse
import struct
import numpy as np
import torch
import tiger_net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("output")
    p.add_argument("--net", default="music")
    p.add_argument("--fixture")
    a = p.parse_args()
    net = tiger_net.load(a.weights, a.net)
    worst = 0.0
    with open(a.output, "wb") as f:
        sd = {k: v for k, v in net.state_dict().items()
              if ".loc_glo_fus.4." not in k}  # never used by the network
        f.write(b"MMW1" + struct.pack("<I", len(sd)))
        for k, v in sd.items():
            x = v.numpy().astype(np.float32)
            h = x.astype(np.float16)
            assert np.isfinite(h).all(), k
            worst = max(worst, float(np.abs(h - x).max() / (np.abs(x).max() + 1e-12)))
            f.write(struct.pack("<B", len(k)) + k.encode() + struct.pack("<B", x.ndim))
            f.write(struct.pack(f"<{x.ndim}I", *x.shape) + h.astype("<f2").tobytes())
            v.copy_(torch.from_numpy(h.astype(np.float32)))
    print(f"{len(sd)} tensors, worst float16 rounding {worst:.1e} of tensor peak")
    if a.fixture:
        T, g = 37, torch.Generator().manual_seed(1)
        env = torch.logspace(1, -2, tiger_net.BINS)[None, None, :, None]
        spec = torch.randn(1, 2, tiger_net.BINS, T, generator=g) * env
        with torch.no_grad():
            mask = net(spec)
        with open(a.fixture, "wb") as f:
            f.write(struct.pack("<I", T))
            for t in (spec, mask):  # stored as [2][bins][T]
                f.write(t[0].numpy().astype("<f4").tobytes())


if __name__ == "__main__":
    main()
