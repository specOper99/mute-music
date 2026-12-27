"""Write model/music.bin, the weight file compiled into the program.

    python tools/export_weights.py model.safetensors model/music.bin

The format is described in weights.py.
``--fixture`` also writes a reference input/output pair for the Rust tests.
"""
import argparse
import struct
import numpy as np
import torch
import tiger_net
import weights

#: How far the rounding error lies below the weights, in dB.
PRECISION = 45


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("output")
    p.add_argument("--net", default="music")
    p.add_argument("--fixture")
    a = p.parse_args()
    net = tiger_net.load(a.weights, a.net)
    out = []
    for k, v in net.state_dict().items():
        if ".loc_glo_fus.4." not in k:  # never used by the network
            data, rounded = weights.store(k, v.numpy(), PRECISION)
            out.append(data)
            v.copy_(torch.from_numpy(rounded))
    weights.write(a.output, out)
    print(f"{len(out)} tensors, {sum(map(len, out)) / 1e6:.2f} MB")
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
