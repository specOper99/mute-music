"""Compact, export-friendly TIGER network.

Same maths and same weights as ``TIGER`` in JusperLee/TIGER (MIT, (c) Kai Li),
re-written so it exports to a small graph that ONNX Runtime can run fast:

* one network instead of three. The masks of its three stems sum to one, so
  "everything except music" is exactly ``mixture - music``;
* the four attention heads are merged into single convolutions;
* the network returns only the complex mask to keep (1 - music mask), so the
  caller can apply it to any number of channels.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WIN, HOP, SR = 2048, 512, 44100
BINS = WIN // 2 + 1


def band_widths(sr=SR, bins=BINS):
    bw = []
    for hz, n in ((50, 20), (100, 10), (250, 8), (500, 8), (1000, 8), (2000, 2)):
        bw += [int(np.floor(hz / (sr / 2.0) * bins))] * n
    return bw + [bins - sum(bw)]


class GN(nn.Module):
    """GroupNorm with one group over [B, C, L]."""

    def __init__(self, c, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        return F.group_norm(x, 1, self.weight, self.bias, self.eps)


class ConvNorm(nn.Module):
    def __init__(self, i, o, k, stride=1, groups=1, bias=True, act=False):
        super().__init__()
        self.conv = nn.Conv1d(i, o, k, stride, (k - 1) // 2, bias=bias, groups=groups)
        self.norm = GN(o)
        if act:
            self.act = nn.PReLU()

    def forward(self, x):
        x = self.norm(self.conv(x))
        return self.act(x) if hasattr(self, "act") else x


class Inject(nn.Module):
    def __init__(self, c, k=1):
        super().__init__()
        self.local_embedding = ConvNorm(c, c, k, groups=c, bias=False)
        self.global_embedding = ConvNorm(c, c, k, groups=c, bias=False)
        self.global_act = ConvNorm(c, c, k, groups=c, bias=False)

    def forward(self, loc, glo):
        idx = torch.arange(loc.shape[-1]) * glo.shape[-1] // loc.shape[-1]
        gate = torch.sigmoid(self.global_act(glo))
        return self.local_embedding(loc) * gate[..., idx] + self.global_embedding(glo)[..., idx]


class Mlp(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = ConvNorm(c, c, 1, bias=False)
        self.dwconv = nn.Conv1d(c, c, 5, 1, 2, groups=c)
        self.fc2 = ConvNorm(c, c, 1, bias=False)

    def forward(self, x):
        return self.fc2(F.relu(self.dwconv(self.fc1(x))))


def adaptive_pool(x, n):
    """adaptive_avg_pool1d as one matmul (exact, any length)."""
    L = x.shape[-1]
    if L == n:
        return x
    m = torch.zeros(L, n)
    for i in range(n):
        a, b = (i * L) // n, -((-(i + 1) * L) // n)
        m[a:b, i] = 1.0 / (b - a)
    return x @ m


class UConv(nn.Module):
    def __init__(self, out_c, in_c, depth):
        super().__init__()
        self.depth = depth
        self.proj_1x1 = ConvNorm(out_c, in_c, 1, act=True)
        self.spp_dw = nn.ModuleList(
            ConvNorm(in_c, in_c, 5, 2 if i else 1, groups=in_c) for i in range(depth))
        self.loc_glo_fus = nn.ModuleList(Inject(in_c) for _ in range(depth))
        self.res_conv = nn.Conv1d(in_c, out_c, 1)
        self.globalatt = Mlp(in_c)
        self.last_layer = nn.ModuleList(Inject(in_c, 5) for _ in range(depth - 1))

    def forward(self, x):
        feats = [self.spp_dw[0](self.proj_1x1(x))]
        for k in range(1, self.depth):
            feats.append(self.spp_dw[k](feats[-1]))
        n = feats[-1].shape[-1]
        g = self.globalatt(sum(adaptive_pool(f, n) for f in feats))
        # The coarsest fusion output is never read by the original network.
        fused = [self.loc_glo_fus[i](feats[i], g) for i in range(self.depth - 1)]
        y = None
        for i in range(self.depth - 2, -1, -1):
            y = self.last_layer[i](fused[i], fused[i - 1] if y is None else y)
        return self.res_conv(y) + x


class LN4(nn.Module):
    """Normalise over channels at every position of [B, C, X, Y]."""

    def __init__(self, c, groups=1):
        super().__init__()
        self.groups = groups
        self.gamma = nn.Parameter(torch.ones(1, c, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        B, C, X, Y = x.shape
        g = x.reshape(B, self.groups, C // self.groups, X, Y)
        g = g - g.mean(2, keepdim=True)
        g = g * torch.rsqrt((g * g).mean(2, keepdim=True) + 1e-5)
        return g.reshape(B, C, X, Y) * self.gamma + self.beta


class Heads(nn.Module):
    """``heads`` parallel (1x1 conv, PReLU, LN) stacks merged into one."""

    def __init__(self, i, per_head, heads):
        super().__init__()
        self.conv = nn.Conv2d(i, per_head * heads, 1)
        self.slope = nn.Parameter(torch.zeros(1, per_head * heads, 1, 1))
        self.norm = LN4(per_head * heads, heads)

    def forward(self, x):
        x = self.conv(x)
        return self.norm(torch.where(x < 0, x * self.slope, x))


class Attention(nn.Module):
    """Self-attention along axis 2 of [1, C, A, L]; features span C and L."""

    def __init__(self, c, heads=4, hid=4):
        super().__init__()
        self.h, self.e = heads, hid
        self.q, self.k = Heads(c, hid, heads), Heads(c, hid, heads)
        self.v = Heads(c, c // heads, heads)
        self.proj = Heads(c, c, 1)

    def forward(self, x):
        _, C, A, L = x.shape
        h = self.h

        def split(y, d):
            return y.reshape(h, d, A, L).transpose(1, 2).reshape(h, A, d * L)

        q, k, v = split(self.q(x), self.e), split(self.k(x), self.e), split(self.v(x), C // h)
        att = torch.softmax(q @ k.transpose(1, 2) * (self.e * L) ** -0.5, -1)
        y = (att @ v).reshape(h, A, C // h, L).transpose(1, 2).reshape(1, C, A, L)
        return self.proj(y) + x


class Path(nn.Module):
    def __init__(self, c, in_c, depth):
        super().__init__()
        self.conv, self.att, self.norm = UConv(c, in_c, depth), Attention(c), LN4(c)


class TigerKeep(nn.Module):
    """[1, 2, 1025, T] mixture spectrum -> [1, 2, 1025, T] complex keep-mask."""

    def __init__(self, c=132, in_c=256, blocks=8, depth=5, drop=0):
        super().__init__()
        self.bw, self.c, self.blocks, self.drop = band_widths(), c, blocks, drop
        self.bn = nn.ModuleList(
            nn.ModuleList([GN(2 * w, torch.finfo(torch.float32).eps), nn.Conv1d(2 * w, c, 1)])
            for w in self.bw)
        self.freq, self.frame = Path(c, in_c, depth), Path(c, in_c, depth)
        self.mix = nn.Conv2d(c, c, 1, groups=c)
        self.mix_act = nn.PReLU()
        self.mask = nn.ModuleList(
            nn.ModuleList([nn.PReLU(), nn.Conv1d(c, w * 12, 1, groups=3)]) for w in self.bw)

    def forward(self, spec):
        T, K, C = spec.shape[-1], len(self.bw), self.c
        parts = torch.split(spec, self.bw, 2)
        x = torch.stack([m[1](m[0](p.reshape(1, 2 * w, T)))
                         for p, w, m in zip(parts, self.bw, self.bn)], 2)  # 1,C,K,T
        first = x
        for i in range(self.blocks):
            if i:
                x = self.mix_act(self.mix(first + x))
            y = x[0].permute(2, 0, 1)                                      # T,C,K
            y = self.freq.conv(y).permute(1, 2, 0)[None]                   # 1,C,K,T
            x = self.freq.norm(self.freq.att(y)) + x
            y = self.frame.conv(x[0].transpose(0, 1))                      # K,C,T
            y = self.frame.att(y.permute(1, 2, 0)[None])                   # 1,C,T,K
            x = self.frame.norm(y).transpose(2, 3) + x
        out = []
        for i, (w, m) in enumerate(zip(self.bw, self.mask)):
            o = m[1](m[0](x[:, :, i])).reshape(2, 2, 3, w, T)
            o = o[0] * torch.sigmoid(o[1])                                 # ri,stem,w,T
            s = o.sum(1)
            re = 1 - (o[0, self.drop] - (s[0] - 1) / 3)
            im = -(o[1, self.drop] - s[1] / 3)
            out.append(torch.stack([re, im]))
        return torch.cat(out, 1)[None]


def convert_state(sd, net="music", c=132, heads=4):
    """Map one network of the published TIGER-DnR checkpoint to TigerKeep."""
    sd = {k[len(net) + 1:]: v for k, v in sd.items() if k.startswith(net + ".")}
    out = {}
    for k, v in sd.items():
        p = k.split(".")
        if p[0] == "BN":
            out[".".join(["bn"] + p[1:])] = v
        elif p[0] == "mask":
            out[k] = v
        elif p[1] == "concat_block":
            out[("mix." if p[2] == "0" else "mix_act.") + p[3]] = v
        elif p[2] == "0":
            out[f"{p[1][:-5]}.conv." + ".".join(p[3:])] = v
        elif p[2] == "2":
            out[f"{p[1][:-5]}.norm.{p[3]}"] = v
    for path in ("freq", "frame"):
        src = f"separator.{path}_path.1."
        for new, old, n in (("q", "Queries.{}", heads), ("k", "Keys.{}", heads),
                            ("v", "Values.{}", heads), ("proj", "attn_concat_proj", 1)):
            g = [{s: sd[f"{src}{old.format(i)}.{s}"] for s in
                  ("conv.weight", "conv.bias", "act.weight", "norm.gamma", "norm.beta")}
                 for i in range(n)]
            w = f"{path}.att.{new}."
            out[w + "conv.weight"] = torch.cat([x["conv.weight"] for x in g])
            out[w + "conv.bias"] = torch.cat([x["conv.bias"] for x in g])
            per = g[0]["conv.weight"].shape[0]
            out[w + "slope"] = torch.cat(
                [x["act.weight"].reshape(1).expand(per) for x in g]).reshape(1, -1, 1, 1)
            out[w + "norm.gamma"] = torch.cat([x["norm.gamma"] for x in g], 1)
            out[w + "norm.beta"] = torch.cat([x["norm.beta"] for x in g], 1)
    # loc_glo_fus of the deepest level is kept in the checkpoint but unused.
    return out


def load(path, net="music", blocks=8):
    from safetensors.torch import load_file
    drop = 0  # stem order inside every network: music, effects, dialogue
    m = TigerKeep(blocks=blocks, drop=drop).eval()
    missing, unexpected = m.load_state_dict(convert_state(load_file(path), net), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"weights do not match: missing {missing[:4]}, extra {unexpected[:4]}")
    return m
