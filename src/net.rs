//! The music-removal network (TIGER, music branch of TIGER-DnR).
//!
//! It looks at a window of spectrum frames and returns, for every frequency
//! and frame, a complex factor that keeps everything except the music.
//!
//! Tensors are `[outer][sequence][channel]`, so each sequence is a small
//! contiguous block that stays in the CPU cache while it is processed.

use crate::kernels as k;
use crate::pool::{Pool, Shards};
use std::cell::RefCell;
use std::collections::HashMap;

pub const BINS: usize = 1025;
/// Full number of refinement passes; fewer is faster and less thorough.
pub const PASSES: usize = 8;
const C: usize = 132;
const H: usize = 256;
const HEADS: usize = 4;
const QK: usize = 4;
const V: usize = C / HEADS;
const DEPTH: usize = 5;

static WEIGHTS: &[u8] = include_bytes!("../model/music.bin");

fn bands() -> Vec<usize> {
    let mut b = Vec::new();
    for (hz, n) in [(50, 20), (100, 10), (250, 8), (500, 8), (1000, 8), (2000, 2)] {
        b.extend(std::iter::repeat_n(hz * BINS / 22050, n));
    }
    b.push(BINS - b.iter().sum::<usize>());
    b
}

// ---------------------------------------------------------------- weights

pub(crate) struct Weights(HashMap<String, (Vec<usize>, Vec<f32>)>);

fn half(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 >> 15) << 31, (h >> 10) & 31, (h & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15) };
    f32::from_bits(v.to_bits() | s)
}

impl Weights {
    pub(crate) fn parse(mut d: &[u8]) -> Weights {
        fn take<'a>(d: &mut &'a [u8], n: usize) -> &'a [u8] {
            let (a, b) = d.split_at(n);
            *d = b;
            a
        }
        let u32_ = |d: &mut &[u8]| u32::from_le_bytes(take(d, 4).try_into().unwrap()) as usize;
        assert_eq!(take(&mut d, 4), b"MMW1", "bad weight file");
        let n = u32_(&mut d);
        let mut map = HashMap::new();
        for _ in 0..n {
            let len = take(&mut d, 1)[0] as usize;
            let name = String::from_utf8(take(&mut d, len).to_vec()).unwrap();
            let rank = take(&mut d, 1)[0];
            let shape: Vec<usize> = (0..rank).map(|_| u32_(&mut d)).collect();
            let raw = take(&mut d, 2 * shape.iter().product::<usize>());
            let data = raw.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect();
            map.insert(name, (shape, data));
        }
        Weights(map)
    }

    /// Shape and numbers of one tensor.
    pub(crate) fn take(&mut self, name: &str) -> (Vec<usize>, Vec<f32>) {
        self.0.remove(name).unwrap_or_else(|| panic!("missing weight {name}"))
    }

    fn get(&mut self, name: String) -> Vec<f32> {
        self.take(&name).1
    }

    fn dense(&mut self, name: String, bias: bool) -> Dense {
        let (shape, w) = self.0.remove(&format!("{name}.weight")).expect("missing dense weight");
        let (o, i) = (shape[0], shape[1]);
        let mut p = Vec::new();
        k::pack(i, o, &mut p, |r, c| w[c * i + r]);
        Dense { i, o, w: p, bias: if bias { self.get(format!("{name}.bias")) } else { vec![] } }
    }

    fn norm(&mut self, name: String) -> Norm {
        Norm { g: self.get(format!("{name}.weight")), b: self.get(format!("{name}.bias")) }
    }
}

// ----------------------------------------------------------------- layers

struct Dense {
    i: usize,
    o: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Dense {
    fn run(&self, x: &[f32], stride: usize, rows: usize, out: &mut [f32]) {
        k::matmul(x, stride, rows, self.i, &self.w, self.o, out, self.o);
        if !self.bias.is_empty() {
            k::add_each(&mut out[..rows * self.o], &self.bias);
        }
    }
}

struct Norm {
    g: Vec<f32>,
    b: Vec<f32>,
}

/// Per-channel convolution (1 or 5 taps) followed by a norm.
struct Dw {
    taps: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
    norm: Norm,
}

impl Dw {
    fn load(w: &mut Weights, name: String, taps: usize, bias: bool) -> Dw {
        let raw = w.get(format!("{name}.conv.weight"));
        let mut t = vec![0.0; H * taps];
        for c in 0..H {
            for i in 0..taps {
                t[i * H + c] = raw[c * taps + i];
            }
        }
        let bias = if bias { w.get(format!("{name}.conv.bias")) } else { vec![0.0; H] };
        Dw { taps, w: t, bias, norm: w.norm(format!("{name}.norm")) }
    }

    fn run(&self, x: &[f32], len: usize, stride: usize, out: &mut Vec<f32>) {
        out.resize(len.div_ceil(stride) * H, 0.0);
        if self.taps == 1 {
            k::scale_each(x, &self.w, out);
        } else {
            k::depthwise5(x, H, len, stride, &self.w, &self.bias, out);
        }
        k::norm(out, &self.norm.g, &self.norm.b, 1e-8);
    }
}

/// Mixes coarse context into a finer level: `local * gate + context`.
struct Inject {
    local: Dw,
    gate: Dw,
    ctx: Dw,
}

impl Inject {
    fn load(w: &mut Weights, n: String, taps: usize) -> Inject {
        Inject {
            local: Dw::load(w, format!("{n}.local_embedding"), taps, false),
            gate: Dw::load(w, format!("{n}.global_act"), taps, false),
            ctx: Dw::load(w, format!("{n}.global_embedding"), taps, false),
        }
    }

    fn run(&self, loc: &[f32], glo: &[f32], out: &mut Vec<f32>, t: &mut [Vec<f32>; 2]) {
        let (n, m) = (loc.len() / H, glo.len() / H);
        self.local.run(loc, n, 1, out);
        self.gate.run(glo, m, 1, &mut t[0]);
        k::sigmoid(&mut t[0]);
        self.ctx.run(glo, m, 1, &mut t[1]);
        for (i, row) in out.chunks_exact_mut(H).enumerate() {
            let j = i * m / n * H;
            k::fuse(row, &t[0][j..j + H], &t[1][j..j + H]);
        }
    }
}

/// Multi-resolution convolution along one sequence.
struct UConv {
    proj: Dense,
    proj_norm: Norm,
    proj_act: f32,
    down: Vec<Dw>,
    fc1: Dense,
    fc1_norm: Norm,
    mid_w: Vec<f32>,
    mid_b: Vec<f32>,
    fc2: Dense,
    fc2_norm: Norm,
    fuse: Vec<Inject>,
    up: Vec<Inject>,
    res: Dense,
}

#[derive(Default)]
struct Scratch {
    lev: [Vec<f32>; DEPTH],
    fused: [Vec<f32>; DEPTH],
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    t: [Vec<f32>; 2],
}

thread_local!(static SCRATCH: RefCell<Scratch> = RefCell::default());

impl UConv {
    fn load(w: &mut Weights, n: &str) -> UConv {
        let mid = w.get(format!("{n}.globalatt.dwconv.weight"));
        UConv {
            proj: w.dense(format!("{n}.proj_1x1.conv"), true),
            proj_norm: w.norm(format!("{n}.proj_1x1.norm")),
            proj_act: w.get(format!("{n}.proj_1x1.act.weight"))[0],
            down: (0..DEPTH).map(|i| Dw::load(w, format!("{n}.spp_dw.{i}"), 5, true)).collect(),
            fc1: w.dense(format!("{n}.globalatt.fc1.conv"), false),
            fc1_norm: w.norm(format!("{n}.globalatt.fc1.norm")),
            mid_w: (0..5 * H).map(|i| mid[(i % H) * 5 + i / H]).collect(),
            mid_b: w.get(format!("{n}.globalatt.dwconv.bias")),
            fc2: w.dense(format!("{n}.globalatt.fc2.conv"), false),
            fc2_norm: w.norm(format!("{n}.globalatt.fc2.norm")),
            fuse: (0..DEPTH - 1).map(|i| Inject::load(w, format!("{n}.loc_glo_fus.{i}"), 1)).collect(),
            up: (0..DEPTH - 1).map(|i| Inject::load(w, format!("{n}.last_layer.{i}"), 5)).collect(),
            res: w.dense(format!("{n}.res_conv"), true),
        }
    }

    /// `out = conv(x) + x` for one sequence of `n` rows.
    fn run(&self, x: &[f32], n: usize, out: &mut [f32], s: &mut Scratch) {
        s.a.resize(n * H, 0.0);
        self.proj.run(x, C, n, &mut s.a);
        k::norm(&mut s.a, &self.proj_norm.g, &self.proj_norm.b, 1e-8);
        k::prelu(&mut s.a, self.proj_act);
        self.down[0].run(&s.a, n, 1, &mut s.lev[0]);
        for i in 1..DEPTH {
            let (fine, coarse) = s.lev.split_at_mut(i);
            let len = fine[i - 1].len() / H;
            self.down[i].run(&fine[i - 1], len, 2, &mut coarse[0]);
        }
        // Summary of all levels at the coarsest resolution.
        let m = s.lev[DEPTH - 1].len() / H;
        s.a.clear();
        s.a.extend_from_slice(&s.lev[DEPTH - 1]);
        for lev in &s.lev[..DEPTH - 1] {
            let len = lev.len() / H;
            for (i, o) in s.a.chunks_exact_mut(H).enumerate() {
                let (a, b) = (i * len / m, ((i + 1) * len).div_ceil(m));
                let w = 1.0 / (b - a) as f32;
                for row in lev[a * H..b * H].chunks_exact(H) {
                    k::add(o, row, w);
                }
            }
        }
        s.b.resize(m * H, 0.0);
        s.c.resize(m * H, 0.0);
        self.fc1.run(&s.a, H, m, &mut s.b);
        k::norm(&mut s.b, &self.fc1_norm.g, &self.fc1_norm.b, 1e-8);
        k::depthwise5(&s.b, H, m, 1, &self.mid_w, &self.mid_b, &mut s.c);
        k::prelu(&mut s.c, 0.0);
        self.fc2.run(&s.c, H, m, &mut s.b);
        k::norm(&mut s.b, &self.fc2_norm.g, &self.fc2_norm.b, 1e-8);

        for i in 0..DEPTH - 1 {
            self.fuse[i].run(&s.lev[i], &s.b, &mut s.fused[i], &mut s.t);
        }
        let (rest, top) = s.fused.split_at(DEPTH - 2);
        self.up[DEPTH - 2].run(&top[0], &rest[DEPTH - 3], &mut s.a, &mut s.t);
        for i in (0..DEPTH - 2).rev() {
            self.up[i].run(&s.fused[i], &s.a, &mut s.b, &mut s.t);
            std::mem::swap(&mut s.a, &mut s.b);
        }
        self.res.run(&s.a, H, n, out);
        k::add(out, x, 1.0);
    }
}

/// Linear map, per-channel PReLU, row norm.
struct Proj {
    d: Dense,
    slope: Vec<f32>,
    norm: Norm,
    groups: usize,
}

impl Proj {
    fn load(w: &mut Weights, n: String, groups: usize) -> Proj {
        Proj {
            d: w.dense(format!("{n}.conv"), true),
            slope: w.get(format!("{n}.slope")),
            norm: Norm { g: w.get(format!("{n}.norm.gamma")), b: w.get(format!("{n}.norm.beta")) },
            groups,
        }
    }

    fn run(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        self.d.run(x, C, rows, out);
        k::prelu_each(out, &self.slope);
        k::row_norm(out, self.groups, &self.norm.g, &self.norm.b);
    }
}

/// One direction of the network: convolution and attention along a sequence.
struct Path {
    conv: UConv,
    q: Proj,
    key: Proj,
    v: Proj,
    proj: Proj,
    norm: Norm,
}

impl Path {
    fn load(w: &mut Weights, n: &str) -> Path {
        Path {
            conv: UConv::load(w, &format!("{n}.conv")),
            q: Proj::load(w, format!("{n}.att.q"), HEADS),
            key: Proj::load(w, format!("{n}.att.k"), HEADS),
            v: Proj::load(w, format!("{n}.att.v"), HEADS),
            proj: Proj::load(w, format!("{n}.att.proj"), 1),
            norm: Norm { g: w.get(format!("{n}.norm.gamma")), b: w.get(format!("{n}.norm.beta")) },
        }
    }

    /// `x: [outer][seq][C]`; writes the update to `y` (same shape).
    fn run(&self, pool: &Pool, x: &[f32], outer: usize, seq: usize, y: &mut [f32], m: &mut AttBuf) {
        let block = seq * C;
        {
            let y = Shards::new(y);
            pool.run(outer, &|o| {
                // SAFETY: one block per task.
                let out = unsafe { y.piece(o * block, block) };
                SCRATCH.with_borrow_mut(|s| self.conv.run(&x[o * block..][..block], seq, out, s));
            });
        }
        self.attend(pool, outer, seq, y, m);
    }

    /// Attention between sequence positions, using all `outer` rows at once.
    fn attend(&self, pool: &Pool, outer: usize, seq: usize, y: &mut [f32], m: &mut AttBuf) {
        let (qw, vw) = (QK * outer, V * outer);
        for (b, w) in [(&mut m.q, qw), (&mut m.k, qw), (&mut m.v, vw), (&mut m.r, vw)] {
            b.resize(HEADS * seq * w, 0.0);
        }
        m.att.resize(HEADS * seq * seq, 0.0);
        {
            let (q, key, v) = (Shards::new(&mut m.q), Shards::new(&mut m.k), Shards::new(&mut m.v));
            let y = &*y;
            pool.run(seq, &|a| {
                SCRATCH.with_borrow_mut(|s| {
                    s.a.clear();
                    for o in 0..outer {
                        s.a.extend_from_slice(&y[(o * seq + a) * C..][..C]);
                    }
                    s.b.resize(outer * C, 0.0);
                    for (p, dst, w) in [(&self.q, &q, QK), (&self.key, &key, QK), (&self.v, &v, V)] {
                        let tmp = &mut s.b[..outer * w * HEADS];
                        p.run(&s.a, outer, tmp);
                        for h in 0..HEADS {
                            // SAFETY: row `a` of head `h` belongs to this task.
                            let d = unsafe { dst.piece((h * seq + a) * w * outer, w * outer) };
                            for (d, t) in d.chunks_exact_mut(w).zip(tmp.chunks_exact(w * HEADS)) {
                                d.copy_from_slice(&t[h * w..][..w]);
                            }
                        }
                    }
                });
            });
        }
        // Pack keys (transposed) and values once per head, then split rows.
        m.kp.resize_with(HEADS, Vec::new);
        m.vp.resize_with(HEADS, Vec::new);
        {
            let kp = m.kp.as_mut_ptr() as usize;
            let vp = m.vp.as_mut_ptr() as usize;
            let (key, v) = (&m.k, &m.v);
            pool.run(HEADS * 2, &|i| {
                let h = i / 2;
                // SAFETY: each task owns one vector.
                unsafe {
                    if i % 2 == 0 {
                        let key = &key[h * seq * qw..][..seq * qw];
                        k::pack(qw, seq, &mut *(kp as *mut Vec<f32>).add(h), |r, c| key[c * qw + r]);
                    } else {
                        let v = &v[h * seq * vw..][..seq * vw];
                        k::pack(seq, vw, &mut *(vp as *mut Vec<f32>).add(h), |r, c| v[r * vw + c]);
                    }
                }
            });
        }
        const STEP: usize = 12;
        let tasks = seq.div_ceil(STEP);
        let scale = 1.0 / (qw as f32).sqrt();
        {
            let (att, r) = (Shards::new(&mut m.att), Shards::new(&mut m.r));
            let (q, kp, vp) = (&m.q, &m.kp, &m.vp);
            pool.run(HEADS * tasks, &|i| {
                let (h, a) = (i / tasks, i % tasks * STEP);
                let n = STEP.min(seq - a);
                // SAFETY: rows a..a+n of head h belong to this task.
                let (att, r) = unsafe {
                    (att.piece((h * seq + a) * seq, n * seq), r.piece((h * seq + a) * vw, n * vw))
                };
                k::matmul(&q[(h * seq + a) * qw..], qw, n, qw, &kp[h], seq, att, seq);
                att.chunks_exact_mut(seq).for_each(|row| k::softmax(row, scale));
                k::matmul(att, seq, n, seq, &vp[h], vw, r, vw);
            });
        }
        let y = Shards::new(y);
        let r = &m.r;
        pool.run(outer, &|o| {
            // SAFETY: one block per task.
            let y = unsafe { y.piece(o * seq * C, seq * C) };
            SCRATCH.with_borrow_mut(|s| {
                s.a.resize(seq * C, 0.0);
                s.b.resize(seq * C, 0.0);
                for (a, row) in s.a.chunks_exact_mut(C).enumerate() {
                    for (h, d) in row.chunks_exact_mut(V).enumerate() {
                        d.copy_from_slice(&r[(h * seq + a) * vw + o * V..][..V]);
                    }
                }
                self.proj.run(&s.a, seq, &mut s.b);
                k::add(y, &s.b, 1.0);
            });
            k::row_norm(y, 1, &self.norm.g, &self.norm.b);
        });
    }
}

#[derive(Default)]
struct AttBuf {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r: Vec<f32>,
    att: Vec<f32>,
    kp: Vec<Vec<f32>>,
    vp: Vec<Vec<f32>>,
}

struct Band {
    start: usize,
    width: usize,
    norm: Norm,
    enc: Dense,
    act: f32,
    dec: [Dense; 3],
}

/// The network weights. Cheap to share between streams.
pub struct Net {
    bands: Vec<Band>,
    freq: Path,
    time: Path,
    mix_w: Vec<f32>,
    mix_b: Vec<f32>,
    mix_act: f32,
}

/// Working memory for one stream.
#[derive(Default)]
pub struct Work {
    first: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    att: AttBuf,
}

impl Default for Net {
    fn default() -> Self {
        Self::new()
    }
}

impl Net {
    pub fn new() -> Net {
        let mut w = Weights::parse(WEIGHTS);
        let mut start = 0;
        let bands = bands()
            .into_iter()
            .enumerate()
            .map(|(i, width)| {
                let raw = w.get(format!("mask.{i}.1.weight"));
                let bias = w.get(format!("mask.{i}.1.bias"));
                // The decoder is three separate maps of a third of the channels.
                let (gi, go) = (C / 3, 4 * width);
                let dec = [0, 1, 2].map(|g| {
                    let mut p = Vec::new();
                    k::pack(gi, go, &mut p, |r, c| raw[(g * go + c) * gi + r]);
                    Dense { i: gi, o: go, w: p, bias: bias[g * go..][..go].to_vec() }
                });
                start += width;
                Band {
                    start: start - width,
                    width,
                    norm: w.norm(format!("bn.{i}.0")),
                    enc: w.dense(format!("bn.{i}.1"), true),
                    act: w.get(format!("mask.{i}.0.weight"))[0],
                    dec,
                }
            })
            .collect();
        let net = Net {
            bands,
            freq: Path::load(&mut w, "freq"),
            time: Path::load(&mut w, "frame"),
            mix_w: w.get("mix.weight".into()),
            mix_b: w.get("mix.bias".into()),
            mix_act: w.get("mix_act.weight".into())[0],
        };
        assert!(w.0.is_empty(), "unused weights: {:?}", w.0.keys());
        net
    }

    /// `spec` and `mask` are `[frame][re, im][bin]`.
    pub fn run(&self, pool: &Pool, w: &mut Work, spec: &[f32], mask: &mut [f32], passes: usize) {
        const F: usize = 2 * BINS;
        let (t, nb) = (spec.len() / F, self.bands.len());
        assert!(t > 0 && spec.len() == t * F && mask.len() == spec.len());
        let n = t * nb * C;
        for b in [&mut w.first, &mut w.x, &mut w.y, &mut w.z] {
            b.resize(n, 0.0);
        }
        // Encode each band into C channels: x is [frame][band][C].
        {
            let x = Shards::new(&mut w.x);
            pool.run(nb, &|i| {
                let b = &self.bands[i];
                let bw = b.width;
                SCRATCH.with_borrow_mut(|s| {
                    s.a.clear();
                    for f in spec.chunks_exact(F) {
                        s.a.extend_from_slice(&f[b.start..][..bw]);
                        s.a.extend_from_slice(&f[BINS + b.start..][..bw]);
                    }
                    k::norm(&mut s.a, &b.norm.g, &b.norm.b, f32::EPSILON);
                    s.b.resize(t * C, 0.0);
                    b.enc.run(&s.a, 2 * bw, t, &mut s.b);
                    for (f, row) in s.b.chunks_exact(C).enumerate() {
                        // SAFETY: band `i` of every frame belongs to this task.
                        unsafe { x.piece((f * nb + i) * C, C) }.copy_from_slice(row);
                    }
                });
            });
        }
        w.first.copy_from_slice(&w.x);

        for pass in 0..passes.clamp(1, PASSES) {
            if pass > 0 {
                let x = Shards::new(&mut w.x);
                let first = &w.first;
                pool.run(t, &|f| {
                    // SAFETY: one frame per task.
                    let x = unsafe { x.piece(f * nb * C, nb * C) };
                    for (x, m) in x.chunks_exact_mut(C).zip(first[f * nb * C..].chunks_exact(C)) {
                        for j in 0..C {
                            x[j] = (x[j] + m[j]) * self.mix_w[j] + self.mix_b[j];
                        }
                    }
                    k::prelu(x, self.mix_act);
                });
            }
            // Along frequency, within each frame.
            self.freq.run(pool, &w.x, t, nb, &mut w.y, &mut w.att);
            // x += y, stored as [band][frame][C] for the time direction.
            {
                let z = Shards::new(&mut w.z);
                let (x, y) = (&w.x, &w.y);
                pool.run(nb, &|i| {
                    // SAFETY: one band per task.
                    let z = unsafe { z.piece(i * t * C, t * C) };
                    for (f, z) in z.chunks_exact_mut(C).enumerate() {
                        let at = (f * nb + i) * C;
                        let (x, y) = (&x[at..at + C], &y[at..at + C]);
                        for j in 0..C {
                            z[j] = x[j] + y[j];
                        }
                    }
                });
            }
            // Along time, within each band.
            self.time.run(pool, &w.z, nb, t, &mut w.y, &mut w.att);
            {
                let x = Shards::new(&mut w.x);
                let (z, y) = (&w.z, &w.y);
                pool.run(t, &|f| {
                    // SAFETY: one frame per task.
                    let x = unsafe { x.piece(f * nb * C, nb * C) };
                    for (i, x) in x.chunks_exact_mut(C).enumerate() {
                        let at = (i * t + f) * C;
                        let (z, y) = (&z[at..at + C], &y[at..at + C]);
                        for j in 0..C {
                            x[j] = z[j] + y[j];
                        }
                    }
                });
            }
        }

        // Decode each band into the mask that removes the music stem.
        let x = &w.x;
        let mask = Shards::new(mask);
        pool.run(nb, &|i| {
            let b = &self.bands[i];
            let bw = b.width;
            SCRATCH.with_borrow_mut(|s| {
                s.a.clear();
                for f in 0..t {
                    s.a.extend_from_slice(&x[(f * nb + i) * C..][..C]);
                }
                k::prelu(&mut s.a, b.act);
                s.b.resize(t * 4 * bw, 0.0);
                s.c.resize(t * 12 * bw, 0.0);
                for (g, d) in b.dec.iter().enumerate() {
                    d.run(&s.a[g * C / 3..], C, t, &mut s.b);
                    for (o, r) in s.c.chunks_exact_mut(12 * bw).zip(s.b.chunks_exact(4 * bw)) {
                        o[g * 4 * bw..][..4 * bw].copy_from_slice(r);
                    }
                }
                for (f, o) in s.c.chunks_exact_mut(12 * bw).enumerate() {
                    // o is [value, gate][re, im][music, effects, speech][bin]
                    let (val, gate) = o.split_at_mut(6 * bw);
                    k::sigmoid(gate);
                    val.iter_mut().zip(gate.iter()).for_each(|(v, g)| *v *= g);
                    for part in 0..2 {
                        let v = &val[part * 3 * bw..][..3 * bw];
                        // SAFETY: band `i` of every frame belongs to this task.
                        let m = unsafe { mask.piece(f * F + part * BINS + b.start, bw) };
                        let one = 1.0 - part as f32;
                        for j in 0..bw {
                            let sum = v[j] + v[bw + j] + v[2 * bw + j];
                            m[j] = one - (v[j] - (sum - one) / 3.0);
                        }
                    }
                }
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Output of the original PyTorch network for the same input.
    #[test]
    fn matches_reference() {
        let raw = std::fs::read("tests/data/net.bin").unwrap();
        let t = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
        let v: Vec<f32> =
            raw[4..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let n = 2 * BINS * t;
        let turn = |x: &[f32]| -> Vec<f32> { (0..n).map(|i| x[(i % (2 * BINS)) * t + i / (2 * BINS)]).collect() };
        let (spec, want) = (turn(&v[..n]), turn(&v[n..]));
        for threads in [1, 4] {
            let mut got = vec![0.0; n];
            Net::new().run(&Pool::new(threads), &mut Work::default(), &spec, &mut got, PASSES);
            let err = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            println!("threads {threads}: largest mask error {err:.2e}");
            assert!(err < 2e-3, "largest mask error {err}");
        }
    }
}
