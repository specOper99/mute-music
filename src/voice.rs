//! The first network: finds every voice, spoken, shouted or sung.
//!
//! There are two sizes, "Kim Vocal 2" and "UVR-MDX-NET 2", both known from
//! Ultimate Vocal Remover: layers of small filters over a picture of the sound
//! (time by frequency), first shrinking the picture, then growing it back.

use crate::fft::{Cpx, Fft};
use crate::kernels::{matmul, pack};
use crate::net::Weights;
use crate::pool::{Pool, Shards};
use crate::stream::Frame;
use std::cell::RefCell;

/// The networks to choose from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    /// A third of the work, a little more music left.
    Small,
    Full,
}

/// Left and right, real and imaginary.
const PARTS: usize = 4;
const LEVELS: usize = 5;
/// A frame of the spectrum is transformed as a few pieces of this length.
const SHORT: usize = 512;
pub const HOP: usize = 1024;
/// The number of frames must be a multiple of this.
pub const GRAIN: usize = 1 << LEVELS;

thread_local! {
    static SCRATCH: RefCell<[Vec<f32>; 2]> = const { RefCell::new([vec![], vec![]]) };
}

fn sized(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

/// A filter as a matrix from all the inputs it covers to its outputs.
struct Filter {
    m: usize,
    n: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Filter {
    /// Square filters of `size`; inputs are ordered by frequency, time, channel.
    fn conv(w: &mut Weights, layer: usize, size: usize) -> Filter {
        let (shape, v) = w.take(&format!("{layer}.w"));
        let (o, c) = (shape[0], shape[1]);
        assert_eq!(shape[2..], [size, size]);
        let (m, mut p) = (c * size * size, vec![]);
        pack(m, o, &mut p, |r, col| {
            let (df, dt, i) = (r / (size * c), r / c % size, r % c);
            v[((col * c + i) * size + dt) * size + df]
        });
        Filter { m, n: o, w: p, bias: w.take(&format!("{layer}.b")).1 }
    }

    /// Growing filter: every input makes 2 x 2 outputs, ordered by time first.
    fn grow(w: &mut Weights, layer: usize) -> Filter {
        let (shape, v) = w.take(&format!("{layer}.w"));
        let (c, o) = (shape[0], shape[1]);
        let mut p = vec![];
        pack(c, 4 * o, &mut p, |r, col| v[(r * o + col % o) * 4 + col / o]);
        Filter { m: c, n: 4 * o, w: p, bias: w.take(&format!("{layer}.b")).1 }
    }

    /// `relu(x * w + bias)` for `rows` inputs that start `stride` apart.
    fn run(&self, x: &[f32], stride: usize, rows: usize, relu: bool, out: &mut [f32]) {
        // Blocks small enough to stay in the fast cache.
        for (i, out) in out[..rows * self.n].chunks_mut(96 * self.n).enumerate() {
            let rows = out.len() / self.n;
            matmul(&x[i * 96 * stride..], stride, rows, self.m, &self.w, self.n, out, self.n);
            for row in out.chunks_exact_mut(self.bias.len()) {
                for (v, b) in row.iter_mut().zip(&self.bias) {
                    *v += b;
                    if relu {
                        *v = v.max(0.0);
                    }
                }
            }
        }
    }
}

/// Mixes all frequencies of each channel, then scales the channel.
struct Mix {
    m: usize,
    n: usize,
    w: Vec<f32>,
    k: Vec<f32>,
    b: Vec<f32>,
}

impl Mix {
    fn load(w: &mut Weights, layer: usize) -> Mix {
        let (shape, v) = w.take(&format!("{layer}.w"));
        let (m, n, mut p) = (shape[0], shape[1], vec![]);
        pack(m, n, &mut p, |r, c| v[r * n + c]);
        Mix { m, n, w: p, k: w.take(&format!("{layer}.k")).1, b: w.take(&format!("{layer}.b")).1 }
    }

    fn run(&self, x: &[f32], out: &mut [f32]) {
        matmul(x, self.m, self.k.len(), self.m, &self.w, self.n, out, self.n);
        for ((row, k), b) in out.chunks_exact_mut(self.n).zip(&self.k).zip(&self.b) {
            row.iter_mut().for_each(|v| *v = (*v * k + b).max(0.0));
        }
    }
}

/// Three 3 x 3 filters and a mix over all frequencies, which is added.
struct Block {
    conv: [Filter; 3],
    mix: [Mix; 2],
}

impl Block {
    fn load(w: &mut Weights, at: &mut usize) -> Block {
        let i = *at;
        *at += 5;
        Block {
            conv: std::array::from_fn(|k| Filter::conv(w, i + k, 3)),
            mix: std::array::from_fn(|k| Mix::load(w, i + 3 + k)),
        }
    }

    /// `x` holds `frames x bins x channels`; `y` is work space.
    fn run(&self, pool: &Pool, frames: usize, x: &mut Vec<f32>, y: &mut Vec<f32>) {
        let c = self.conv[0].n;
        let row = x.len() / frames;
        let bins = row / c;
        y.resize(x.len(), 0.0);
        for f in &self.conv {
            let (from, to) = (&*x, Shards::new(y));
            pool.run(frames, &|t| {
                SCRATCH.with_borrow_mut(|s| {
                    // Three frames side by side, with an empty bin at both ends,
                    // so that every 3 x 3 square is one piece of memory.
                    let s = sized(&mut s[0], (bins + 2) * 3 * c);
                    s[..3 * c].fill(0.0);
                    s[(bins + 1) * 3 * c..].fill(0.0);
                    for d in 0..3 {
                        let near = (t + d).checked_sub(1).filter(|&n| n < frames).map(|n| &from[n * row..][..row]);
                        for b in 0..bins {
                            let o = &mut s[((b + 1) * 3 + d) * c..][..c];
                            match near {
                                Some(n) => o.copy_from_slice(&n[b * c..][..c]),
                                None => o.fill(0.0),
                            }
                        }
                    }
                    // SAFETY: every task writes its own frame.
                    f.run(s, 3 * c, bins, true, unsafe { to.piece(t * row, row) });
                })
            });
            std::mem::swap(x, y);
        }
        let x = Shards::new(x);
        pool.run(frames, &|t| {
            SCRATCH.with_borrow_mut(|[s, z]| {
                // SAFETY: every task uses its own frame.
                let x = unsafe { x.piece(t * row, row) };
                let (s, z) = (sized(s, row), sized(z, c * self.mix[0].n));
                for (b, v) in x.chunks_exact(c).enumerate() {
                    v.iter().enumerate().for_each(|(i, v)| s[i * bins + b] = *v);
                }
                self.mix[0].run(s, z);
                self.mix[1].run(z, s);
                for (b, v) in x.chunks_exact_mut(c).enumerate() {
                    v.iter_mut().enumerate().for_each(|(i, v)| *v += s[i * bins + b]);
                }
            })
        });
    }
}

pub struct Voice {
    /// Frequencies the network sees.
    bins: usize,
    /// Samples per frame of its spectrum.
    long: usize,
    /// Makes up for voices coming out slightly too quiet.
    gain: f32,
    /// Treats what lies above its frequencies like the ones just below.
    highs: bool,
    first: Filter,
    down: Vec<(Block, Filter)>,
    middle: Block,
    up: Vec<(Filter, Block)>,
    last: Filter,
    fft: Fft,
    hann: Vec<f32>,
    twist: Vec<Cpx>,
}

#[derive(Default)]
pub struct Work {
    x: Vec<f32>,
    y: Vec<f32>,
    skips: Vec<Vec<f32>>,
    spec: Vec<f32>,
    /// What the network does not see: the frequencies above.
    above: Vec<Cpx>,
    /// Loudness of each frame just below them, before and after.
    edge: Vec<f32>,
    weight: Vec<f32>,
}

impl Voice {
    pub fn new(size: Size) -> Voice {
        match size {
            Size::Small => Self::load(include_bytes!("../model/voice-small.bin"), 2048, 12 * SHORT, 1.028, false),
            Size::Full => Self::load(include_bytes!("../model/voice.bin"), 3072, 15 * SHORT, 1.009, false),
        }
    }

    /// The network that keeps every sound but music, made from the small one.
    pub fn sounds() -> Voice {
        Self::load(include_bytes!("../model/sounds.bin"), 2048, 12 * SHORT, 1.0, true)
    }

    fn load(weights: &[u8], bins: usize, long: usize, gain: f32, highs: bool) -> Voice {
        let mut w = Weights::parse(weights);
        let w = &mut w;
        let first = Filter::conv(w, 0, 1);
        let mut i = 1;
        let mut down = vec![];
        for _ in 0..LEVELS {
            let block = Block::load(w, &mut i);
            down.push((block, Filter::conv(w, i, 2)));
            i += 1;
        }
        let middle = Block::load(w, &mut i);
        let mut up = vec![];
        for _ in 0..LEVELS {
            let grow = Filter::grow(w, i);
            i += 1;
            up.push((grow, Block::load(w, &mut i)));
        }
        let angle = |i: usize| 2.0 * std::f64::consts::PI * i as f64 / long as f64;
        Voice {
            bins,
            long,
            gain,
            highs,
            first,
            down,
            middle,
            up,
            last: Filter::conv(w, i, 1),
            fft: Fft::sized(SHORT),
            hann: (0..long).map(|i| (0.5 - 0.5 * angle(i).cos()) as f32).collect(),
            twist: (0..long).map(|i| Cpx { re: angle(i).cos() as f32, im: -angle(i).sin() as f32 }).collect(),
        }
    }

    /// Runs the network in place on `spec`: `frames x bins x PARTS`.
    fn net(&self, pool: &Pool, w: &mut Work, frames: usize) {
        assert!(frames.is_multiple_of(GRAIN));
        let Work { x, y, skips, spec, .. } = w;
        skips.resize_with(LEVELS, Vec::new);
        let each = |f: &Filter, from: &[f32], to: &mut [f32], relu: bool| {
            let (a, b) = (self.bins * f.m, self.bins * f.n);
            let to = Shards::new(to);
            // SAFETY: every task writes its own frame.
            pool.run(frames, &|t| f.run(&from[t * a..][..a], f.m, self.bins, relu, unsafe { to.piece(t * b, b) }));
        };
        x.resize(frames * self.bins * self.first.n, 0.0);
        each(&self.first, spec, x, true);
        let (mut t, mut bins) = (frames, self.bins);
        for ((block, f), skip) in self.down.iter().zip(skips.iter_mut()) {
            block.run(pool, t, x, y);
            std::mem::swap(x, skip);
            (t, bins) = (t / 2, bins / 2);
            let c = f.m / 4;
            x.resize(t * bins * f.n, 0.0);
            let (from, to) = (&*skip, Shards::new(x));
            pool.run(t, &|t| {
                SCRATCH.with_borrow_mut(|s| {
                    // Two frames side by side make every 2 x 2 square one piece.
                    let row = 2 * bins * c;
                    let s = sized(&mut s[0], 2 * row);
                    for d in 0..2 {
                        for (b, v) in from[(2 * t + d) * row..][..row].chunks_exact(c).enumerate() {
                            s[(2 * b + d) * c..][..c].copy_from_slice(v);
                        }
                    }
                    // SAFETY: every task writes its own frame.
                    f.run(s, f.m, bins, true, unsafe { to.piece(t * bins * f.n, bins * f.n) });
                })
            });
        }
        self.middle.run(pool, t, x, y);
        for ((f, block), skip) in self.up.iter().zip(skips.iter().rev()) {
            let c = f.n / 4;
            y.resize(4 * t * bins * c, 0.0);
            let (from, to) = (&*x, Shards::new(y));
            pool.run(t, &|t| {
                SCRATCH.with_borrow_mut(|s| {
                    let s = sized(&mut s[0], bins * f.n);
                    f.run(&from[t * bins * f.m..][..bins * f.m], f.m, bins, true, s);
                    let row = 2 * bins * c;
                    for d in 0..2 {
                        // SAFETY: every task writes its own two frames.
                        let o = unsafe { to.piece((2 * t + d) * row, row) };
                        let k = &skip[(2 * t + d) * row..][..row];
                        for ((o, k), v) in o.chunks_exact_mut(2 * c).zip(k.chunks_exact(2 * c)).zip(s.chunks_exact(4 * c)) {
                            for ((o, k), v) in o.iter_mut().zip(k).zip(&v[2 * d * c..]) {
                                *o = v * k;
                            }
                        }
                    }
                })
            });
            std::mem::swap(x, y);
            (t, bins) = (2 * t, 2 * bins);
            block.run(pool, t, x, y);
        }
        each(&self.last, x, spec, false);
    }

    /// Spectrum of one frame's samples, made from short ones.
    fn forward(&self, z: &mut [Cpx], parts: &mut [Cpx]) {
        let pieces = parts.len() / SHORT;
        for (r, part) in parts.chunks_exact_mut(SHORT).enumerate() {
            part.iter_mut().enumerate().for_each(|(i, v)| *v = z[pieces * i + r]);
            self.fft.forward(part);
        }
        for (k, z) in z.iter_mut().enumerate() {
            *z = parts[k % SHORT];
            for r in 1..pieces {
                let v = parts[r * SHORT + k % SHORT].mul(self.twist[r * k % self.long]);
                *z = Cpx { re: z.re + v.re, im: z.im + v.im };
            }
        }
    }

    /// Returns only the voices in `x`, whose length must be `HOP` times one
    /// less than a multiple of [`GRAIN`].
    pub fn extract(&self, pool: &Pool, w: &mut Work, x: &[Frame], out: &mut Vec<Frame>) {
        let frames = x.len() / HOP + 1;
        assert!(x.len().is_multiple_of(HOP) && x.len() > self.long);
        let row = self.bins * PARTS;
        w.spec.resize(frames * row, 0.0);
        let top = if self.highs { self.long / 2 - self.bins } else { 0 };
        w.above.resize(frames * top * 2, Cpx::default());
        w.edge.resize(frames, 0.0);
        let (spec, above, edge) = (Shards::new(&mut w.spec), Shards::new(&mut w.above), Shards::new(&mut w.edge));
        let at = |f: usize, i: usize| (f * HOP + i) as isize - (self.long / 2) as isize;
        pool.run(frames, &|f| {
            // Left goes in the real part and right in the imaginary part.
            let mut z: Vec<Cpx> = (0..self.long)
                .map(|i| {
                    let p = at(f, i).unsigned_abs();
                    let s = x[if p < x.len() { p } else { 2 * (x.len() - 1) - p }];
                    Cpx { re: s[0] * self.hann[i], im: s[1] * self.hann[i] }
                })
                .collect();
            self.forward(&mut z, &mut vec![Cpx::default(); self.long]);
            // SAFETY: every task writes its own frame.
            let s = unsafe { spec.piece(f * row, row) };
            for (k, s) in s.chunks_exact_mut(PARTS).enumerate() {
                let (a, b) = (z[k], z[(self.long - k) % self.long]);
                s[0] = 0.5 * (a.re + b.re);
                s[1] = 0.5 * (a.im - b.im);
                s[2] = 0.5 * (a.im + b.im);
                s[3] = 0.5 * (b.re - a.re);
            }
            if top > 0 {
                // SAFETY: as above.
                let (o, e) = unsafe { (above.piece(f * top * 2, top * 2), edge.piece(f, 1)) };
                o[..top].copy_from_slice(&z[self.bins..][..top]);
                o[top..].copy_from_slice(&z[self.long - self.bins - top + 1..][..top]);
                e[0] = near_top(s);
            }
        });
        self.net(pool, w, frames);

        // Back to sound; the frames overlap, so they are added in order.
        let mut waves = std::mem::take(&mut w.y);
        waves.resize(frames * self.long * 2, 0.0);
        let to = Shards::new(&mut waves);
        pool.run(frames, &|f| {
            let mut z = vec![Cpx::default(); self.long];
            for (k, s) in w.spec[f * row..][..row].chunks_exact(PARTS).enumerate() {
                // Conjugated, because a forward transform then works as inverse.
                let (l, r) = (Cpx { re: s[0], im: s[1] }, Cpx { re: s[2], im: s[3] });
                z[k] = Cpx { re: l.re - r.im, im: -(l.im + r.re) };
                if k > 0 {
                    z[self.long - k] = Cpx { re: l.re + r.im, im: l.im - r.re };
                }
            }
            if top > 0 {
                let g = (near_top(&w.spec[f * row..][..row]) / w.edge[f].max(1e-12)).sqrt().min(1.0);
                let (lo, hi) = w.above[f * top * 2..][..top * 2].split_at(top);
                let quieter = |v: &Cpx| Cpx { re: v.re * g, im: -v.im * g };
                z[self.bins..][..top].iter_mut().zip(lo).for_each(|(z, v)| *z = quieter(v));
                z[self.long - self.bins - top + 1..][..top].iter_mut().zip(hi).for_each(|(z, v)| *z = quieter(v));
            }
            self.forward(&mut z, &mut vec![Cpx::default(); self.long]);
            // SAFETY: every task writes its own frame.
            let o = unsafe { to.piece(f * self.long * 2, self.long * 2) };
            for ((o, z), h) in o.chunks_exact_mut(2).zip(&z).zip(&self.hann) {
                (o[0], o[1]) = (z.re * h / self.long as f32, -z.im * h / self.long as f32);
            }
        });
        out.clear();
        out.resize(x.len(), [0.0; 2]);
        w.weight.clear();
        w.weight.resize(x.len(), 0.0);
        for (f, wave) in waves.chunks_exact(self.long * 2).enumerate() {
            for (i, v) in wave.chunks_exact(2).enumerate() {
                if let Some(o) = usize::try_from(at(f, i)).ok().filter(|&p| p < x.len()) {
                    out[o] = [out[o][0] + v[0], out[o][1] + v[1]];
                    w.weight[o] += self.hann[i] * self.hann[i];
                }
            }
        }
        out.iter_mut().zip(&w.weight).for_each(|(o, w)| *o = o.map(|v| v * self.gain / w));
        w.y = waves;
    }
}

/// Energy in the highest fifth of what a network sees of one frame.
fn near_top(spec: &[f32]) -> f32 {
    spec[spec.len() / 5 * 4..].iter().map(|v| v * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(v: Voice, level: f32, want: &[u8]) {
        let frames = 32;
        let bins = v.bins;
        let mut w = Work { spec: vec![0.0; frames * bins * PARTS], ..Work::default() };
        for i in 0..w.spec.len() {
            let (p, f, t) = (i / (bins * frames), i / frames % bins, i % frames);
            let v = (i * 7919 % 10007) as f32 / 10007.0 - 0.5;
            w.spec[(t * bins + f) * PARTS + p] = v * level / (1.0 + f as f32 / 32.0);
        }
        v.net(&Pool::new(4), &mut w, frames);
        let want = want.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let (mut err, mut peak, mut n) = (0f32, 0f32, 0);
        for (i, want) in want.enumerate() {
            let (p, f, t) = (i / (bins.div_ceil(13) * frames), i / frames % bins.div_ceil(13) * 13, i % frames);
            err = err.max((w.spec[(t * bins + f) * PARTS + p] - want).abs());
            peak = peak.max(want.abs());
            n += 1;
        }
        assert!(n == PARTS * frames * bins.div_ceil(13) && peak > 0.1 && err < 1e-4 * peak, "error {err} of {peak}");
    }

    #[test]
    fn full_matches_reference() {
        matches(Voice::new(Size::Full), 20.0, include_bytes!("../tests/data/voice.bin"));
    }

    #[test]
    fn small_matches_reference() {
        matches(Voice::new(Size::Small), 20.0, include_bytes!("../tests/data/voice-small.bin"));
    }

    #[test]
    fn sounds_matches_reference() {
        matches(Voice::sounds(), 1.0, include_bytes!("../tests/data/sounds.bin"));
    }

    #[test]
    fn long_spectrum_finds_a_tone() {
        let v = Voice::new(Size::Small);
        let mut z: Vec<Cpx> = (0..v.long).map(|i| v.twist[i * 700 % v.long]).map(|t| Cpx { re: t.re, im: -t.im }).collect();
        v.forward(&mut z, &mut vec![Cpx::default(); v.long]);
        for (k, z) in z.iter().enumerate() {
            let want = if k == 700 { v.long as f32 } else { 0.0 };
            assert!((z.re - want).abs() < 0.05 && z.im.abs() < 0.05, "bin {k}: {z:?}");
        }
    }
}
