//! The strong voice model, for computers with a good graphics chip: a "Mel-Band
//! RoFormer". It cuts the spectrum into 60 bands and lets every band look at
//! every moment, then every moment at every band, six times. What it learned is
//! not part of this program; `tools/export_strong.py` makes the file.

use crate::fft::{Cpx, Fft, N};
use crate::gpu::{Buffer, Gpu, Program, Recorder, Tape};
use crate::pool::{Pool, Shards};
use crate::stream::Frame;
use crate::weights::Weights;
use std::collections::HashMap;
use std::time::Instant;

/// Samples between two moments.
pub const HOP: usize = 441;
const BINS: usize = N / 2 + 1;
const BANDS: usize = 60;
/// Numbers for each band and moment.
const DIM: usize = 384;
const HIDDEN: usize = 4 * DIM;
const HEADS: usize = 8;
const HEAD: usize = 64;
const DEPTH: usize = 6;
/// Samples it hears at once in live mode and for files: 3 s, 304 moments.
pub const WINDOW: usize = 303 * HOP;
/// Every file of this model has the same size.
const FILE: usize = 457_484_838;

fn wide(n: usize) -> usize {
    n.next_multiple_of(16)
}

struct Programs {
    matmul: Program,
    /// Rows and columns that one group of it makes.
    tile: usize,
    bias: Program,
    add: Program,
    gelu: Program,
    tanh: Program,
    norm: Program,
    heads: Program,
    shares: Program,
    gather: Program,
    glu: Program,
}

/// One band: first bin, bins, and where its numbers start in a row, before and
/// after the network.
struct Band {
    bin: usize,
    bins: usize,
    from: usize,
    to: usize,
}

/// Memory and recorded work for windows of one length.
struct Plan {
    times: usize,
    input: Buffer,
    output: Buffer,
    on_chip: Vec<Buffer>,
    tape: Tape,
}

pub struct Strong {
    gpu: Gpu,
    p: Programs,
    weights: HashMap<String, u64>,
    bands: Vec<Band>,
    /// Numbers in a row of the input and of the output.
    row: usize,
    out_row: usize,
    plan: Option<Plan>,
    fft: Fft,
    hann: Vec<f32>,
    /// The chip stopped working; it is not asked again.
    broken: bool,
}

/// Where the model's file belongs, unless told otherwise.
pub fn default_file() -> std::path::PathBuf {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    var("XDG_DATA_HOME")
        .or_else(|| var("LOCALAPPDATA"))
        .or_else(|| var("HOME").map(|h| h.join(".local/share")))
        .unwrap_or_default()
        .join("mute-music")
        .join("strong.bin")
}

/// The graphics chip that would run the model, or why there is none.
pub fn chip() -> Result<String, String> {
    Gpu::new().map(|g| g.name.clone())
}

/// Whether anything is installed to use graphics chips with.
pub fn has_driver() -> bool {
    // SAFETY: only looks the library up.
    unsafe { crate::gpu::driver() }.is_some()
}

impl Strong {
    /// Loads the model onto the graphics chip.
    pub fn new(file: &[u8]) -> Result<Strong, String> {
        if file.len() != FILE || !file.starts_with(b"MMW2") {
            return Err("this is not a complete file of the strong model; remove it and get it again with: mute-music get strong".into());
        }
        let mut gpu = Gpu::new()?;
        let matmul = match gpu.matrix {
            Some(true) => gpu.program(include_bytes!("shaders/matmul32.spv"), true),
            Some(false) => gpu.program(include_bytes!("shaders/matmul16.spv"), true),
            None => gpu.program(include_bytes!("shaders/matmul.spv"), false),
        }?;
        let load = |code: &[u8]| gpu.program(code, false);
        let p = Programs {
            matmul,
            tile: if gpu.matrix.is_some() { 64 } else { 32 },
            bias: load(include_bytes!("shaders/bias.spv"))?,
            add: load(include_bytes!("shaders/add.spv"))?,
            gelu: load(include_bytes!("shaders/gelu.spv"))?,
            tanh: load(include_bytes!("shaders/tanh.spv"))?,
            norm: load(include_bytes!("shaders/norm.spv"))?,
            heads: load(include_bytes!("shaders/heads.spv"))?,
            shares: load(include_bytes!("shaders/shares.spv"))?,
            gather: load(include_bytes!("shaders/gather.spv"))?,
            glu: load(include_bytes!("shaders/glu.spv"))?,
        };

        let mut w = Weights::parse(file);
        let mut names: Vec<String> = w.names().into_iter().map(String::from).collect();
        names.sort();
        if !names.iter().any(|n| n == "bands") || names.len() != 673 {
            return Err("this is not a file of the strong model".into());
        }
        let (_, b) = w.take("bands");
        let (mut bands, mut from, mut to) = (vec![], 0, 0);
        for b in b.chunks_exact(2) {
            let bins = b[1] as usize;
            bands.push(Band { bin: b[0] as usize, bins, from, to });
            from += wide(4 * bins);
            to += 4 * bins;
        }
        // In parts, so that no copy of the whole model is needed.
        let (mut weights, mut part, mut inside) = (HashMap::new(), Vec::<u16>::new(), vec![]);
        for (i, name) in names.iter().enumerate() {
            if name != "bands" {
                inside.push((name.clone(), 2 * part.len() as u64));
                part.extend(w.take_half(name));
                part.resize(part.len().next_multiple_of(32), 0);
            }
            if part.len() > 32 << 20 || i + 1 == names.len() {
                let at = gpu.load(&part)?.at;
                weights.extend(inside.drain(..).map(|(n, o)| (n, at + o)));
                part.clear();
            }
        }
        let hann = (0..N).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos()) as f32).collect();
        Ok(Strong { gpu, p, weights, bands, row: from, out_row: to, plan: None, fft: Fft::new(), hann, broken: false })
    }

    pub fn chip(&self) -> &str {
        &self.gpu.name
    }

    /// Finds the voices in `x`, which should always have the same length. Gives up
    /// with `false` if the answer is not there at `end`; the chip may then still
    /// be busy with it when the next question comes.
    pub fn extract(&mut self, pool: &Pool, x: &[Frame], end: Instant, out: &mut Vec<Frame>) -> Result<bool, String> {
        assert!(x.len() > N);
        if self.broken {
            return Err("the graphics chip stopped working earlier".into());
        }
        let r = self.ask(pool, x, end, out);
        self.broken = r.is_err();
        r
    }

    fn ask(&mut self, pool: &Pool, x: &[Frame], end: Instant, out: &mut Vec<Frame>) -> Result<bool, String> {
        // The chip may still use the memory that is about to be filled.
        if self.gpu.running() && !self.gpu.finished(end - Instant::now())? {
            return Ok(false);
        }
        let times = x.len() / HOP + 1;
        if self.plan.as_ref().is_none_or(|p| p.times != times) {
            self.prepare(times)?;
        }
        let plan = self.plan.as_mut().unwrap();
        // The spectrum of both channels, and its bins sorted into bands.
        let mut spec = vec![[Cpx::default(); 2]; times * BINS];
        let (fft, hann, bands) = (&self.fft, &self.hann, &self.bands);
        let input = Shards::new(plan.input.half_mut());
        let shared = Shards::new(&mut spec);
        let row = self.row;
        pool.run(times, &|t| {
            // Safety: every task has its own moment.
            let (spec, input) = unsafe { (shared.piece(t * BINS, BINS), input.piece(t * row, row)) };
            let mut z = [Cpx::default(); N];
            for (i, z) in z.iter_mut().enumerate() {
                let f = x[mirror((t * HOP + i) as isize - (N / 2) as isize, x.len())];
                *z = Cpx { re: f[0] * hann[i], im: f[1] * hann[i] };
            }
            fft.forward(&mut z);
            for (k, s) in spec.iter_mut().enumerate() {
                let (a, b) = (z[k], z[(N - k) % N]);
                *s = [Cpx { re: 0.5 * (a.re + b.re), im: 0.5 * (a.im - b.im) }, Cpx { re: 0.5 * (a.im + b.im), im: 0.5 * (b.re - a.re) }];
            }
            for b in bands {
                for (to, s) in input[b.from..].chunks_exact_mut(4).zip(&spec[b.bin..b.bin + b.bins]) {
                    to.copy_from_slice(&[s[0].re, s[0].im, s[1].re, s[1].im].map(to_half));
                }
            }
        });
        self.gpu.begin(&plan.tape)?;
        if !self.gpu.finished(end - Instant::now())? {
            return Ok(false);
        }

        // The answer: a factor for every bin, the mean where bands overlap.
        let answer = plan.output.half();
        let out_row = self.out_row;
        let mut waves = vec![[0.0f32; 2]; times * N];
        let shared = Shards::new(&mut waves);
        pool.run(times, &|t| {
            // Safety: every task has its own moment.
            let wave = unsafe { shared.piece(t * N, N) };
            let mut mask = [[0.0f32; 5]; BINS];
            for b in bands {
                let m = &answer[t * out_row + b.to..][..4 * b.bins];
                for (sum, m) in mask[b.bin..].iter_mut().zip(m.chunks_exact(4)) {
                    (0..4).for_each(|i| sum[i] += from_half(m[i]));
                    sum[4] += 1.0;
                }
            }
            let mut z = [Cpx::default(); N];
            for (k, m) in mask.iter().enumerate() {
                let n = 1.0 / m[4].max(1.0);
                let s = spec[t * BINS + k];
                let l = s[0].mul(Cpx { re: m[0] * n, im: m[1] * n });
                let r = s[1].mul(Cpx { re: m[2] * n, im: m[3] * n });
                if k == 0 || k == N / 2 {
                    z[k] = Cpx { re: l.re, im: r.re };
                } else {
                    z[k] = Cpx { re: l.re - r.im, im: l.im + r.re };
                    z[N - k] = Cpx { re: l.re + r.im, im: r.re - l.im };
                }
            }
            fft.inverse(&mut z);
            wave.iter_mut().zip(&z).zip(hann).for_each(|((w, z), h)| *w = [z.re * h, z.im * h]);
        });
        out.clear();
        out.resize(x.len(), [0.0; 2]);
        let mut weight = vec![0.0f32; x.len()];
        for t in 0..times {
            let skip = (N / 2).saturating_sub(t * HOP);
            let at = t * HOP + skip - N / 2;
            for ((o, n), (w, h)) in out[at..].iter_mut().zip(&mut weight[at..]).zip(waves[t * N + skip..(t + 1) * N].iter().zip(&hann[skip..])) {
                *o = [o[0] + w[0], o[1] + w[1]];
                *n += h * h;
            }
        }
        out.iter_mut().zip(&weight).for_each(|(o, n)| *o = o.map(|v| v / n.max(1e-6)));
        Ok(true)
    }

    /// Gets memory and records the work for windows of `times` moments.
    fn prepare(&mut self, times: usize) -> Result<(), String> {
        if let Some(p) = self.plan.take() {
            self.gpu.drop_tape(p.tape);
            [p.input, p.output].into_iter().chain(p.on_chip).for_each(|b| self.gpu.drop_buffer(b));
        }
        let long = wide(times);
        let tokens = wide(long * BANDS);
        let raw_row: usize = self.bands.iter().map(|b| wide(8 * b.bins)).sum();
        let square = (BANDS * long * long).max(long * 64 * 64) * HEADS;
        let each = (BANDS * long).max(long * 64) * HEADS * HEAD;
        // cos and sin for every place.
        let turns: Vec<u16> = (0..long.max(BANDS))
            .flat_map(|p| (0..HEAD / 2).map(move |j| p as f64 / 10_000f64.powf(j as f64 / (HEAD / 2) as f64)))
            .flat_map(|a| [to_half(a.cos() as f32), to_half(a.sin() as f32)])
            .collect();
        let g = &mut self.gpu;
        let turns = g.load(&turns)?;
        let input = g.buffer(2 * long * self.row, true)?;
        let output = g.buffer(2 * long * self.out_row, true)?;
        let mut on_chip = vec![];
        let mut room = |numbers: usize| -> Result<u64, String> {
            on_chip.push(g.buffer(2 * numbers, false)?);
            Ok(on_chip.last().unwrap().at)
        };
        let m = Room {
            x: room(tokens * DIM)?,
            normed: room((tokens * DIM).max(long * self.row))?,
            hidden: room(tokens * HIDDEN)?,
            hidden2: room(tokens * HIDDEN)?,
            gates: room(tokens * 16)?,
            q: room(each)?,
            k: room(each)?,
            v: room(each)?,
            shares: room(square)?,
            answers: room(each)?,
            heads: room(tokens * HEADS * HEAD)?,
            small: room(tokens * DIM)?,
            raw: room(long * raw_row)?,
            turns: turns.at,
        };
        let far = room(long * self.row)?;
        let near = room(long * self.out_row)?;
        // The chip works on its own memory; what goes in and out is copied.
        let (far, near) = (on_chip.iter().position(|b| b.at == far).unwrap(), on_chip.iter().position(|b| b.at == near).unwrap());
        on_chip.push(turns);
        let (p, w, bands) = (&self.p, &self.weights, &self.bands);
        let (row, out_row) = (self.row, self.out_row);
        let tape = self.gpu.record(|r| {
            let j = Jobs { r, p, w, m: &m, times };
            r.copy(&input, &on_chip[far]);
            j.split(bands, on_chip[far].at, row);
            for d in 0..DEPTH {
                j.transformer(&format!("layers.{d}.0"), true);
                j.transformer(&format!("layers.{d}.1"), false);
            }
            j.masks(bands, on_chip[near].at, raw_row, out_row);
            r.copy(&on_chip[near], &output);
        })?;
        self.plan = Some(Plan { times, input, output, on_chip, tape });
        Ok(())
    }
}

/// Addresses of the memory that the steps share.
struct Room {
    x: u64,
    normed: u64,
    hidden: u64,
    hidden2: u64,
    gates: u64,
    q: u64,
    k: u64,
    v: u64,
    shares: u64,
    answers: u64,
    heads: u64,
    small: u64,
    raw: u64,
    turns: u64,
}

/// A matrix in memory: address, numbers from row to row, and from one matrix to
/// the next.
type Mat = (u64, usize, usize);

struct Jobs<'a> {
    r: &'a Recorder<'a>,
    p: &'a Programs,
    w: &'a HashMap<String, u64>,
    m: &'a Room,
    times: usize,
}

impl Jobs<'_> {
    fn w(&self, name: &str) -> u64 {
        *self.w.get(name).unwrap_or_else(|| panic!("missing weight {name}"))
    }

    fn matmul(&self, a: Mat, b: Mat, c: Mat, [rows, cols, inner]: [usize; 3], batch: usize) {
        let sizes = [rows, cols, inner, a.1, b.1, c.1, a.2, b.2, c.2].map(|v| v as u32);
        self.r.run(self.p.matmul, &[a.0, b.0, c.0], &sizes, [cols.div_ceil(self.p.tile), rows.div_ceil(self.p.tile), batch]);
    }

    fn norm(&self, a: u64, b: u64, g: u64, rows: usize, cols: usize, row: usize) {
        self.r.run(self.p.norm, &[a, b, g], &[rows, cols, row, row].map(|v| v as u32), [rows, 1, 1]);
    }

    fn bend(&self, p: Program, a: u64, b: u64, rows: usize, cols: usize, [a_row, b_row]: [usize; 2]) {
        self.r.run(p, &[a, b], &[rows, cols, a_row, b_row].map(|v| v as u32), [rows, cols.div_ceil(64), 1]);
    }

    /// From the spectrum to `DIM` numbers for each band and moment.
    fn split(&self, bands: &[Band], from: u64, row: usize) {
        let (r, m) = (self.r, self.m);
        for (i, b) in bands.iter().enumerate() {
            let o = 2 * b.from as u64;
            self.norm(from + o, m.normed + o, self.w(&format!("split.{i}.0.gamma")), self.times, 4 * b.bins, row);
        }
        r.then();
        let to = |i: usize| (m.x + 2 * (i * DIM) as u64, BANDS * DIM, 0);
        for (i, b) in bands.iter().enumerate() {
            let n = wide(4 * b.bins);
            let w = (self.w(&format!("split.{i}.1.weight")), DIM, 0);
            self.matmul((m.normed + 2 * b.from as u64, row, 0), w, to(i), [self.times, DIM, n], 1);
        }
        r.then();
        for i in 0..BANDS {
            self.bend(self.p.bias, to(i).0, self.w(&format!("split.{i}.1.bias")), self.times, DIM, [BANDS * DIM, 0]);
        }
        r.then();
    }

    /// Every place looks at all others: moments of a band if `along`, or bands of
    /// a moment. Then each number set goes through a small network by itself.
    fn transformer(&self, name: &str, along: bool) {
        let (r, p, m) = (self.r, self.p, self.m);
        let rows = self.times * BANDS;
        let w = |n: &str| self.w(&format!("{name}.{n}"));
        let (sequences, places, steps) = if along { (BANDS, self.times, [1, BANDS]) } else { (self.times, BANDS, [BANDS, 1]) };
        let n = wide(places);
        let inner = HEADS * HEAD;

        self.norm(m.x, m.normed, w("layers.0.0.norm.gamma"), rows, DIM, DIM);
        r.then();
        self.matmul((m.normed, DIM, 0), (w("layers.0.0.to_qkv.weight"), 3 * inner, 0), (m.hidden, 3 * inner, 0), [rows, 3 * inner, DIM], 1);
        self.matmul((m.normed, DIM, 0), (w("layers.0.0.to_gates.weight"), 16, 0), (m.gates, 16, 0), [rows, 16, DIM], 1);
        r.then();
        self.bend(p.bias, m.gates, w("layers.0.0.to_gates.bias"), rows, HEADS, [16, 0]);
        let sizes = [sequences, places, n, steps[0], steps[1]].map(|v| v as u32);
        r.run(p.heads, &[m.hidden, m.turns, m.q, m.k, m.v], &sizes, [sequences, places, HEADS / 2]);
        r.then();
        let batch = sequences * HEADS;
        self.matmul((m.q, HEAD, n * HEAD), (m.k, n, n * HEAD), (m.shares, n, n * n), [n, n, HEAD], batch);
        r.then();
        r.run(p.shares, &[m.shares], &[batch, places, n].map(|v| v as u32), [places, batch, 1]);
        r.then();
        self.matmul((m.shares, n, n * n), (m.v, HEAD, n * HEAD), (m.answers, HEAD, n * HEAD), [n, HEAD, n], batch);
        r.then();
        r.run(p.gather, &[m.answers, m.gates, m.heads], &sizes, [sequences, places, HEADS]);
        r.then();
        self.matmul((m.heads, inner, 0), (w("layers.0.0.to_out.0.weight"), DIM, 0), (m.small, DIM, 0), [rows, DIM, inner], 1);
        r.then();
        self.bend(p.add, m.x, m.small, rows, DIM, [DIM, DIM]);
        r.then();

        self.norm(m.x, m.normed, w("layers.0.1.net.0.gamma"), rows, DIM, DIM);
        r.then();
        self.matmul((m.normed, DIM, 0), (w("layers.0.1.net.1.weight"), HIDDEN, 0), (m.hidden, HIDDEN, 0), [rows, HIDDEN, DIM], 1);
        r.then();
        self.bend(p.gelu, m.hidden, w("layers.0.1.net.1.bias"), rows, HIDDEN, [HIDDEN, 0]);
        r.then();
        self.matmul((m.hidden, HIDDEN, 0), (w("layers.0.1.net.4.weight"), DIM, 0), (m.small, DIM, 0), [rows, DIM, HIDDEN], 1);
        r.then();
        self.bend(p.bias, m.small, w("layers.0.1.net.4.bias"), rows, DIM, [DIM, 0]);
        r.then();
        self.bend(p.add, m.x, m.small, rows, DIM, [DIM, DIM]);
        r.then();
        self.norm(m.x, m.x, w("norm.gamma"), rows, DIM, DIM);
        r.then();
    }

    /// From the numbers of each band to a factor for each of its bins.
    fn masks(&self, bands: &[Band], to: u64, raw_row: usize, out_row: usize) {
        let (r, p, m, rows) = (self.r, self.p, self.m, self.times);
        let w = |i: usize, n: &str| self.w(&format!("mask.{i}.0.{n}"));
        let at = |base: u64, i: usize, n: usize| (base + 2 * (i * n) as u64, BANDS * n, 0);
        let wide_layer = |from: (u64, usize), n: &str, into: u64| {
            for i in 0..BANDS {
                self.matmul(at(from.0, i, from.1), (w(i, &format!("{n}.weight")), HIDDEN, 0), at(into, i, HIDDEN), [rows, HIDDEN, from.1], 1);
            }
            r.then();
            for i in 0..BANDS {
                self.bend(p.tanh, at(into, i, HIDDEN).0, w(i, &format!("{n}.bias")), rows, HIDDEN, [BANDS * HIDDEN, 0]);
            }
            r.then();
        };
        wide_layer((m.x, DIM), "0", m.hidden);
        wide_layer((m.hidden, HIDDEN), "2", m.hidden2);
        let raw: Vec<u64> = bands.iter().scan(0, |at, b| Some(m.raw + 2 * std::mem::replace(at, *at + wide(8 * b.bins)) as u64)).collect();
        for (i, b) in bands.iter().enumerate() {
            let n = wide(8 * b.bins);
            self.matmul(at(m.hidden2, i, HIDDEN), (w(i, "4.weight"), n, 0), (raw[i], raw_row, 0), [rows, n, HIDDEN], 1);
        }
        r.then();
        for (i, b) in bands.iter().enumerate() {
            self.bend(p.bias, raw[i], w(i, "4.bias"), rows, 8 * b.bins, [raw_row, 0]);
        }
        r.then();
        for (i, b) in bands.iter().enumerate() {
            let sizes = [rows, 4 * b.bins, raw_row, out_row].map(|v| v as u32);
            r.run(p.glu, &[raw[i], to + 2 * b.to as u64], &sizes, [rows, (4 * b.bins).div_ceil(64), 1]);
        }
        r.then();
    }
}

/// The sound goes on mirrored beyond its ends.
fn mirror(i: isize, n: usize) -> usize {
    let i = i.unsigned_abs();
    if i < n { i } else { 2 * (n - 1) - i }
}

fn to_half(v: f32) -> u16 {
    let b = v.to_bits();
    let s = (b >> 16 & 0x8000) as u16;
    let a = v.abs();
    if a >= 65_520.0 {
        return s | 0x7bff;
    }
    if a < 6.103_515_6e-5 {
        return s | (a * 16_777_216.0).round_ties_even() as u16;
    }
    // Rounds to the nearest; a carry goes into the exponent, as it should.
    let r = (b & 0x7fff_ffff) + 0x0fff + (b >> 13 & 1);
    s | ((r >> 13) - (112 << 10)) as u16
}

fn from_half(h: u16) -> f32 {
    let s = (h as u32 & 0x8000) << 16;
    let v = f32::from_bits((h as u32 & 0x7fff) << 13) * f32::from_bits((254 - 15) << 23);
    f32::from_bits(v.to_bits() | s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_numbers() {
        for h in 0..0x7c00u16 {
            assert_eq!(to_half(from_half(h)), h);
            assert_eq!(to_half(-from_half(h)), h | 0x8000);
        }
        assert_eq!((to_half(1.0), to_half(0.1), to_half(1e9)), (0x3c00, 0x2e66, 0x7bff));
    }

    /// Needs the model's file in `STRONG`, and sound (f32, stereo) in `STRONG_IN`;
    /// writes the voices to `STRONG_OUT`.
    #[test]
    fn whole_model() {
        let Ok(file) = std::env::var("STRONG") else { return };
        let data = std::fs::read(std::env::var("STRONG_IN").unwrap()).unwrap();
        let x: Vec<Frame> = data.chunks_exact(8).map(|b| [0, 4].map(|i| f32::from_le_bytes(b[i..i + 4].try_into().unwrap()))).collect();
        let t = std::time::Instant::now();
        let mut m = Strong::new(&std::fs::read(file).unwrap()).unwrap();
        println!("{} (matrices {:?}): loaded in {:.2} s", m.chip(), m.gpu.matrix, t.elapsed().as_secs_f32());
        let (pool, mut y) = (Pool::new(8), vec![]);
        for _ in 0..std::env::var("STRONG_TIMES").map_or(1, |v| v.parse().unwrap()) {
            let t = std::time::Instant::now();
            assert!(m.extract(&pool, &x, Instant::now() + std::time::Duration::from_secs(20), &mut y).unwrap());
            println!("{:.2} s of sound in {:.0} ms", x.len() as f32 / 44_100.0, t.elapsed().as_secs_f32() * 1e3);
        }
        let out: Vec<u8> = y.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(std::env::var("STRONG_OUT").unwrap(), out).unwrap();
    }
}
