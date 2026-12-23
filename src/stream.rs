//! Turns the windowed network into a continuous stereo stream.
//!
//! The network sees the most recent [`Config::window`] of audio. Each step
//! takes the new samples, cleans the window, and hands out the part that is
//! old enough to have a little future context (`lookahead`). Neighbouring
//! steps are crossfaded so no seams are heard.

use crate::fft::{Cpx, Fft, N};
use crate::net::{Net, Work, BINS, PASSES};
use crate::pool::Pool;
use crate::singing::Gate;
use std::sync::Arc;

pub const RATE: usize = 44100;
const HOP: usize = 512;
/// Quieter than this (about -80 dBFS) counts as silence and is passed through.
const SILENCE: f32 = 1e-4;

/// One stereo sample.
pub type Frame = [f32; 2];

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Samples the network looks at.
    pub window: usize,
    /// Samples of future context kept back before audio is released.
    pub lookahead: usize,
    /// Crossfade between steps, in samples.
    pub fade: usize,
    /// Refinement passes, 1 to 8. Below 8 the result gets clearly worse.
    pub passes: usize,
    /// How much of the music is left in: 0 removes it, 1 changes nothing.
    pub music: f32,
    /// Leave singing without instruments in.
    pub keep_singing: bool,
    /// Future context for telling singing from speech, in samples.
    pub ahead: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self::live()
    }
}

impl Config {
    /// For listening live: little delay.
    pub const fn live() -> Config {
        Config { window: 344 * HOP, lookahead: 8 * HOP, fade: 2 * HOP, passes: PASSES, music: 0.0, keep_singing: false, ahead: 0 }
    }

    /// The same with a quarter less work, for slower computers.
    pub const fn live_light() -> Config {
        Config { window: 256 * HOP, ..Config::live() }
    }

    /// For files, where delay does not matter: more context from the future.
    pub const fn files() -> Config {
        Config { lookahead: 43 * HOP, ahead: 190 * 440, ..Config::live() }
    }

    /// Most new samples one step can take.
    pub fn max_step(&self) -> usize {
        self.window - self.lookahead - self.fade - N
    }

    fn finds_singing(&self) -> bool {
        !self.keep_singing && self.music < 1.0
    }

    /// Samples by which the output of a step trails its input.
    pub fn delay(&self) -> usize {
        self.lookahead + self.fade + if self.finds_singing() { self.ahead } else { 0 }
    }
}

pub struct Remover {
    net: Arc<Net>,
    pool: Arc<Pool>,
    pub cfg: Config,
    fft: Fft,
    hann: Vec<f32>,
    work: Work,
    /// Last `window` input samples.
    hist: Vec<Frame>,
    /// End of the previous step's output, to be crossfaded with the next.
    tail: Vec<Frame>,
    z: Vec<Cpx>,
    spec: Vec<f32>,
    mask: Vec<f32>,
    buf: Vec<Frame>,
    weight: Vec<f32>,
    gate: Option<Gate>,
}

impl Remover {
    pub fn new(net: Arc<Net>, pool: Arc<Pool>, cfg: Config) -> Remover {
        assert!(cfg.window.is_multiple_of(HOP) && cfg.window > cfg.lookahead + cfg.fade + N);
        let hann = (0..N)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos()) as f32)
            .collect();
        Remover {
            net,
            pool,
            cfg,
            fft: Fft::new(),
            hann,
            work: Work::default(),
            hist: vec![[0.0; 2]; cfg.window],
            tail: vec![[0.0; 2]; cfg.fade],
            z: vec![],
            spec: vec![],
            mask: vec![],
            buf: vec![],
            weight: vec![],
            gate: cfg.finds_singing().then(|| Gate::new(cfg.ahead, cfg.music)),
        }
    }

    /// Takes new samples (at most [`Config::max_step`]) and appends the same
    /// number of cleaned samples, delayed by [`Config::delay`], to `out`.
    pub fn step(&mut self, input: &[Frame], out: &mut Vec<Frame>) {
        let (n, w) = (input.len(), self.cfg.window);
        assert!(n <= self.cfg.max_step());
        if n == 0 {
            return;
        }
        self.hist.copy_within(n.., 0);
        // Broken input must not poison the stream.
        for (h, x) in self.hist[w - n..].iter_mut().zip(input) {
            *h = x.map(|v| if v.is_finite() { v.clamp(-8.0, 8.0) } else { 0.0 });
        }
        let end = w - self.cfg.lookahead;
        let start = end - self.cfg.fade - n;
        let quiet = self.hist.iter().all(|f| f[0].abs() < SILENCE && f[1].abs() < SILENCE);
        if quiet || self.cfg.music >= 1.0 {
            self.buf.clear();
            self.buf.extend_from_slice(&self.hist[start..end]);
        } else {
            self.clean(start, end);
        }
        let fade = self.cfg.fade;
        for (i, (b, t)) in self.buf.iter_mut().zip(&self.tail).enumerate() {
            let g = (i as f32 + 0.5) / fade as f32;
            for c in 0..2 {
                b[c] = b[c] * g + t[c] * (1.0 - g);
            }
        }
        let from = out.len();
        out.extend_from_slice(&self.buf[..n]);
        if let Some(g) = &mut self.gate {
            g.process(&mut out[from..]);
        }
        self.tail.copy_from_slice(&self.buf[n..]);
    }

    /// Runs the network on the window; leaves cleaned `start..end` in `buf`.
    fn clean(&mut self, start: usize, end: usize) {
        let w = self.cfg.window;
        let frames = w / HOP + 1;
        self.z.resize(frames * N, Cpx::default());
        self.spec.resize(frames * 2 * BINS, 0.0);
        self.mask.resize(frames * 2 * BINS, 0.0);
        for f in 0..frames {
            let z = &mut self.z[f * N..][..N];
            for (i, (z, h)) in z.iter_mut().zip(&self.hann).enumerate() {
                // Mirror the signal at both ends of the window.
                let p = (f * HOP + i) as isize - (N / 2) as isize;
                let p = p.unsigned_abs();
                let s = self.hist[if p < w { p } else { 2 * (w - 1) - p }];
                *z = Cpx { re: s[0] * h, im: s[1] * h };
            }
            self.fft.forward(z);
            // Left is in the real part and right in the imaginary part; their
            // average is what the network listens to.
            let (re, im) = self.spec[f * 2 * BINS..][..2 * BINS].split_at_mut(BINS);
            for k in 0..BINS {
                let (a, b) = (z[k], z[(N - k) % N]);
                re[k] = 0.25 * (a.re + b.re + a.im + b.im);
                im[k] = 0.25 * (a.im - b.im - a.re + b.re);
            }
        }
        self.net.run(&self.pool, &mut self.work, &self.spec, &mut self.mask, self.cfg.passes);

        self.buf.clear();
        self.buf.resize(end - start, [0.0; 2]);
        self.weight.clear();
        self.weight.resize(end - start, 0.0);
        let keep = 1.0 - self.cfg.music.clamp(0.0, 1.0);
        for f in 0..frames {
            let at = (f * HOP) as isize - (N / 2) as isize;
            if at + N as isize <= start as isize || at >= end as isize {
                continue;
            }
            let z = &mut self.z[f * N..][..N];
            let (re, im) = self.mask[f * 2 * BINS..][..2 * BINS].split_at(BINS);
            for k in 0..BINS {
                let edge = k == 0 || k == N / 2;
                let m = Cpx {
                    re: 1.0 - keep * (1.0 - re[k]),
                    im: if edge { 0.0 } else { keep * im[k] },
                };
                z[k] = z[k].mul(m);
                if !edge {
                    z[N - k] = z[N - k].mul(Cpx { re: m.re, im: -m.im });
                }
            }
            self.fft.inverse(z);
            for (i, (z, h)) in z.iter().zip(&self.hann).enumerate() {
                let p = at + i as isize - start as isize;
                if p >= 0 && (p as usize) < self.buf.len() {
                    let b = &mut self.buf[p as usize];
                    b[0] += z.re * h;
                    b[1] += z.im * h;
                    self.weight[p as usize] += h * h;
                }
            }
        }
        for (b, w) in self.buf.iter_mut().zip(&self.weight) {
            let k = 1.0 / w.max(1e-6);
            *b = [b[0] * k, b[1] * k];
        }
    }

    /// Cleans a whole recording; the result lines up with the input.
    pub fn process_all(&mut self, input: &[Frame], step: usize, mut progress: impl FnMut(usize)) -> Vec<Frame> {
        let delay = self.cfg.delay();
        let mut out = Vec::with_capacity(input.len() + delay + step);
        let pad = vec![[0.0; 2]; delay];
        for part in [input, &pad] {
            for chunk in part.chunks(step.min(self.cfg.max_step())) {
                self.step(chunk, &mut out);
                progress(out.len().min(input.len()));
            }
        }
        out.drain(..delay);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remover(cfg: Config) -> Remover {
        Remover::new(Arc::new(Net::new()), Arc::new(Pool::new(4)), cfg)
    }

    fn noise(n: usize) -> Vec<Frame> {
        let mut s = 1u32;
        let mut r = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        (0..n).map(|_| [r() * 0.3, r() * 0.3]).collect()
    }

    fn small() -> Config {
        Config { window: 64 * HOP, lookahead: 4 * HOP, passes: 1, ..Config::default() }
    }

    #[test]
    fn keeping_all_music_changes_nothing_and_stays_aligned() {
        // Just under 1.0 so the network and both transforms really run.
        let x = noise(50_000);
        let y = remover(Config { music: 0.999_999, ..small() }).process_all(&x, 9_000, |_| {});
        assert_eq!(x.len(), y.len());
        let err = x.iter().zip(&y).map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs())).fold(0.0, f32::max);
        assert!(err < 1e-3, "largest error {err}");
    }

    #[test]
    fn uneven_steps_return_as_much_as_they_take() {
        let mut r = remover(small());
        let mut out = vec![];
        for n in [1, 700, 0, 4096, 333, 12_000] {
            let before = out.len();
            r.step(&noise(n), &mut out);
            assert_eq!(out.len() - before, n);
        }
        assert!(out.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn broken_samples_do_not_poison_the_stream() {
        let mut r = remover(small());
        let mut out = vec![];
        r.step(&[[f32::NAN, f32::INFINITY]; 3000], &mut out);
        r.step(&noise(12_000), &mut out);
        r.step(&noise(12_000), &mut out);
        assert!(out.iter().flatten().all(|v| v.is_finite()));
    }
}
