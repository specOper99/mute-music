//! Complex FFT for powers of two, by default 2048 points: enough to transform
//! a stereo frame in one go. A longer one for the voice networks.

use crate::kernels::{fft_join, fft_stages};
use std::f32::consts::PI;

pub const N: usize = 2048;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Cpx {
    pub re: f32,
    pub im: f32,
}

impl Cpx {
    #[inline(always)]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, o: Cpx) -> Cpx {
        Cpx { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
}

pub struct Fft {
    twiddle: Vec<Cpx>,
    swap: Vec<(u16, u16)>,
}

impl Default for Fft {
    fn default() -> Self {
        Self::new()
    }
}

impl Fft {
    pub fn new() -> Fft {
        Fft::sized(N)
    }

    /// `n` must be a power of two, at most 32768.
    pub fn sized(n: usize) -> Fft {
        assert!(n.is_power_of_two() && (2..=1 << 15).contains(&n));
        // Twiddles of all stages back to back: 1, 2, 4, ... n/2 entries.
        let mut twiddle = Vec::with_capacity(n);
        let mut half = 1;
        while half < n {
            for i in 0..half {
                let a = -PI as f64 * i as f64 / half as f64;
                twiddle.push(Cpx { re: a.cos() as f32, im: a.sin() as f32 });
            }
            half *= 2;
        }
        let bits = n.trailing_zeros();
        let swap = (0..n as u16)
            .map(|i| (i, i.reverse_bits() >> (16 - bits)))
            .filter(|(a, b)| a < b)
            .collect();
        Fft { twiddle, swap }
    }

    pub fn forward(&self, x: &mut [Cpx]) {
        let n = self.twiddle.len() + 1;
        assert_eq!(x.len(), n);
        for &(a, b) in &self.swap {
            x.swap(a as usize, b as usize);
        }
        fft_stages(x, &self.twiddle);
    }

    /// Inverse transform, scaled by one over its length.
    pub fn inverse(&self, x: &mut [Cpx]) {
        // Swapping re and im before and after turns forward into inverse.
        x.iter_mut().for_each(|v| *v = Cpx { re: v.im, im: v.re });
        self.forward(x);
        let k = 1.0 / x.len() as f32;
        x.iter_mut().for_each(|v| *v = Cpx { re: v.im * k, im: v.re * k });
    }
}

/// Transform of 3, 4 or 5 times 3 times a power of two points, made from short ones.
pub struct LongFft {
    short: Fft,
    /// Short transforms that make a middle one; three of those make a long one.
    pieces: usize,
    turns: [Vec<Cpx>; 2],
}

impl LongFft {
    pub fn new(short: usize, pieces: usize) -> LongFft {
        let turns = |n: usize, pieces: usize| {
            let turn = |i: usize| -2.0 * std::f64::consts::PI * i as f64 / n as f64;
            let all = (1..pieces).flat_map(|r| (0..n).map(move |k| r * k % n));
            all.map(|i| Cpx { re: turn(i).cos() as f32, im: turn(i).sin() as f32 }).collect()
        };
        let turns = [turns(short * pieces, pieces), turns(3 * short * pieces, 3)];
        LongFft { short: Fft::sized(short), pieces, turns }
    }

    pub fn forward(&self, x: &mut [Cpx], work: &mut Vec<Cpx>) {
        let short = self.short.twiddle.len() + 1;
        let middle = short * self.pieces;
        assert_eq!(x.len(), 3 * middle);
        work.resize(2 * x.len(), Cpx::default());
        let (parts, middles) = work.split_at_mut(x.len());
        for (i, (part, to)) in parts.chunks_exact_mut(middle).zip(middles.chunks_exact_mut(middle)).enumerate() {
            for (j, part) in part.chunks_exact_mut(short).enumerate() {
                let every = x[i + 3 * j..].iter().step_by(3 * self.pieces);
                part.iter_mut().zip(every).for_each(|(p, x)| *p = *x);
                self.short.forward(part);
            }
            fft_join(part, &self.turns[0], to);
        }
        fft_join(middles, &self.turns[1], x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_transform_finds_tones() {
        for (short, pieces) in [(512, 4), (512, 5), (8, 3)] {
            let (fft, n) = (LongFft::new(short, pieces), 3 * short * pieces);
            for tone in [0, 1, 7, n / 2, n - 5] {
                let turn = |i: usize| 2.0 * std::f64::consts::PI * (tone * i % n) as f64 / n as f64;
                let mut z: Vec<Cpx> = (0..n).map(|i| Cpx { re: turn(i).cos() as f32, im: turn(i).sin() as f32 }).collect();
                fft.forward(&mut z, &mut vec![]);
                for (k, z) in z.iter().enumerate() {
                    let want = if k == tone { n as f32 } else { 0.0 };
                    assert!((z.re - want).abs() < 0.05 && z.im.abs() < 0.05, "{n} points, bin {k}: {z:?}");
                }
            }
        }
    }

    #[test]
    fn finds_a_tone_and_round_trips() {
        let fft = Fft::new();
        let x: Vec<Cpx> = (0..N)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * 37.0 * i as f64 / N as f64;
                Cpx { re: a.cos() as f32, im: a.sin() as f32 }
            })
            .collect();
        let mut y = x.clone();
        fft.forward(&mut y);
        for (i, v) in y.iter().enumerate() {
            let want = if i == 37 { N as f32 } else { 0.0 };
            assert!((v.re - want).abs() < 0.01 && v.im.abs() < 0.01, "bin {i}: {v:?}");
        }
        fft.inverse(&mut y);
        assert!(x.iter().zip(&y).all(|(a, b)| (a.re - b.re).abs() < 1e-5 && (a.im - b.im).abs() < 1e-5));
    }
}
