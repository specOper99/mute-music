//! 2048-point complex FFT, enough to transform a stereo frame in one go.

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
        // Twiddles of all stages back to back: 1, 2, 4, ... N/2 entries.
        let mut twiddle = Vec::with_capacity(N);
        let mut half = 1;
        while half < N {
            for i in 0..half {
                let a = -PI as f64 * i as f64 / half as f64;
                twiddle.push(Cpx { re: a.cos() as f32, im: a.sin() as f32 });
            }
            half *= 2;
        }
        let bits = N.trailing_zeros();
        let swap = (0..N as u16)
            .map(|i| (i, i.reverse_bits() >> (16 - bits)))
            .filter(|(a, b)| a < b)
            .collect();
        Fft { twiddle, swap }
    }

    pub fn forward(&self, x: &mut [Cpx]) {
        assert_eq!(x.len(), N);
        for &(a, b) in &self.swap {
            x.swap(a as usize, b as usize);
        }
        let mut half = 1;
        while half < N {
            let tw = &self.twiddle[half - 1..2 * half - 1];
            for block in x.chunks_exact_mut(2 * half) {
                let (a, b) = block.split_at_mut(half);
                for ((a, b), w) in a.iter_mut().zip(b).zip(tw) {
                    let t = b.mul(*w);
                    *b = Cpx { re: a.re - t.re, im: a.im - t.im };
                    *a = Cpx { re: a.re + t.re, im: a.im + t.im };
                }
            }
            half *= 2;
        }
    }

    /// Inverse transform, scaled by 1/N.
    pub fn inverse(&self, x: &mut [Cpx]) {
        // Swapping re and im before and after turns forward into inverse.
        x.iter_mut().for_each(|v| *v = Cpx { re: v.im, im: v.re });
        self.forward(x);
        let k = 1.0 / N as f32;
        x.iter_mut().for_each(|v| *v = Cpx { re: v.im * k, im: v.re * k });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
