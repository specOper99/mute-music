//! Finds singing that the network leaves in, and silences it.
//!
//! The network treats a voice without instruments as speech, even when it
//! sings. The two differ in pitch: singing holds steady notes, speech glides.
//! So the pitch is tracked every 10 ms, and when most of the sound of the last
//! seconds is steady notes, it is singing. Speech at the same time lowers that
//! share, so when both are heard, both are kept rather than losing the speech.

use crate::fft::{Cpx, Fft, N};
use crate::stream::Frame;
use std::collections::VecDeque;

/// Input samples per pitch measurement (10 ms).
const HOP: usize = 440;
/// Pitch is measured at half the sample rate.
const RATE: f32 = 22050.0;
const SPAN: usize = 1024;
/// Shortest and longest pitch period: 900 Hz down to 75 Hz.
const LO: usize = 24;
const HI: usize = 294;
/// Measurements that must agree to count as a steady note (0.3 s).
const NOTE: usize = 30;
/// Measurements a decision is based on (3 s).
const WINDOW: usize = 300;
/// Measurements of silence (2 s) after which singing is considered over.
const FORGET: usize = 200;
/// Measurements of sound needed before calling it singing.
const EVIDENCE: usize = 180;
/// Only sound that the network left mostly as it was can be singing. What it
/// turned down by more than this (dB) is a remainder of music: that holds
/// steady notes too, but silencing it would take speech that follows along.
const KEPT: f32 = 8.0;
const TAPS: usize = 23;

#[derive(Clone, Copy, Default)]
struct Point {
    /// Semitones on an arbitrary scale.
    pitch: f32,
    voiced: bool,
    /// Left in by the network.
    kept: bool,
    /// Loud enough to matter, voiced or not.
    heard: bool,
    steady: bool,
}

pub struct Gate {
    fft: Fft,
    fir: [f32; TAPS],
    recent: [Frame; TAPS],
    odd: bool,
    /// The network's output, and its input, at half the rate.
    low: Vec<f32>,
    low_in: Vec<f32>,
    z: Vec<Cpx>,
    peak: f32,
    points: VecDeque<Point>,
    count: usize,
    idle: usize,
    singing: bool,
    /// Audio waiting for the decision about it.
    wait: VecDeque<Frame>,
    gain: f32,
    floor: f32,
}

impl Gate {
    /// Looks `ahead` samples into the future, which delays the audio as much.
    /// `floor` is the volume singing is turned down to.
    pub fn new(ahead: usize, floor: f32) -> Gate {
        let mut fir = std::array::from_fn(|i| {
            let x = i as f32 - (TAPS / 2) as f32;
            let sinc = if x == 0.0 { 1.0 } else { (std::f32::consts::FRAC_PI_2 * 0.8 * x).sin() / (std::f32::consts::FRAC_PI_2 * 0.8 * x) };
            sinc * (0.54 + 0.46 * (std::f32::consts::PI * x / (TAPS / 2) as f32).cos())
        });
        let sum: f32 = fir.iter().sum();
        fir.iter_mut().for_each(|v| *v /= sum);
        Gate {
            fft: Fft::new(),
            fir,
            recent: [[0.0; 2]; TAPS],
            odd: false,
            low: vec![],
            low_in: vec![],
            z: vec![Cpx::default(); N],
            peak: -99.0,
            points: VecDeque::from(vec![Point::default(); WINDOW]),
            count: 0,
            idle: 0,
            singing: false,
            wait: VecDeque::from(vec![[0.0; 2]; ahead]),
            gain: 1.0,
            floor,
        }
    }

    /// Processes the network's output `x`; `before` is the same sound as it was
    /// before the network.
    pub fn process(&mut self, x: &mut [Frame], before: &[Frame]) {
        for (s, b) in x.iter_mut().zip(before) {
            self.recent.copy_within(1.., 0);
            self.recent[TAPS - 1] = [0.5 * (s[0] + s[1]), 0.5 * (b[0] + b[1])];
            self.odd = !self.odd;
            if self.odd {
                let half = |c: usize| self.recent.iter().zip(&self.fir).map(|(a, b)| a[c] * b).sum();
                let (after, before) = (half(0), half(1));
                self.low.push(after);
                self.low_in.push(before);
                if self.low.len() == SPAN + HI {
                    self.measure();
                    self.low.drain(..HOP / 2);
                    self.low_in.drain(..HOP / 2);
                }
            }
            self.wait.push_back(*s);
            let v = self.wait.pop_front().unwrap();
            // Fade over 80 ms, so nothing clicks.
            let (to, by) = (if self.singing { self.floor } else { 1.0 }, 1.0 / 3528.0);
            self.gain += (to - self.gain).clamp(-by, by);
            *s = v.map(|v| v * self.gain);
        }
    }

    fn measure(&mut self) {
        let (period, clarity, level) = self.pitch();
        self.peak = level.max(self.peak - 0.02);
        let voiced = clarity > 0.8 && level > self.peak - 35.0 && level > -60.0;
        let before: f64 = self.low_in[..SPAN].iter().map(|v| (*v as f64).powi(2)).sum();
        let kept = level > 10.0 * (before / SPAN as f64 + 1e-12).log10() as f32 - KEPT;
        self.points.pop_front();
        let heard = voiced || (level > self.peak - 20.0 && level > -60.0);
        self.points.push_back(Point { pitch: 12.0 * (RATE / period).log2(), voiced, kept, heard, steady: false });
        self.mark_note();
        self.count += 1;
        if self.count.is_multiple_of(5) {
            self.decide();
        }
    }

    /// Period in samples, how periodic the sound is (0 to 1), and level in dB.
    fn pitch(&mut self) -> (f32, f32, f32) {
        // The short piece goes in the real part, the longer one in the
        // imaginary part; one transform each way correlates them.
        for (i, z) in self.z.iter_mut().enumerate() {
            let b = self.low.get(i).copied().unwrap_or(0.0);
            *z = Cpx { re: if i < SPAN { b } else { 0.0 }, im: b };
        }
        self.fft.forward(&mut self.z);
        let half = |a: Cpx, b: Cpx| {
            let x = Cpx { re: 0.5 * (a.re + b.re), im: 0.5 * (a.im - b.im) };
            let y = Cpx { re: 0.5 * (a.im + b.im), im: 0.5 * (b.re - a.re) };
            Cpx { re: x.re, im: -x.im }.mul(y)
        };
        for k in 0..=N / 2 {
            let (a, b) = (self.z[k], self.z[(N - k) % N]);
            (self.z[k], self.z[(N - k) % N]) = (half(a, b), half(b, a));
        }
        self.fft.inverse(&mut self.z);
        let square = |i: usize| (self.low[i] as f64).powi(2);
        let first: f64 = (0..SPAN).map(square).sum();
        let mut energy = first;
        let mut fit = [0f32; HI];
        for (t, f) in fit.iter_mut().enumerate() {
            *f = (self.z[t].re as f64 / (first * energy.max(0.0) + 1e-6).sqrt()) as f32;
            energy += square(t + SPAN) - square(t);
        }
        let best = fit[LO..HI - 1].iter().cloned().fold(0.0, f32::max);
        // The first strong peak, not the highest: later ones are octaves below.
        let peak = (LO + 1..HI - 2).find(|&t| fit[t] > fit[t - 1] && fit[t] >= fit[t + 1] && fit[t] > 0.9 * best);
        let level = 10.0 * (first / SPAN as f64 + 1e-12).log10() as f32;
        let Some(t) = peak else { return (HI as f32, 0.0, level) };
        let (a, b, c) = (fit[t - 1], fit[t], fit[t + 1]);
        let shift = (a - c) / (2.0 * (a - 2.0 * b + c) - 1e-12);
        (t as f32 + shift.clamp(-0.5, 0.5), b, level)
    }

    /// Marks the last 0.3 s as a note if the pitch stayed in place. Vibrato
    /// is allowed, a slide is not.
    fn mark_note(&mut self) {
        let from = WINDOW - NOTE;
        let last: [Point; NOTE] = std::array::from_fn(|i| self.points[from + i]);
        if last.iter().filter(|p| p.voiced).count() * 10 <= NOTE * 9 {
            return;
        }
        let mut sorted = last.map(|p| p.pitch);
        sorted.sort_by(f32::total_cmp);
        let middle = 0.5 * (sorted[NOTE / 2 - 1] + sorted[NOTE / 2]);
        // Distance from the middle, ignoring octave mistakes.
        let mut off = last.map(|p| (p.pitch - middle + 6.0).rem_euclid(12.0) - 6.0);
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let slide = (mean(&off[..NOTE / 2]) - mean(&off[NOTE / 2..])).abs();
        off.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        if slide < 0.48 && off[NOTE * 85 / 100].abs() < 0.8 {
            self.points.range_mut(from..).for_each(|p| p.steady = p.voiced && p.kept);
        }
    }

    fn decide(&mut self) {
        let heard = self.points.iter().filter(|p| p.heard).count();
        let steady = self.points.iter().filter(|p| p.steady).count();
        if heard < 40 {
            self.idle += 5;
            self.singing &= self.idle < FORGET;
            return;
        }
        self.idle = 0;
        let share = steady as f32 / heard as f32;
        if self.singing {
            self.singing = share > 0.45;
        } else if heard >= EVIDENCE && share > 0.55 {
            // One unchanging tone is a machine or a beep, not a tune.
            let mut tones = [0usize; 24];
            for p in self.points.iter().filter(|p| p.steady) {
                tones[(p.pitch.rem_euclid(12.0) * 2.0) as usize % 24] += 1;
            }
            let most = (0..24).map(|i| (0..4).map(|j| tones[(i + j) % 24]).sum::<usize>()).max().unwrap();
            self.singing = (most as f32) < 0.92 * steady as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buzzing voice whose pitch in Hz at each second is given by `f`.
    fn voice(seconds: f32, f: impl Fn(f32) -> f32) -> Vec<Frame> {
        let mut phase = 0.0f32;
        (0..(seconds * 44100.0) as usize)
            .map(|i| {
                phase = (phase + f(i as f32 / 44100.0) / 44100.0).fract();
                let v = (1..8).map(|h| (phase * h as f32 * std::f32::consts::TAU).sin() / h as f32).sum::<f32>();
                [v * 0.1; 2]
            })
            .collect()
    }

    /// Loudness of the end of the result compared with the input.
    fn left(x: Vec<Frame>, ahead: usize) -> f32 {
        left_of(x.clone(), x, ahead)
    }

    /// The same when the network was given `before` and returned `x`.
    fn left_of(mut x: Vec<Frame>, before: Vec<Frame>, ahead: usize) -> f32 {
        let input = before;
        let n = 44100;
        let energy = |x: &[Frame]| x.iter().map(|s| s[0] * s[0]).sum::<f32>();
        let before = energy(&x[x.len() - n..]);
        let mut g = Gate::new(ahead, 0.0);
        x.chunks_mut(7001).zip(input.chunks(7001)).for_each(|(c, b)| g.process(c, b));
        energy(&x[x.len() - n..]) / before
    }

    #[test]
    fn silences_a_tune_even_with_vibrato() {
        let notes = [220.0, 247.0, 277.0, 220.0, 330.0, 294.0];
        let tune = |t: f32| notes[(t * 2.0) as usize % 6];
        assert!(left(voice(8.0, tune), 0) < 0.01);
        assert!(left(voice(8.0, |t| tune(t) * (1.0 + 0.02 * (t * 35.0).sin())), 80_000) < 0.01);
    }

    #[test]
    fn remainders_of_music_are_not_singing() {
        let notes = [220.0, 247.0, 277.0, 220.0, 330.0, 294.0];
        let music = voice(8.0, |t| notes[(t * 2.0) as usize % 6]);
        let remainder = music.iter().map(|s| s.map(|v| v * 0.2)).collect();
        assert!(left_of(remainder, music, 0) > 0.9);
    }

    #[test]
    fn keeps_gliding_speech_and_plain_tones() {
        let speech = |t: f32| 130.0 * (1.0 + 0.35 * (t * 7.0).sin() + 0.1 * (t * 2.3).sin());
        assert!(left(voice(8.0, speech), 0) > 0.9);
        assert!(left(voice(8.0, |_| 440.0), 0) > 0.9);
    }

    #[test]
    fn delays_by_exactly_what_it_looks_ahead() {
        let mut x: Vec<Frame> = (0..5000).map(|i| [i as f32 * 1e-6; 2]).collect();
        let before = x.clone();
        Gate::new(1000, 0.0).process(&mut x, &before);
        assert!(x[..1000].iter().all(|s| s[0] == 0.0));
        assert_eq!(x[1000..], before[..4000]);
    }
}
