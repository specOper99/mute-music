//! What Windows and macOS need between the sound system and the networks:
//! another sample rate, a clock that may run a little differently, and on
//! Windows sound that was turned down very far.

use super::Spare;
use mute_music::stream::{Frame, RATE};
use std::collections::VecDeque;

/// Positions between two samples for which the filter is known; in between, it
/// is interpolated.
const PHASES: usize = 512;

/// Changes the sample rate, by a windowed sinc filter.
pub struct Resampler {
    /// Input samples per output sample.
    step: f64,
    /// Place of the next output sample in `past`.
    at: f64,
    past: Vec<Frame>,
    half: usize,
    filter: Vec<f32>,
    weights: Vec<f32>,
}

impl Resampler {
    pub fn new(from: f64, to: f64) -> Resampler {
        let narrow = (to / from).min(1.0);
        // The upper edge lies between 20 kHz and half the rate of the networks.
        let edge = narrow * 0.955;
        let half = (64.0 / narrow).ceil() as usize;
        // Zeroth-order Bessel function, for the Kaiser window.
        let bessel = |x: f64| (1..40).fold((1.0, 1.0), |(sum, t), k| {
            let t = t * (x / 2.0 / k as f64).powi(2);
            (sum + t, t)
        }).0;
        let mut filter = Vec::with_capacity((PHASES + 1) * 2 * half);
        for phase in 0..=PHASES {
            let row = filter.len();
            for k in 0..2 * half {
                let x = k as f64 + 1.0 - half as f64 - phase as f64 / PHASES as f64;
                let w = (1.0 - (x / half as f64).powi(2)).max(0.0).sqrt();
                let y = std::f64::consts::PI * edge * x;
                let sinc = if y.abs() < 1e-9 { 1.0 } else { y.sin() / y };
                filter.push((edge * sinc * bessel(9.0 * w) / bessel(9.0)) as f32);
            }
            // Exactly the same loudness at every place.
            let sum: f32 = filter[row..].iter().sum();
            filter[row..].iter_mut().for_each(|v| *v /= sum);
        }
        Resampler { step: from / to, at: half as f64 - 1.0, past: vec![[0.0; 2]; half - 1], half, filter, weights: vec![0.0; 2 * half] }
    }

    /// `faster` uses up the input a little faster than usual, as a share.
    pub fn run(&mut self, input: &[Frame], faster: f64, out: &mut Vec<Frame>) {
        self.past.extend_from_slice(input);
        let (half, taps) = (self.half, 2 * self.half);
        while self.at as usize + half < self.past.len() {
            let i = self.at as usize;
            let place = (self.at - i as f64) * PHASES as f64;
            let (row, part) = (place as usize * taps, place.fract() as f32);
            let (a, b) = self.filter[row..row + 2 * taps].split_at(taps);
            for ((w, a), b) in self.weights.iter_mut().zip(a).zip(b) {
                *w = a + (b - a) * part;
            }
            let near = &self.past[i + 1 - half..i + 1 + half];
            // Eight sums at a time, which processors do at once.
            let mut sums = [[0.0f32; 2]; 8];
            for (x, w) in near.chunks_exact(8).zip(self.weights.chunks_exact(8)) {
                for k in 0..8 {
                    sums[k][0] += x[k][0] * w[k];
                    sums[k][1] += x[k][1] * w[k];
                }
            }
            for k in taps / 8 * 8..taps {
                sums[0][0] += near[k][0] * self.weights[k];
                sums[0][1] += near[k][1] * self.weights[k];
            }
            out.push(sums.iter().fold([0.0; 2], |s, x| [s[0] + x[0], s[1] + x[1]]));
            self.at += self.step * (1.0 + faster);
        }
        let done = (self.at as usize + 1 - half).min(self.past.len());
        self.past.drain(..done);
        self.at -= done as f64;
    }
}

/// Cleaned sound on its way to the speakers, at the rate of the networks.
///
/// If the computer is too busy for a moment, the spare sound is played. If that is not
/// enough, there is a short gap, and from then on the sound is later by as much. So the
/// next such moment passes unheard.
#[derive(Default)]
pub struct Queue {
    frames: VecDeque<Frame>,
    spare: Spare,
    started: bool,
    /// How much longer the sound takes than at the start, in samples, and its
    /// average.
    longer: f64,
    average: f64,
    /// What that average is when the clocks agree, found in the first seconds after
    /// each jump.
    usual: f64,
    /// Samples since the start or the last jump.
    since: usize,
    /// The capture clock when it was last looked at.
    captured: u64,
    dry: bool,
    /// How often there was a gap.
    pub gaps: u32,
}

/// If the sound takes this much longer, the speakers stood still or the computer
/// is too slow, and what is too late is dropped.
const TOO_LATE: f64 = RATE as f64 / 2.0;

impl Queue {
    /// `next` is played if what follows `new` is late.
    pub fn send(&mut self, mut new: Vec<Frame>, next: Vec<Frame>, captured: u64) {
        if !self.started {
            (self.started, self.captured) = (true, captured);
        }
        self.spare.renew(&mut new, next);
        self.frames.extend(new);
    }

    /// The next `n` samples to play, when `captured` samples have been captured in
    /// all. Returns by how much the speakers should be faster than they are.
    fn take(&mut self, n: usize, captured: u64, out: &mut Vec<Frame>) -> f64 {
        if !self.started {
            out.resize(out.len() + n, [0.0; 2]);
            return 0.0;
        }
        self.longer += captured.saturating_sub(self.captured) as f64;
        self.captured = captured.max(self.captured);
        if self.longer > TOO_LATE {
            let drop = (self.longer as usize).min(self.frames.len());
            self.frames.drain(..drop);
            self.longer -= drop as f64;
            self.since = 0;
        }
        let mut have = n.min(self.frames.len());
        out.extend(self.frames.drain(..have));
        let spare = self.spare.take(n - have);
        out.extend_from_slice(spare);
        have += spare.len();
        self.longer -= have as f64;
        if have < n {
            out.resize(out.len() + n - have, [0.0; 2]);
            self.gaps += !self.dry as u32;
            self.since = 0;
        }
        self.dry = have < n;
        // A plain average at first, then one over about five seconds, whatever the
        // size of the pieces.
        let settle = 5 * RATE;
        self.since += n;
        self.average += (self.longer - self.average) * (n as f64 / self.since.min(settle) as f64);
        if self.since < settle {
            self.usual = self.average;
        }
        // Takes back a difference within about twenty seconds; nobody hears that.
        ((self.average - self.usual) / (20.0 * RATE as f64)).clamp(-0.002, 0.002)
    }
}

/// Tells the user, now and then, that the computer was too busy.
pub struct Notes(std::time::Instant);

impl Notes {
    pub fn new() -> Notes {
        Notes(std::time::Instant::now() + std::time::Duration::from_secs(5))
    }

    pub fn look(&mut self, queue: &mut Queue) {
        if queue.gaps > 0 && std::time::Instant::now() > self.0 {
            eprintln!("The computer was too busy {} time(s); try a longer --delay.", queue.gaps);
            queue.gaps = 0;
            self.0 = std::time::Instant::now() + std::time::Duration::from_secs(30);
        }
    }
}

/// Turns the queue into what the speakers want.
pub struct Speaker {
    /// None if the rates are the same and the clocks too.
    rate: Option<Resampler>,
    /// Whether the speakers have another clock than the capture.
    drifts: bool,
    ready: VecDeque<Frame>,
    faster: f64,
    piece: Vec<Frame>,
    made: Vec<Frame>,
}

impl Speaker {
    pub fn new(rate: f64, drifts: bool) -> Speaker {
        let same = rate == RATE as f64 && !drifts;
        let rate = (!same).then(|| Resampler::new(RATE as f64, rate));
        Speaker { rate, drifts, ready: VecDeque::new(), faster: 0.0, piece: vec![], made: vec![] }
    }

    /// Fills `n` samples, given one after the other to `put`.
    pub fn play(&mut self, queue: &mut Queue, captured: u64, n: usize, mut put: impl FnMut(usize, Frame)) {
        while self.ready.len() < n {
            self.piece.clear();
            self.made.clear();
            let want = match &self.rate {
                Some(r) => (((n - self.ready.len()) as f64 * r.step).ceil() as usize).max(8),
                None => n - self.ready.len(),
            };
            let faster = queue.take(want, captured, &mut self.piece);
            if self.drifts {
                self.faster = faster;
            }
            match &mut self.rate {
                Some(r) => r.run(&self.piece, self.faster, &mut self.made),
                None => self.made.append(&mut self.piece),
            }
            self.ready.extend(self.made.drain(..));
        }
        for (i, x) in self.ready.drain(..n).enumerate() {
            put(i, x);
        }
    }
}

/// How far other programs are turned down on Windows: their sound cannot be
/// heard any more, but is all still there.
#[cfg(any(test, windows))]
pub const DOWN: f32 = 1e-5;

/// Brings sound back that was turned down. A program that just appeared may
/// still be at its full volume; a hundred thousand times that would be terrible,
/// so nothing is made louder near such a sound. This needs one piece of patience.
#[cfg(any(test, windows))]
#[derive(Default)]
pub struct Boost {
    before: bool,
    held: Vec<Frame>,
    held_loud: bool,
}

#[cfg(any(test, windows))]
impl Boost {
    pub fn run(&mut self, piece: &[Frame], out: &mut Vec<Frame>) {
        let loud = piece.iter().flatten().any(|v| v.abs() > 8.0 * DOWN);
        let gain = if self.before || self.held_loud || loud { 1.0 } else { 1.0 / DOWN };
        out.extend(self.held.iter().map(|x| x.map(|v| (v * gain).clamp(-1.0, 1.0))));
        self.before = self.held_loud;
        self.held_loud = loud;
        self.held.clear();
        self.held.extend_from_slice(piece);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn tone(hz: f64, rate: f64, n: usize) -> Vec<Frame> {
        (0..n).map(|i| (hz * TAU * i as f64 / rate).sin() as f32 * 0.5).map(|v| [v, -v]).collect()
    }

    /// Everything but the tone, in dB below it.
    fn rest(x: &[Frame], hz: f64, rate: f64, level: f64) -> f64 {
        let e: f64 = x.iter().enumerate().map(|(i, x)| (x[0] as f64 - level * (hz * TAU * i as f64 / rate).sin()).powi(2)).sum();
        10.0 * (e / x.len() as f64 / 0.125).log10()
    }

    #[test]
    fn other_rates_keep_the_sound() {
        for (from, to) in [(48000.0, 44100.0), (44100.0, 48000.0), (96000.0, 44100.0), (44100.0, 192000.0), (16000.0, 44100.0), (44100.0, 44100.0)] {
            for hz in [50.0, 1000.0, 6000.0, 15000.0] {
                if hz * 2.2 > f64::min(from, to) {
                    continue;
                }
                let x = tone(hz, from, from as usize / 2);
                let mut r = Resampler::new(from, to);
                let mut y = vec![];
                // Pieces of any size give the same.
                for (i, _) in x.iter().enumerate().step_by(487) {
                    r.run(&x[i..(i + 487).min(x.len())], 0.0, &mut y);
                }
                let expect = x.len() as f64 * to / from;
                assert!((y.len() as f64 - expect).abs() < 70.0 * f64::max(1.0, to / from) + 70.0, "{from} {to}: {} {expect}", y.len());
                // The start is silence turning into a tone. 50 periods per second
                // divide all tones used here, so the time can be checked too.
                let rest = rest(&y[to as usize / 10..], hz, to, 0.5);
                assert!(rest < -80.0, "{from} {to} {hz}: {rest}");
                assert!(y.iter().all(|v| v[0] == -v[1]));
            }
        }
    }

    #[test]
    fn too_high_tones_do_not_come_back_as_others() {
        let mut y = vec![];
        Resampler::new(48000.0, 44100.0).run(&tone(23500.0, 48000.0, 48000), 0.0, &mut y);
        let loudest = y[2000..].iter().fold(0.0f32, |m, v| m.max(v[0].abs()));
        assert!(loudest < 1e-3, "{loudest}");
    }

    /// Plays for a while with clocks that differ and returns the delay in samples
    /// at the start and the end.
    fn drift(speakers: f64, seconds: usize, pause: impl Fn(usize) -> bool) -> (f64, f64) {
        let (mut q, mut s) = (Queue::default(), Speaker::new(48000.0, true));
        let (mut captured, mut position, mut due, mut heard) = (0u64, 0u64, 0.0, vec![]);
        for turn in 0..seconds * 100 {
            // 10 ms; each sample carries the time it was captured at.
            captured += 441;
            q.send((0..441).map(|i| [(position + i) as f32 / 1e6; 2]).collect(), vec![], captured);
            position += 441;
            due += 480.0 * speakers;
            let n = due as usize;
            due -= n as f64;
            if !pause(turn) {
                s.play(&mut q, captured, n, |_, x| heard.push((captured as f64, x[0] as f64 * 1e6)));
            }
        }
        let late = |(now, x): &(f64, f64)| now - x;
        // Both at the start of a piece.
        (late(&heard[48000]), late(&heard[heard.len() - 480]))
    }

    #[test]
    fn clocks_that_differ_do_not_change_the_delay() {
        let (a, b) = drift(1.0, 30, |_| false);
        assert!((a - b).abs() < 1.0, "{a} {b}");
        for speakers in [1.0, 1.0004, 0.9996] {
            let (a, b) = drift(speakers, 200, |_| false);
            assert!((a - b).abs() < 900.0, "{speakers}: {a} {b}");
        }
        // Speakers that stand still for a while catch up.
        let (a, b) = drift(1.0, 60, |t| (3000..3080).contains(&t));
        assert!((a - b).abs() < 900.0, "{a} {b}");
    }

    /// Plays 10 ms at a time what `bring(turn)` says is captured and cleaned by
    /// then, in turns, after 0.1 s of silence. Returns the numbers of the samples
    /// that were heard, without the silence.
    fn heard(turns: usize, spare: usize, bring: impl Fn(usize) -> usize) -> (Vec<u32>, u32) {
        let (mut q, mut s) = (Queue::default(), Speaker::new(RATE as f64, false));
        q.send(vec![[0.0; 2]; 4410], vec![], 0);
        let (mut sent, mut out) = (0, vec![]);
        for turn in 0..turns {
            let to = bring(turn) * 441;
            let piece = |a: usize, b: usize| (a..b).map(|i| [(i + 1) as f32; 2]).collect();
            if to > sent {
                q.send(piece(sent, to), piece(to, to + spare), to as u64);
            }
            sent = to;
            s.play(&mut q, to as u64, 441, |_, x| out.push(x[0].round() as u32));
        }
        out.retain(|&v| v > 0);
        (out, q.gaps)
    }

    #[test]
    fn a_busy_moment_loses_nothing() {
        let whole = |v: &[u32]| v.windows(2).all(|w| w[1] == w[0] + 1);
        // The capture comes in bursts of 80 ms: not even a gap.
        let (v, gaps) = heard(600, 0, |t| (t + 1) / 8 * 8);
        assert!(whole(&v) && gaps == 0 && v.len() > 580 * 441);
        // Nothing for 0.3 s and then all at once, five times: one gap, nothing lost.
        let (v, gaps) = heard(600, 0, |t| if t % 100 >= 70 { t / 100 * 100 + 70 } else { t + 1 });
        assert!(whole(&v) && gaps == 1 && v.len() > 540 * 441, "{gaps} {}", v.len());
        // The capture is gone for two seconds and goes on where it was.
        let (v, gaps) = heard(900, 0, |t| (t + 1).min(200.max(t.saturating_sub(200))));
        assert!(whole(&v) && gaps <= 2, "{gaps}");
        // Bursts of 160 ms need more than the buffer: with a spare, still no gap.
        let burst = |t: usize| if t < 159 { t + 1 } else { (t + 1) / 16 * 16 };
        assert!(heard(600, 0, burst).1 > 0);
        let (v, gaps) = heard(600, 4000, burst);
        assert!(whole(&v) && gaps == 0 && v.len() > 570 * 441, "{gaps} {}", v.len());
    }

    #[test]
    fn same_rate_and_clock_change_nothing() {
        let (mut q, mut s) = (Queue::default(), Speaker::new(44100.0, false));
        let x = tone(700.0, 44100.0, 3000);
        q.send(x.clone(), vec![], 0);
        let mut y = vec![];
        for turn in 1..=6 {
            s.play(&mut q, turn * 500, 500, |_, v| y.push(v));
        }
        assert_eq!(x, y);
        s.play(&mut q, 3500, 500, |_, v| assert_eq!(v, [0.0; 2]));
    }

    #[test]
    fn loud_programs_are_never_made_louder() {
        let mut b = Boost::default();
        let quiet = vec![[0.5 * DOWN, -0.25 * DOWN]; 441];
        let mut fades_in = vec![[1e-6, 0.0]; 441];
        fades_in[440] = [0.3; 2];
        let mut out = vec![];
        for piece in [&quiet, &quiet, &fades_in, &quiet, &quiet, &quiet, &quiet] {
            b.run(piece, &mut out);
        }
        assert_eq!(out.len(), 6 * 441);
        let at = |i: usize| out[i * 441 + 5][0];
        assert!((at(0) - 0.5).abs() < 1e-5 && (at(4) - 0.5).abs() < 1e-5 && (at(5) - 0.5).abs() < 1e-5);
        assert!(out[441..4 * 441].iter().flatten().all(|v| v.abs() <= 0.3), "the piece before, the loud one and the one after");
    }
}
