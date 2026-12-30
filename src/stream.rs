//! Turns the windowed network into a continuous stereo stream.
//!
//! The network sees the most recent [`Config::window`] of audio. Each step
//! takes the new samples, cleans the window, and hands out the part that is
//! old enough to have a little future context (`lookahead`). Neighbouring
//! steps are crossfaded so no seams are heard.

use crate::fft::{Cpx, Fft, N};
use crate::net::{Net, Work, BINS, PASSES};
use crate::pool::{Pool, Shards};
use crate::singing::Gate;
use crate::strong::{self, Strong};
use crate::voice::{self, Size, Voice, EVEN};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const RATE: usize = 44100;
const HOP: usize = 512;
/// Quieter than this (about -80 dBFS) counts as silence and is passed through.
const SILENCE: f32 = 1e-4;
/// What the voice network should hear before the sound it is asked about, at
/// least (0.3 s), and twice as much where that costs little: with less, 1 to 2 dB
/// more music was left. This is for the first step; later ones remember more.
const BEFORE: usize = 12 * voice::HOP;
/// How far the last check may turn a sound down: by 4 dB. More was measured to
/// silence other sounds for little gain.
const CHECK: f32 = 0.63;
/// The same with [`Size::Middle`] and right after a rest, where one network alone looks
/// for the voices and takes more music for one.
const STRICT: f32 = 0.15;

/// Sound that kept less than this share of its level is turned down further, in
/// proportion. On held-out mixes this left about 2 dB less music and took 0.3 dB
/// or less from everything else. Higher values cost more than they give.
const SURE: f32 = 0.7;

/// An earlier answer about the last 0.2 s it heard is not worth using.
const UNSURE: usize = 16 * HOP;

/// Useful amounts of future for the voice networks: each leaves up to a decibel
/// less music than the next.
pub const AHEAD: [usize; 5] = [155 * HOP, 86 * HOP, 43 * HOP, 36 * HOP, SOME];

/// Enough of the future (0.14 s) for short steps to be better than long ones were.
pub const SOME: usize = 12 * HOP;

/// The least future (0.05 s) with which the voice networks still work well once they
/// have heard a few seconds. Before that, about 1 dB more music is left. With none at
/// all, that much is left all the time.
pub const NEAR: usize = 4 * HOP;

/// Where the network for all sounds removes or leaves less than these shares of the
/// power, there is probably no music, or nothing else. The other networks would only
/// add mistakes of their own then, so they may rest.
const NO_MUSIC: f32 = 0.001;
const ONLY_MUSIC: f32 = 0.001;
/// They rest only if that network's answer was right the last time all were asked:
/// the joint one differed by less than this share of the power. It can take a
/// sound for music, or miss quiet music, and be sure of it.
const SAME: f32 = 0.001;
/// So long that answer counts (4 s); then all are asked again.
const REST: usize = 4 * RATE;

/// Seconds to wait for the graphics chip when nobody is listening.
const PATIENT: f32 = 20.0;

fn size(v: Cpx) -> f32 {
    v.re * v.re + v.im * v.im
}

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
    /// Which network finds the voices. With `Full`, the small one is asked too,
    /// and only what both of them hear counts. `Small` asks only one network, once,
    /// if all sounds are kept.
    pub size: Size,
    /// Keep nothing but voices: no footsteps, doors or applause.
    pub voices_only: bool,
    /// With `voices_only`: let the strong model find the voices, on the graphics
    /// chip. If it fails, the networks of `size` take over.
    pub strong: bool,
    /// Seconds to wait for the strong model. If it takes longer, the networks of
    /// `size` do the step.
    pub patience: f32,
    /// Take the music out with the older network, which finds the music instead
    /// of the sounds. It loses fewer deep or quiet sounds, but lets more music
    /// through and needs more work. Without this, `Small` is one network that
    /// does everything.
    pub more_sounds: bool,
    /// Treat singing as music. Otherwise every voice is kept.
    pub remove_singing: bool,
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
        Config { window: 344 * HOP, lookahead: NEAR, fade: 2 * HOP, passes: PASSES, music: 0.0, size: Size::Full, voices_only: false, strong: false, patience: PATIENT, more_sounds: false, remove_singing: false, ahead: 0 }
    }

    /// The same with a quarter less work, for slower computers.
    pub const fn live_light() -> Config {
        Config { window: 256 * HOP, ..Config::live() }
    }

    /// For files, where delay does not matter: more context from the future.
    pub const fn files() -> Config {
        Config { lookahead: 43 * HOP, ahead: 190 * 440, ..Config::live() }
    }

    /// For when delay does not matter at all. The voice networks gain from hearing
    /// far ahead, up to 1.8 s; for the one that finds music, 0.5 s is enough.
    pub fn patient(self) -> Config {
        let lookahead = if self.finds_music() {
            Self::files().lookahead
        } else if self.strong {
            AHEAD[1]
        } else {
            AHEAD[0]
        };
        Config { lookahead, ..self }
    }

    /// Most new samples one step can take; 0 if the window is too short.
    pub fn max_step(&self) -> usize {
        if self.finds_music() {
            return self.window.saturating_sub(self.lookahead + self.fade + N);
        }
        let hears = if self.strong {
            // Always the same length.
            strong::WINDOW.min(self.window)
        } else {
            ((self.window / voice::HOP + 1) / voice::GRAIN * voice::GRAIN).saturating_sub(1) * voice::HOP
        };
        let most = hears.saturating_sub(BEFORE + self.delay());
        if most < EVEN { most } else { most / EVEN * EVEN }
    }

    /// Whether the network that finds music is used; only that one needs the whole
    /// window.
    pub fn finds_music(&self) -> bool {
        self.remove_singing || self.more_sounds && !self.voices_only
    }

    fn finds_singing(&self) -> bool {
        self.remove_singing && self.music < 1.0
    }

    /// Steps worth taking live, from short to long: the networks only remember what
    /// they found out if a step is a multiple of [`EVEN`]. Empty if the network that
    /// finds music is used: for that one, any step will do.
    pub fn good_steps(&self) -> Vec<usize> {
        if self.finds_music() {
            return vec![];
        }
        (1..=self.max_step() / EVEN).map(|n| n * EVEN).collect()
    }

    /// How much of `waiting` samples to take next, if normally it is `step`. More
    /// than that waits only after a delay; longer steps then help to catch up.
    pub fn next_step(&self, waiting: usize, step: usize) -> usize {
        let long = waiting.min(self.max_step());
        let even = if self.finds_music() { long } else { long / EVEN * EVEN };
        even.max(step.min(long))
    }

    /// Samples by which the output of a step trails its input.
    pub fn delay(&self) -> usize {
        self.lookahead + self.fade + if self.finds_singing() { self.ahead } else { 0 }
    }
}

/// The networks, shared by everything that removes music and loaded when first
/// needed.
#[derive(Default)]
pub struct Nets {
    music: OnceLock<Net>,
    small: OnceLock<Voice>,
    full: OnceLock<Voice>,
    sounds: OnceLock<Voice>,
    strong: OnceLock<Mutex<Strong>>,
}

impl Nets {
    fn voice(&self, size: Size) -> &Voice {
        match size {
            Size::Small | Size::Middle => &self.small,
            Size::Full => &self.full,
        }
        .get_or_init(|| Voice::new(size))
    }

    /// Makes the strong model available, for [`Config::strong`].
    pub fn set_strong(&self, model: Strong) {
        let _ = self.strong.set(Mutex::new(model));
    }
}

pub struct Remover {
    nets: Arc<Nets>,
    pool: Arc<Pool>,
    pub cfg: Config,
    fft: Fft,
    hann: Vec<f32>,
    work: Work,
    voice_work: voice::Work,
    /// What the networks know from the step before: the full voice network, the
    /// small one, and the one for sounds without the voices and with them.
    known: [voice::Memory; 4],
    /// Samples since each of them last worked, not counting silence; more than any
    /// window at first.
    later: [usize; 4],
    /// Samples for which the other networks may still rest.
    rest_left: usize,
    /// Ask all networks at every step, to find out how long that takes.
    pub never_rest: bool,
    /// Steps in which only one network was asked, and all steps.
    pub rested: [usize; 2],
    voices_new: Vec<Frame>,
    voices_two: Vec<Frame>,
    /// What the network for all sounds makes of everything.
    sounds: Vec<Frame>,
    /// The voices in the window; silent where they are not known.
    voices: Vec<Frame>,
    rest: Vec<Frame>,
    /// Last `window` input samples.
    hist: Vec<Frame>,
    /// What the previous step made of the sound from the next `start` on.
    earlier: Vec<Frame>,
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
    pub fn new(nets: Arc<Nets>, pool: Arc<Pool>, cfg: Config) -> Remover {
        assert!(cfg.window.is_multiple_of(HOP) && cfg.window > cfg.lookahead + cfg.fade + N);
        let hann = (0..N)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos()) as f32)
            .collect();
        Remover {
            nets,
            pool,
            cfg,
            fft: Fft::new(),
            hann,
            work: Work::default(),
            voice_work: voice::Work::default(),
            known: Default::default(),
            later: [usize::MAX / 2; 4],
            rest_left: 0,
            never_rest: false,
            rested: [0; 2],
            voices_new: vec![],
            voices_two: vec![],
            sounds: vec![],
            voices: vec![[0.0; 2]; cfg.window],
            rest: vec![],
            hist: vec![[0.0; 2]; cfg.window],
            earlier: vec![],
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
        self.voices.copy_within(n.., 0);
        self.voices[w - n..].fill([0.0; 2]);
        // Broken input must not poison the stream.
        for (h, x) in self.hist[w - n..].iter_mut().zip(input) {
            *h = x.map(|v| if v.is_finite() { v.clamp(-8.0, 8.0) } else { 0.0 });
        }
        self.later = self.later.map(|l| (l + n).min(usize::MAX / 2));
        let end = w - self.cfg.lookahead;
        let start = end - self.cfg.fade - n;
        let quiet = self.hist.iter().all(|f| f[0].abs() < SILENCE && f[1].abs() < SILENCE);
        if quiet || self.cfg.music >= 1.0 {
            if quiet && self.cfg.music < 1.0 {
                // The networks listen to silence once. All silence is the same, so
                // they still know it when the sound comes back, however late, and
                // that step does not take longer than others.
                if self.later.iter().any(|l| *l > n) {
                    self.clean(start, end);
                }
                self.later = [0; 4];
            }
            self.buf.clear();
            self.buf.extend_from_slice(&self.hist[start..end]);
            self.earlier.clear();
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
            g.process(&mut out[from..], &self.hist[start..start + n]);
        }
        self.tail.copy_from_slice(&self.buf[n..]);
    }

    /// What to play next if the next step is late: what the last one made of the sound
    /// that it was only given for context. Goes on seamlessly where that one ended.
    pub fn spare(&self) -> Vec<Frame> {
        let (left, fade) = (self.cfg.music, self.cfg.fade);
        let x = &self.hist[self.cfg.window - self.cfg.lookahead - fade..];
        let mut y: Vec<Frame> = self.earlier.iter().zip(x).map(|(s, x)| std::array::from_fn(|c| s[c] + left * (x[c] - s[c]))).collect();
        for (i, (y, t)) in y.iter_mut().zip(&self.tail).enumerate() {
            let g = (i as f32 + 0.5) / fade as f32;
            *y = std::array::from_fn(|c| y[c] * g + t[c] * (1.0 - g));
        }
        y
    }

    /// Cleans `start..end` of the window and leaves the result in `buf`. The
    /// voices are taken out first; the next network then only has to tell music
    /// from the other sounds, so whatever it gets wrong cannot harm a voice.
    fn clean(&mut self, start: usize, end: usize) {
        // The small network that keeps all sounds needs no help with the voices.
        let alone = !self.cfg.finds_music() && !self.cfg.voices_only && self.cfg.size == Size::Small;
        let check = !alone && !self.cfg.voices_only && !self.cfg.finds_music();
        self.rested[1] += 1;
        let mut look = false;
        if check {
            // Asked about everything at once, this network makes other mistakes than
            // about the rest without the voices, so it also catches music that passed
            // as a voice.
            let from = self.context(start);
            let (x, first) = (&self.hist[from..], (start - from).saturating_sub(N / 2));
            let sounds = self.nets.sounds.get_or_init(Voice::sounds);
            let (n, was_asked) = (end - self.cfg.fade - start, self.later[3] < self.cfg.window);
            sounds.extract(&self.pool, &mut self.voice_work, Some((&mut self.known[3], self.later[3])), x, first, &mut self.sounds);
            self.later[3] = 0;
            let mut power = [0.0f32; 3];
            for (x, s) in x[start - from..].iter().zip(&self.sounds[start - from..]) {
                for c in 0..2 {
                    let all = [x[c], x[c] - s[c], s[c]];
                    power = std::array::from_fn(|i| power[i] + all[i] * all[i]);
                }
            }
            let [all, music, rest] = power;
            let calm = all > 0.0 && (music < NO_MUSIC * all || rest < ONLY_MUSIC * all);
            if calm && self.rest_left > 0 && !self.never_rest {
                self.rest_left = self.rest_left.saturating_sub(n);
                self.rested[0] += 1;
                std::mem::swap(&mut self.voices_new, &mut self.sounds);
                self.voices[start..].copy_from_slice(&self.voices_new[start - from..]);
                self.doubt(start - from, from);
                self.finish(start, end, start - from);
                return;
            }
            // After a rest the networks have more to work out. If nothing seems to have
            // changed, the largest one is not needed to find out whether that is so.
            look = calm && was_asked && self.later[1] > n && !self.cfg.strong;
        }
        if !self.cfg.remove_singing && !alone {
            self.find_voices(start, look);
        }
        if self.cfg.voices_only {
            self.voices_new.clear();
            self.voices_new.extend_from_slice(&self.voices[start..]);
            self.doubt(0, start);
            self.finish(start, end, 0);
            return;
        }
        if self.cfg.finds_music() {
            self.remove_music(start, end);
            for (b, v) in self.buf.iter_mut().zip(&self.voices[start..end]) {
                *b = [b[0] + v[0], b[1] + v[1]];
            }
            return;
        }
        let from = self.context(start);
        let (x, voices) = (&self.hist[from..], &self.voices[from..]);
        self.rest.clear();
        self.rest.extend(x.iter().zip(voices).map(|(x, v)| [x[0] - v[0], x[1] - v[1]]));
        let sounds = self.nets.sounds.get_or_init(Voice::sounds);
        let first = (start - from).saturating_sub(N / 2);
        sounds.extract(&self.pool, &mut self.voice_work, Some((&mut self.known[2], self.later[2])), &self.rest, first, &mut self.voices_new);
        self.later[2] = 0;
        for (s, v) in self.voices_new.iter_mut().zip(voices) {
            *s = [s[0] + v[0], s[1] + v[1]];
        }
        if check {
            // It may take a voice or another sound for music too, hence the limit.
            std::mem::swap(&mut self.voices_two, &mut self.sounds);
            self.agree(start - from, if self.cfg.size == Size::Middle { STRICT } else { CHECK });
            let mut power = [0.0f32; 2];
            for ((x, a), b) in self.hist[start..].iter().zip(&self.voices_new[start - from..]).zip(&self.voices_two[start - from..]) {
                for c in 0..2 {
                    power = [power[0] + x[c] * x[c], power[1] + (a[c] - b[c]).powi(2)];
                }
            }
            self.rest_left = if power[1] < SAME * power[0] && !self.cfg.strong { REST } else { 0 };
            if look && self.cfg.size == Size::Full {
                // Only now, as the strict limit would hide that the answers differ.
                self.agree(start - from, STRICT / CHECK);
            }
        }
        self.doubt(start - from, from);
        self.finish(start, end, start - from);
    }

    /// Fills `buf` with the answer, which is in `voices_new` from sample `at` on.
    /// With a long `lookahead` the previous step has already given one for the
    /// same sound. It heard less of the future, but makes other mistakes, so the
    /// average of both is better.
    fn finish(&mut self, start: usize, end: usize, at: usize) {
        let new = &self.voices_new[at..];
        let sure = self.earlier.len().saturating_sub(UNSURE);
        let left = self.cfg.music;
        self.buf.clear();
        self.buf.extend(self.hist[start..end].iter().zip(new).enumerate().map(|(i, (x, s))| {
            let g = 0.5 * (sure.saturating_sub(i) as f32 / N as f32).min(1.0);
            let s = if g > 0.0 { std::array::from_fn(|c| s[c] + g * (self.earlier[i][c] - s[c])) } else { *s };
            std::array::from_fn(|c| s[c] + left * (x[c] - s[c]))
        }));
        self.earlier.clear();
        self.earlier.extend_from_slice(&new[end - self.cfg.fade - start..]);
    }

    /// Where a network should start listening to be asked about `start`. These
    /// networks need less of the past than the window holds.
    fn context(&self, start: usize) -> usize {
        let w = self.cfg.window;
        let want = (w - start + 2 * BEFORE).div_ceil(voice::HOP) + 1;
        let most = (w / voice::HOP + 1) / voice::GRAIN * voice::GRAIN;
        w - (want.next_multiple_of(voice::GRAIN).min(most) - 1) * voice::HOP
    }

    /// Updates `voices` from `start` on. This network needs less of the past
    /// than the other one, so it gets a shorter window.
    /// Leaves the largest network out if this is only a `look`.
    fn find_voices(&mut self, start: usize, look: bool) {
        let w = self.cfg.window;
        if self.cfg.strong {
            let from = w - strong::WINDOW;
            let found = match self.nets.strong.get() {
                Some(s) => {
                    let end = Instant::now() + Duration::from_secs_f32(self.cfg.patience);
                    // Someone else may be using it.
                    let mut model = s.try_lock();
                    while model.is_err() && Instant::now() < end {
                        std::thread::sleep(Duration::from_millis(1));
                        model = s.try_lock();
                    }
                    model.map_or(Ok(false), |mut m| m.extract(&self.pool, &self.hist[from..], end, &mut self.voices_new))
                }
                None => Err("the strong model is not loaded".into()),
            };
            match found {
                Ok(true) => {
                    self.voices[start..].copy_from_slice(&self.voices_new[start - from..]);
                    return;
                }
                Ok(false) if self.cfg.patience < PATIENT => {}
                Ok(false) => self.lose_strong("the graphics chip does not answer"),
                Err(e) => self.lose_strong(&e),
            }
        }
        let from = self.context(start);
        let x = &self.hist[from..];
        let from = start.max(from) - from;
        let first = from.saturating_sub(N / 2);
        let ([full, small, ..], [full_later, small_later, ..]) = (&mut self.known, &mut self.later);
        if self.cfg.size != Size::Full || look {
            self.nets.voice(Size::Small).extract(&self.pool, &mut self.voice_work, Some((small, *small_later)), x, first, &mut self.voices_new);
        } else {
            self.nets.voice(Size::Full).extract(&self.pool, &mut self.voice_work, Some((full, *full_later)), x, first, &mut self.voices_new);
            self.nets.voice(Size::Small).extract(&self.pool, &mut self.voice_work, Some((small, *small_later)), x, first, &mut self.voices_two);
            *full_later = 0;
            self.agree(from, 0.0);
        }
        self.later[1] = 0;
        let new = &self.voices_new[from..];
        self.voices[w - new.len()..].copy_from_slice(new);
    }

    fn lose_strong(&mut self, why: &str) {
        eprintln!("Continuing without the strong model: {why}.");
        self.cfg.strong = false;
    }

    /// Keeps the quieter of `voices_new` and `voices_two` at every moment and
    /// frequency, from sample `from` on. Two networks make different mistakes, so
    /// music that one of them lets through is mostly caught by the other. Nothing
    /// in `voices_new` gets quieter than `least` times what it was.
    fn agree(&mut self, from: usize, least: f32) {
        self.join(from, |x, y| {
            let (p, q) = (size(x), size(y));
            if p < q {
                x
            } else if q >= least * least * p {
                y
            } else {
                Cpx { re: x.re * least, im: x.im * least }
            }
        });
    }

    /// Where little of the sound at `at..` of the window is left in `voices_new`,
    /// that little is mostly music the network was not sure about: turns it down
    /// further. What kept at least `SURE` of its level stays as it is.
    fn doubt(&mut self, from: usize, at: usize) {
        self.voices_two.clear();
        self.voices_two.extend_from_slice(&self.hist[at..]);
        self.join(from, |x, all| {
            let g = (size(x) / (size(all) * SURE * SURE).max(1e-20)).sqrt().min(1.0);
            Cpx { re: x.re * g, im: x.im * g }
        });
    }

    /// Joins `voices_new` and `voices_two` into `voices_new` with `pick`, at every
    /// moment and frequency, from sample `from` on.
    fn join(&mut self, from: usize, pick: impl Fn(Cpx, Cpx) -> Cpx + Sync) {
        let (a, b) = (&self.voices_new, &self.voices_two);
        let (len, first) = (a.len(), from / HOP);
        let frames = len / HOP + 1 - first;
        let mut waves = vec![[Cpx::default(); N]; frames];
        let to = Shards::new(&mut waves);
        self.pool.run(frames, &|f| {
            let at = ((first + f) * HOP) as isize - (N / 2) as isize;
            let place = |i: usize| {
                let p = (at + i as isize).unsigned_abs();
                if p < len { p } else { 2 * (len - 1) - p }
            };
            // SAFETY: every task has its own frame.
            let za = &mut unsafe { to.piece(f, 1) }[0];
            let mut zb = [Cpx::default(); N];
            for i in 0..N {
                let (p, h) = (place(i), self.hann[i]);
                za[i] = Cpx { re: a[p][0] * h, im: a[p][1] * h };
                zb[i] = Cpx { re: b[p][0] * h, im: b[p][1] * h };
            }
            self.fft.forward(za);
            self.fft.forward(&mut zb);
            for k in 0..=N / 2 {
                let j = (N - k) % N;
                let (x, y) = (split([za[k], za[j]]), split([zb[k], zb[j]]));
                [za[k], za[j]] = join(std::array::from_fn(|c| pick(x[c], y[c])));
            }
            self.fft.inverse(za);
        });
        let (waves, a) = (&waves, &mut self.voices_new[from..]);
        let to = Shards::new(a);
        self.pool.run((len - from).div_ceil(HOP), &|hop| {
            // SAFETY: every task writes its own samples.
            let a = unsafe { to.piece(hop * HOP, HOP.min(len - from - hop * HOP)) };
            for (i, a) in a.iter_mut().enumerate() {
                let p = from + hop * HOP + i + N / 2 - first * HOP;
                let mut s = [0.0; 3];
                // The frames that reach this sample.
                for f in (p + 1).saturating_sub(N).div_ceil(HOP)..=(p / HOP).min(frames - 1) {
                    let (z, h) = (waves[f][p - f * HOP], self.hann[p - f * HOP]);
                    s = [s[0] + z.re * h, s[1] + z.im * h, s[2] + h * h];
                }
                *a = [s[0] / s[2].max(1e-6), s[1] / s[2].max(1e-6)];
            }
        });
    }

    /// Removes music from what is left without the voices.
    fn remove_music(&mut self, start: usize, end: usize) {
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
                let p = if p < w { p } else { 2 * (w - 1) - p };
                let (s, v) = (self.hist[p], self.voices[p]);
                *z = Cpx { re: (s[0] - v[0]) * h, im: (s[1] - v[1]) * h };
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
        self.nets.music.get_or_init(Net::new).run(&self.pool, &mut self.work, &self.spec, &mut self.mask, self.cfg.passes);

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

/// Left and right at one frequency, from bins `k` and `N - k` of a transform
/// that had left in its real and right in its imaginary part.
fn split([a, b]: [Cpx; 2]) -> [Cpx; 2] {
    [
        Cpx { re: 0.5 * (a.re + b.re), im: 0.5 * (a.im - b.im) },
        Cpx { re: 0.5 * (a.im + b.im), im: 0.5 * (b.re - a.re) },
    ]
}

/// The opposite of [`split`].
fn join([l, r]: [Cpx; 2]) -> [Cpx; 2] {
    [Cpx { re: l.re - r.im, im: l.im + r.re }, Cpx { re: l.re + r.im, im: r.re - l.im }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn good_steps_are_even_and_leave_enough_of_the_past() {
        let c = Config::live();
        let all = c.good_steps();
        assert!(all.iter().all(|n| n.is_multiple_of(EVEN) && *n <= c.max_step()));
        assert_eq!((all[0], all.last()), (EVEN, Some(&c.max_step())));
        let r = Remover::new(Arc::default(), Arc::new(Pool::new(1)), c);
        for n in all.iter().copied() {
            let start = c.window - c.delay() - n;
            assert!(start - r.context(start) >= if n < 2 * RATE { 2 * BEFORE } else { BEFORE });
        }
        // Normal, slightly late, very late.
        assert_eq!(c.next_step(all[1] + 9, all[1]), all[1]);
        assert_eq!(c.next_step(9000, 9000), 9000);
        assert_eq!(c.next_step(all[4] + 9, all[1]), all[4]);
        assert_eq!(c.next_step(usize::MAX, all[1]), c.max_step() / EVEN * EVEN);
        let old = Config { more_sounds: true, ..c };
        assert_eq!(old.next_step(30_000, 20_000), 30_000);
    }

    #[test]
    fn takes_the_longest_step() {
        let x: Vec<Frame> = (0..200_000).map(|i| [(i as f32 * 0.05).sin() * 0.2; 2]).collect();
        let (nets, pool) = (Arc::<Nets>::default(), Arc::new(Pool::new(8)));
        let small = Config { size: Size::Small, ..Config::live() };
        for cfg in [Config::live(), small, Config { size: Size::Middle, ..small }, Config { voices_only: true, ..small }, Config { more_sounds: true, passes: 1, ..small }, Config { size: Size::Small, ..Config::files() }] {
            let mut out = vec![];
            let mut r = Remover::new(nets.clone(), pool.clone(), cfg);
            r.step(&x[..cfg.max_step()], &mut out);
            assert!(cfg.max_step() > 2 * RATE && out.len() == cfg.max_step() && out.iter().flatten().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn a_late_step_can_be_bridged() {
        let x = noise(16 * EVEN);
        let mut r = remover(Config { size: Size::Small, music: 0.5, ..Config::live() });
        let (mut out, mut spare, mut apart, mut all) = (vec![], vec![], 0.0, 0.0);
        for (step, x) in x.chunks(EVEN).enumerate() {
            let from = out.len();
            r.step(x, &mut out);
            // Begins where the last step ended, and is close to what really comes.
            for (i, (a, b)) in spare.iter().zip(&out[from..]).enumerate() {
                let (a, b): (&Frame, &Frame) = (a, b);
                assert!(i > 0 || (a[0] - b[0]).abs() < 1e-3, "{a:?} {b:?}");
                if step > 2 {
                    apart += (a[0] - b[0]).powi(2);
                    all += b[0].powi(2);
                }
            }
            spare = r.spare();
            assert_eq!(spare.len(), r.cfg.delay());
        }
        assert!(all > 1.0 && apart < 0.2 * all, "{apart} of {all}");
    }

    #[test]
    fn splits_and_joins_left_and_right() {
        let x = [Cpx { re: 0.3, im: -0.7 }, Cpx { re: 1.1, im: 0.2 }];
        let y = join(split(x));
        assert!(x.iter().zip(y).all(|(a, b)| (a.re - b.re).abs() < 1e-6 && (a.im - b.im).abs() < 1e-6));
    }

    #[test]
    fn silence_is_remembered_and_forgotten_sounds_stay_away() {
        let step = 8 * HOP;
        let x: Vec<Frame> = (0..5 * step).map(|i| [(i as f32 * 0.05).sin() * 0.2 + (i * 7919 % 1013) as f32 / 1e4, (i as f32 * 0.021).sin() * 0.1]).collect();
        let mut out = [vec![], vec![]];
        for (long, out) in out.iter_mut().enumerate() {
            let mut r = remover(Config { size: Size::Middle, lookahead: NEAR, ..Config::live() });
            if long > 0 {
                x.chunks(step).for_each(|x| r.step(x, out));
                (0..r.cfg.window / step + 2).for_each(|_| r.step(&vec![[0.0; 2]; step], out));
                assert_eq!(r.later, [0; 4]);
                out.clear();
            }
            x.chunks(step).for_each(|x| r.step(x, out));
        }
        let all: f32 = x.iter().map(|x| x[0] * x[0]).sum();
        let apart: f32 = out[0].iter().zip(&out[1]).map(|(a, b)| (a[0] - b[0]).powi(2)).sum();
        assert!(apart < 1e-6 * all, "{apart} of {all}");
    }

    #[test]
    fn networks_rest_only_while_one_is_enough() {
        // Nothing of either may stay.
        let hiss = noise(4 * RATE);
        let chords: Vec<Frame> = (0..4 * RATE)
            .map(|i| {
                let t = i as f32 / RATE as f32;
                let root = [220.0, 174.6, 261.6][(t * 2.0) as usize % 3];
                [[1.0, 1.26, 1.5, 2.0].iter().map(|k| (t * root * k * std::f32::consts::TAU).sin()).sum::<f32>() * 0.05 * (1.0 - (t * 2.0).fract()); 2]
            })
            .collect();
        for x in [hiss, chords] {
            let (mut out, mut asked) = ([vec![], vec![]], [[0; 2]; 2]);
            for (never, (out, asked)) in out.iter_mut().zip(&mut asked).enumerate() {
                let mut r = remover(Config { size: Size::Middle, lookahead: NEAR, ..Config::live() });
                r.never_rest = never > 0;
                x.chunks_exact(24 * HOP).for_each(|x| r.step(x, out));
                *asked = r.rested;
            }
            let power = |y: &[Frame]| y.iter().map(|y| y[0] * y[0]).sum::<f32>();
            let apart: Vec<Frame> = out[0].iter().zip(&out[1]).map(|(a, b)| [a[0] - b[0]; 2]).collect();
            assert!(asked[0][0] * 2 > asked[0][1], "they hardly rested: {asked:?}");
            assert_eq!(asked[1][0], 0);
            assert!(power(&apart) < 1e-4 * power(&x), "{} of {}", power(&apart), power(&x));
        }
    }

    #[test]
    fn doubtful_sounds_get_quieter() {
        let mut r = remover(Config::live());
        let tone = |i: usize, f: f32| (i as f32 * f).sin() * 0.5;
        let n = 20 * HOP;
        let at = r.hist.len() - n;
        // The network kept nearly all of the low tone and a tenth of the high one.
        for i in 0..n {
            r.hist[at + i] = [tone(i, 0.05) + tone(i, 0.5), 0.0];
        }
        r.voices_new = (0..n).map(|i| [0.9 * tone(i, 0.05) + 0.1 * tone(i, 0.5), 0.0]).collect();
        r.doubt(4 * HOP, at);
        for (i, v) in r.voices_new.iter().enumerate().take(n - 2 * HOP).skip(5 * HOP) {
            let want = 0.9 * tone(i, 0.05) + 0.1 * (0.1 / SURE) * tone(i, 0.5);
            assert!((v[0] - want).abs() < 0.01 && v[1].abs() < 0.01, "sample {i}: {v:?}, not {want}");
        }
    }

    #[test]
    fn agreement_keeps_the_quieter_side() {
        let mut r = remover(Config::live());
        let tone = |i: usize, f: f32| (i as f32 * f).sin() * 0.5;
        let n = 20 * HOP;
        // Both hear the low tone on the left; only the first hears the rest.
        for least in [0.0, 0.5] {
            r.voices_new = (0..n).map(|i| [tone(i, 0.05) + tone(i, 0.5), tone(i, 0.2)]).collect();
            r.voices_two = (0..n).map(|i| [tone(i, 0.05), 0.0]).collect();
            r.agree(4 * HOP, least);
            for (i, v) in r.voices_new.iter().enumerate().take(n - 2 * HOP).skip(5 * HOP) {
                let want = [tone(i, 0.05) + least * tone(i, 0.5), least * tone(i, 0.2)];
                assert!((v[0] - want[0]).abs() < 0.01 && (v[1] - want[1]).abs() < 0.01, "sample {i}: {v:?}");
            }
        }
    }

    fn remover(cfg: Config) -> Remover {
        Remover::new(Arc::new(Nets::default()), Arc::new(Pool::new(4)), cfg)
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
        for more_sounds in [false, true] {
            let y = remover(Config { music: 0.999_999, more_sounds, ..small() }).process_all(&x, 9_000, |_| {});
            assert_eq!(x.len(), y.len());
            let err = x.iter().zip(&y).map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs())).fold(0.0, f32::max);
            assert!(err < 1e-3, "largest error {err}");
        }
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
    fn goes_on_without_the_strong_model() {
        let usual = Config { voices_only: true, size: Size::Small, ..Config::live() };
        let x: Vec<Frame> = (0..RATE / 2).map(|i| [(i as f32 * 0.03).sin() * 0.3; 2]).collect();
        let (mut a, mut b) = (remover(usual), remover(Config { strong: true, ..usual }));
        let (mut y, mut z) = (vec![], vec![]);
        a.step(&x, &mut y);
        b.step(&x, &mut z);
        assert!(!b.cfg.strong && y == z);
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
