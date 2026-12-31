//! Numbers about live mode: how late the sound is, how much work it takes and
//! what is taken out. Live mode measures them and prints a line twice a second;
//! the app keeps the last minutes for its window and its icon.

use mute_music::stream::{Config, Frame, RATE};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// How much the app remembers: a little more than the charts show.
const KEPT: usize = 300;
/// Without news for this long, nothing plays.
const FRESH: Duration = Duration::from_millis(2500);
/// So many silent samples in a row are only a pause.
const PAUSE: usize = 10;
/// Mean square below which there is nothing to hear.
const SILENT: f64 = 1e-8;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Sample {
    /// Seconds from the moment a sound was played until it is heard.
    pub delay: f32,
    /// Seconds until it was ready; the slowest step counts.
    pub ready: f32,
    /// Part of the time that went into work.
    pub load: f32,
    /// Mean square of what stays and of what was taken out.
    pub kept: f32,
    pub gone: f32,
    /// Seconds in which there was something to hear.
    pub sound: f32,
    /// Interruptions.
    pub gaps: u32,
    /// The networks in use, and whether they are lighter than planned.
    pub model: String,
    pub light: bool,
}

const START: &str = "Now ";

impl Sample {
    fn text(&self) -> String {
        format!(
            "{START}delay={} ready={} load={} kept={} gone={} sound={} gaps={} model={} light={}",
            self.delay, self.ready, self.load, self.kept, self.gone, self.sound, self.gaps, self.model, self.light as u8
        )
    }

    /// Reads a line of live mode, if it is one of these.
    pub fn read(line: &str) -> Option<Sample> {
        let mut s = Sample::default();
        for (k, v) in line.strip_prefix(START)?.split(' ').filter_map(|p| p.split_once('=')) {
            let number = || v.parse::<f32>().ok().filter(|v| v.is_finite());
            match k {
                "delay" => s.delay = number()?,
                "ready" => s.ready = number()?,
                "load" => s.load = number()?,
                "kept" => s.kept = number()?,
                "gone" => s.gone = number()?,
                "sound" => s.sound = number()?,
                "gaps" => s.gaps = v.parse().ok()?,
                "model" => s.model = v.chars().filter(|c| c.is_ascii_lowercase()).collect(),
                "light" => s.light = v == "1",
                _ => {}
            }
        }
        Some(s)
    }
}

/// The networks in use, in one word that the page knows.
pub fn model(cfg: &Config) -> &'static str {
    if cfg.strong { "strong" } else { ["small", "middle", "normal"][cfg.size as usize] }
}

/// Measures live mode.
pub struct Meter {
    /// Sound that went in and has not come out yet.
    held: Vec<Frame>,
    trail: usize,
    /// Samples cleaned so far.
    taken: u64,
    /// By how many samples gaps have made the sound later.
    shift: f64,
    since: Instant,
    /// Samples, seconds of work and sums of squares since then.
    covered: usize,
    spent: f64,
    kept: f64,
    gone: f64,
    now: Sample,
}

impl Meter {
    /// `trail` is what [`Config::delay`] says.
    pub fn new(trail: usize) -> Meter {
        Meter { held: vec![[0.0; 2]; trail], trail, taken: 0, shift: 0.0, since: Instant::now(), covered: 0, spent: 0.0, kept: 0.0, gone: 0.0, now: Sample::default() }
    }

    /// After a step that took `spent` seconds. The speakers have sound up to `sent`
    /// on the capture clock, and `more` that is good enough; the clock is at
    /// `captured` now. If the picture is not
    /// shifted, the sound gets later with each gap.
    pub fn step(&mut self, input: &[Frame], out: &[Frame], spent: f32, (sent, more): (u64, u64), captured: u64, picture: bool) {
        let late = captured as f64 - (sent + more) as f64 - self.shift;
        if late > 0.0 {
            self.now.gaps += 1;
            if !picture {
                // Too much of it is dropped instead; see `live/sound.rs`.
                self.shift = if self.shift + late > RATE as f64 / 2.0 { 0.0 } else { self.shift + late };
            }
        }
        let from = self.taken as f64 - self.trail as f64;
        self.now.delay = ((sent as f64 + self.shift - from) / RATE as f64) as f32;
        self.now.ready = self.now.ready.max(((captured as f64 - from) / RATE as f64) as f32);
        self.taken += input.len() as u64;
        self.covered += input.len();
        self.spent += spent as f64;

        self.held.extend_from_slice(input);
        let (mut kept, mut gone) = (0f64, 0f64);
        for (x, y) in self.held.iter().zip(out) {
            for c in 0..2 {
                kept += (y[c] * y[c]) as f64;
                gone += ((x[c] - y[c]) * (x[c] - y[c])) as f64;
            }
        }
        self.held.drain(..input.len());
        if kept + gone > SILENT * 2.0 * out.len() as f64 {
            self.now.sound += out.len() as f32 / RATE as f32;
        }
        self.kept += kept;
        self.gone += gone;
    }

    /// Twice a second, the line that says it all.
    pub fn line(&mut self, cfg: &Config, light: bool) -> Option<String> {
        if self.since.elapsed() < Duration::from_millis(480) || self.covered == 0 {
            return None;
        }
        let n = self.covered as f64;
        let s = Sample {
            load: (self.spent * RATE as f64 / n) as f32,
            kept: (self.kept / n / 2.0) as f32,
            gone: (self.gone / n / 2.0) as f32,
            model: model(cfg).into(),
            light,
            ..std::mem::take(&mut self.now)
        };
        (self.since, self.covered, self.spent, self.kept, self.gone) = (Instant::now(), 0, 0.0, 0.0, 0.0);
        Some(s.text())
    }
}

/// What the app remembers.
pub struct Watch {
    start: Instant,
    /// Number, seconds since the start, and what was measured.
    past: VecDeque<(u64, f64, Sample)>,
    count: u64,
    last: Option<Instant>,
    /// Since when music is being removed.
    on: Option<Instant>,
    gaps: u32,
    /// Seconds of sound cleaned, and files, since the app was started.
    cleaned: f64,
    files: u32,
    /// The file being cleaned, and how far it is.
    file: Option<(String, f64)>,
}

impl Default for Watch {
    fn default() -> Self {
        Watch { start: Instant::now(), past: VecDeque::new(), count: 0, last: None, on: None, gaps: 0, cleaned: 0.0, files: 0, file: None }
    }
}

impl Watch {
    /// Whether files are being cleaned or were cleaned since the start.
    #[cfg_attr(not(any(target_os = "linux", target_os = "macos", windows)), allow(dead_code))]
    pub fn has_files(&self) -> bool {
        self.files > 0 || self.file.is_some()
    }

    pub fn turned(&mut self, on: bool) {
        (self.on, self.last) = (on.then(Instant::now), None);
        if on {
            self.gaps = 0;
        }
    }

    pub fn add(&mut self, s: Sample) {
        self.count += 1;
        self.last = Some(Instant::now());
        self.gaps += s.gaps;
        self.cleaned += s.sound as f64;
        self.past.push_back((self.count, self.start.elapsed().as_secs_f64(), s));
        while self.past.len() > KEPT {
            self.past.pop_front();
        }
    }

    pub fn working_on(&mut self, file: Option<(String, f64)>) {
        self.file = file;
    }

    pub fn file_done(&mut self) {
        self.files += 1;
    }

    pub fn file(&self) -> Option<&(String, f64)> {
        self.file.as_ref()
    }

    /// The newest numbers, unless nothing plays. A pause of a few seconds is not
    /// the end.
    pub fn now(&self) -> Option<&Sample> {
        let fresh = self.on.is_some() && self.last.is_some_and(|l| l.elapsed() < FRESH);
        let plays = fresh && self.past.iter().rev().take(PAUSE).any(|(.., s)| s.sound > 0.0);
        self.past.back().map(|(.., s)| s).filter(|_| plays)
    }

    /// For the page: the totals, and what was measured after number `after`.
    pub fn json(&self, after: u64) -> String {
        let last = self.past.back().map(|(.., s)| s);
        let rows: Vec<String> = self.past.iter().filter(|(n, ..)| *n > after).map(|(n, t, s)| {
            format!("[{n},{t:.2},{:.3},{:.3},{:.3},{:e},{:e}]", s.delay, s.ready, s.load, s.kept, s.gone)
        }).collect();
        format!(
            "\"stats\":{{\"clock\":{:.2},\"since\":{},\"gaps\":{},\"cleaned\":{:.0},\"files\":{},\"model\":\"{}\",\"light\":{}}},\"samples\":[{}]",
            self.start.elapsed().as_secs_f64(), self.on.map_or("null".into(), |s| s.elapsed().as_secs().to_string()), self.gaps, self.cleaned, self.files,
            last.map_or("", |s| &s.model), last.is_some_and(|s| s.light), rows.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_survive_the_trip() {
        let s = Sample { delay: 0.72, ready: 0.5, load: 0.341, kept: 1.5e-7, gone: 0.02, sound: 0.5, gaps: 2, model: "middle".into(), light: true };
        assert_eq!(Sample::read(&s.text()), Some(s));
        assert_eq!(Sample::read("Delay 0.72 s (x)."), None);
        assert_eq!(Sample::read("Now delay=NaN"), None);
    }

    /// Half of every sound is taken out, 100 samples after it came in.
    #[test]
    fn meter_measures_delay_work_and_music() {
        let mut m = Meter::new(100);
        let x: Vec<Frame> = (0..4410).map(|i| [if i % 2 == 0 { 0.4 } else { -0.4 }; 2]).collect();
        let delayed: Vec<Frame> = (0..4410).map(|i| if i < 100 { [0.0; 2] } else { x[i - 100].map(|v| v / 2.0) }).collect();
        // Captured 4410 and 2205 more while working; the speakers have 8820.
        m.step(&x, &delayed, 0.05, (8820, 0), 6615, true);
        assert_eq!(m.line(&Config::live(), false), None, "not that often");
        m.since -= Duration::from_secs(1);
        let s = Sample::read(&m.line(&Config::live(), false).unwrap()).unwrap();
        assert!((s.delay - 8920.0 / 44100.0).abs() < 1e-4 && (s.ready - 6715.0 / 44100.0).abs() < 1e-4, "{s:?}");
        assert!((s.load - 0.5).abs() < 1e-3 && (s.kept - s.gone).abs() < 1e-5 && (s.kept - 0.04).abs() < 0.002, "{s:?}");
        assert_eq!((s.gaps, s.model.as_str(), s.sound), (0, "normal", 0.1));

        // The speakers ran dry: with a picture the delay stays, without one it grows.
        for (picture, longer) in [(true, 0.0), (false, 1000.0)] {
            let mut m = Meter::new(0);
            m.step(&x, &x, 0.05, (8820, 1000), 9820, picture);
            assert_eq!(m.now.gaps, 0, "the spare was enough");
            m.taken = 0;
            m.step(&x, &x, 0.05, (8820, 0), 9820, picture);
            assert_eq!(m.now.gaps, 1);
            assert!((m.now.delay as f64 - (8820.0 + longer) / 44100.0).abs() < 1e-4, "{picture} {}", m.now.delay);
        }
    }

    #[test]
    fn watch_tells_only_what_is_new_and_knows_silence() {
        let mut w = Watch::default();
        w.turned(true);
        assert!(w.now().is_none());
        for _ in 0..KEPT + 5 {
            w.add(Sample { sound: 0.5, gaps: 1, model: "small".into(), ..Sample::default() });
        }
        assert!(w.now().is_some() && w.past.len() == KEPT);
        let (all, last) = (w.json(0), w.json(KEPT as u64 + 4));
        assert_eq!((all.matches("],[").count(), last.matches("],[").count()), (KEPT - 1, 0));
        assert!(last.contains("\"samples\":[[305,") && last.contains("\"gaps\":305") && last.contains("\"model\":\"small\""), "{last}");
        w.add(Sample::default());
        assert!(w.now().is_some(), "a pause");
        (0..PAUSE).for_each(|_| w.add(Sample::default()));
        assert!(w.now().is_none(), "silence");
        w.turned(false);
        assert!(w.json(0).contains("\"since\":null"));
    }
}
