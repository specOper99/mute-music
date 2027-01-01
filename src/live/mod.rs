//! Live mode: removes music from everything this computer plays. Each system has
//! its own way of taking the sound and playing the result; the work in between
//! is here.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(any(test, windows, target_os = "macos"))]
#[cfg_attr(not(any(windows, target_os = "macos")), allow(dead_code))]
mod sound;
#[cfg(windows)]
mod windows;

#[cfg(target_os = "linux")]
pub use linux::{run, spawn};
#[cfg(target_os = "macos")]
pub use macos::run;
#[cfg(windows)]
pub use windows::{guard, repair, run};

use crate::pace::{tune, Load, Plan};
use crate::stats::Meter;
use crate::{opts::Opts, Engine, Res};
use mute_music::stream::{Config, Frame, Remover, RATE};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::io::Write;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Set when live mode should end.
static STOP: AtomicBool = AtomicBool::new(false);

fn secs(n: usize) -> f32 {
    n as f32 / RATE as f32
}

/// Ends live mode properly when asked to by a signal.
#[cfg(unix)]
fn stop_on_signals() {
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    extern "C" fn on_signal(_: i32) {
        STOP.store(true, Relaxed);
    }
    // SAFETY: the handler only stores to an atomic.
    unsafe {
        for sig in [1, 2, 15] {
            signal(sig, on_signal as *const () as usize);
        }
    }
}

/// Ends live mode when the app that started it closes this end, or is gone.
#[cfg(not(target_os = "linux"))]
fn stop_with_parent(o: &Opts) {
    if o.tied {
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            STOP.store(true, Relaxed);
        });
    }
}

/// The networks and how to use them on this computer.
struct Work {
    remover: Remover,
    cfg: Config,
    plan: Plan,
    cost: f32,
    /// Whether to print numbers for the app.
    report: bool,
}

impl Work {
    fn prepare(o: &Opts) -> Res<Work> {
        let engine = Engine::open(o)?;
        let mut cfg = o.cfg;
        if !o.fixed && o.delay.is_some_and(|d| d >= 1.75) && cfg.remove_singing {
            // There is time to hear more of what follows, which improves quality.
            cfg.lookahead = Config::files().lookahead;
        }
        let (cfg, plan, cost) = tune(&engine, cfg, o.delay, o.fixed, true);
        if o.cfg.strong && !cfg.strong {
            eprintln!("The graphics chip is too slow or too busy for the strong model at this delay; using the usual voice models.");
        }
        if cost > 1.8 {
            eprintln!("Warning: this computer is probably too slow for live use ({cost:.1} s per step).");
        }
        let mut remover = engine.remover(cfg);
        // The first step takes much longer than the others.
        remover.step(&vec![[0.0; 2]; plan.step], &mut vec![]);
        Ok(Work { remover, cfg, plan, cost, report: o.report })
    }

    /// How late the sound is. The app waits for this line.
    fn saying(&self, picture: &str) -> String {
        format!(
            "Delay {:.2} s ({picture}). Each step takes {:.0} ms of every {:.0} ms.",
            secs(self.plan.delay), self.cost * 1e3, secs(self.plan.step) * 1e3
        )
    }

    /// Cleans what `feed` brings until live mode ends. `send` passes sound on to
    /// the speakers, with what to play if the next piece is late. If the picture is
    /// shifted, the delay must stay the same, and what is late is dropped; only then
    /// is `feed` locked while `send` works.
    fn run(mut self, feed: &Feed, picture: bool, mut send: impl FnMut(Vec<Frame>, Vec<Frame>) -> Res<()>) -> Res<()> {
        let (p, r) = (self.plan, &mut self.remover);
        // How far that reaches.
        let mut more = 0;
        let mut late = 0u32;
        let mut load = Load::new(self.cfg);
        let mut meter = self.report.then(|| Meter::new(r.cfg.delay()));
        let mut next_note = Instant::now() + Duration::from_secs(5);
        loop {
            let mut q = feed.input.lock().unwrap();
            while q.frames.len() < p.step && q.ended.is_none() && !STOP.load(Relaxed) {
                q = feed.more.wait_timeout(q, Duration::from_millis(200)).unwrap().0;
            }
            if STOP.load(Relaxed) {
                return Ok(());
            }
            if let Some(why) = q.ended.take() {
                return Err(why.into());
            }
            // Not from `cfg`: a lighter setting may be in use.
            let n = r.cfg.next_step(q.frames.len(), p.step);
            let input: Vec<Frame> = q.frames.drain(..n).collect();
            drop(q);
            let mut out = Vec::with_capacity(n);
            let took = Instant::now();
            r.step(&input, &mut out);
            let spent = took.elapsed().as_secs_f32();
            load.after_step(&mut r.cfg, spent / secs(n));
            let mut next = r.spare();
            // The next step brings at least this much.
            next.truncate(p.step);
            let mut q = feed.input.lock().unwrap();
            let now = q.total;
            if q.ledger.sent == 0 {
                // Some of the buffer time has already passed; wait out the rest.
                let wait = (p.buffer as u64).saturating_sub(now);
                // The picture is shifted by exactly the delay that was announced.
                q.ledger.sent = if picture { p.buffer as u64 } else { now + wait };
                // Without a shifted picture, `send` looks at what was captured.
                drop(q);
                send(vec![[0.0; 2]; wait as usize], vec![])?;
                q = feed.input.lock().unwrap();
            }
            if let Some(m) = &mut meter {
                m.step(&input, &out, spent, (q.ledger.sent - q.spare.used as u64, more), now, picture);
                if let Some(line) = m.line(&r.cfg, load.is_light(&r.cfg)) {
                    // If the app is gone, live mode is about to end properly.
                    let _ = writeln!(std::io::stdout(), "{line}");
                }
            }
            more = next.len() as u64;
            if picture {
                // Whoever brings sound also sends the spare; it must not come in between.
                q.spare.renew(&mut out, std::mem::take(&mut next));
                let skip = q.ledger.send(out.len() as u64, now);
                if skip > 0 {
                    late += 1;
                    out.drain(..skip as usize);
                }
                send(out, next)?;
                drop(q);
            } else {
                q.ledger.send(out.len() as u64, now);
                drop(q);
                send(out, next)?;
            }
            if late > 0 && Instant::now() > next_note {
                eprintln!("The computer was too busy {late} time(s); try a longer --delay.");
                (late, next_note) = (0, Instant::now() + Duration::from_secs(30));
            }
        }
    }
}

#[derive(Default)]
struct Input {
    frames: Vec<Frame>,
    /// Samples captured since the start; doubles as the clock of the speakers.
    total: u64,
    /// Why no more will come.
    ended: Option<String>,
    ledger: Ledger,
    /// Only used if the picture is shifted. The others have a [`sound::Queue`].
    spare: Spare,
}

/// What the networks already think of the sound that comes next. If the next step is
/// late, this is played; it is a little worse, but much better than a gap.
#[derive(Default)]
struct Spare {
    frames: Vec<Frame>,
    used: usize,
}

/// Samples over which the real answer takes over from the spare one (5 ms).
const JOIN: usize = 220;

impl Spare {
    /// At most `n` more samples.
    fn take(&mut self, n: usize) -> &[Frame] {
        let from = self.used;
        self.used = self.frames.len().min(from + n);
        &self.frames[from..self.used]
    }

    /// Leaves in `new` what was not played yet. `next` is for the step after it.
    fn renew(&mut self, new: &mut Vec<Frame>, next: Vec<Frame>) {
        if self.used > 0 {
            new.drain(..self.used.min(new.len()));
            let rest = &self.frames[self.used..];
            let n = JOIN.min(rest.len());
            for (i, (x, old)) in new.iter_mut().zip(&rest[..n]).enumerate() {
                let g = (i as f32 + 0.5) / n as f32;
                *x = std::array::from_fn(|c| x[c] * g + old[c] * (1.0 - g));
            }
        }
        (self.frames, self.used) = (next, 0);
    }
}

/// What was captured and is still to be cleaned.
#[derive(Default)]
struct Feed {
    input: Mutex<Input>,
    more: Condvar,
}

impl Feed {
    fn push(&self, add: impl FnOnce(&mut Vec<Frame>)) {
        let mut q = self.input.lock().unwrap();
        let before = q.frames.len();
        add(&mut q.frames);
        q.total += (q.frames.len() - before) as u64;
        self.more.notify_one();
    }

    /// Like `push`, but never waits: what cannot be passed on now stays in `from`.
    #[cfg(any(test, target_os = "macos"))]
    fn offer(&self, from: &mut Vec<Frame>) {
        if let Ok(mut q) = self.input.try_lock() {
            q.total += from.len() as u64;
            q.frames.append(from);
            drop(q);
            self.more.notify_one();
        }
    }

    /// If the speakers have less than `least` samples left, there may be a spare for
    /// them.
    #[cfg(any(test, target_os = "linux"))]
    fn bridge(&self, least: u64, send: impl FnOnce(Vec<Frame>)) {
        let q = &mut *self.input.lock().unwrap();
        let short = (q.total + least).saturating_sub(q.ledger.sent);
        if q.ledger.sent > 0 && short > 0 {
            let x = q.spare.take(short as usize).to_vec();
            q.ledger.sent += x.len() as u64;
            if !x.is_empty() {
                send(x);
            }
        }
    }

    fn end(&self, why: impl Into<String>) {
        self.input.lock().unwrap().ended.get_or_insert(why.into());
        self.more.notify_one();
    }
}

/// Keeps the delay constant. The speakers use up samples exactly as fast as
/// new ones are captured, so if more were captured than were ever sent, the
/// speakers ran dry. What should have played by then is dropped; otherwise
/// every hiccup would push sound and picture further apart.
#[derive(Default)]
struct Ledger {
    /// Position on the capture clock up to which the speakers have sound.
    sent: u64,
}

impl Ledger {
    /// Returns how many of `n` new samples are already too late.
    fn send(&mut self, n: u64, captured: u64) -> u64 {
        let late = captured.saturating_sub(self.sent).min(n);
        self.sent += n;
        late
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_drops_only_what_is_late() {
        let mut l = Ledger { sent: 1000 };
        assert_eq!(l.send(500, 900), 0);
        assert_eq!(l.send(500, 1700), 200);
        assert_eq!(l.send(500, 9000), 500);
    }

    #[test]
    fn a_spare_fills_in_and_nothing_is_played_twice() {
        let feed = Feed::default();
        let count = |from: usize, n: usize| (from..from + n).map(|i| [i as f32; 2]).collect::<Vec<_>>();
        let mut heard = count(0, 1000);
        {
            let mut q = feed.input.lock().unwrap();
            q.ledger.sent = 1000;
            q.spare.renew(&mut vec![], count(1000, 700));
        }
        for total in [300, 600, 900, 1100, 1300] {
            feed.push(|x| x.resize(x.len() + total - feed_total(x), [0.0; 2]));
            feed.bridge(200, |x| heard.extend(x));
        }
        assert_eq!(heard, count(0, 1500));
        // The step that was late, and one that is not.
        let mut q = feed.input.lock().unwrap();
        let mut new = count(1000, 2000);
        q.spare.renew(&mut new, count(3000, 700));
        new.iter_mut().for_each(|x| *x = x.map(f32::round));
        assert_eq!(new, count(1500, 1500));
        let mut new = count(3000, 900);
        q.spare.renew(&mut new, vec![]);
        assert_eq!(new, count(3000, 900));
        // Used up.
        q.spare.renew(&mut vec![], count(0, 30));
        assert_eq!((q.spare.take(50).len(), q.spare.take(50).len()), (30, 0));
    }

    /// On Windows and macOS, `send` needs to know how much was captured.
    #[test]
    fn sending_may_look_at_the_capture() {
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let cfg = Config { size: mute_music::voice::Size::Small, ..Config::live() };
            let plan = Plan { step: cfg.good_steps()[0], buffer: 20000, delay: 20000 + cfg.delay() };
            let work = Work { remover: Engine::new(2).remover(cfg), cfg, plan, cost: 0.01, report: true };
            let feed = Feed::default();
            feed.push(|x| x.resize(plan.step, [0.1; 2]));
            let mut pieces = 0;
            let done = work.run(&feed, false, |out, _| {
                let captured = feed.input.lock().unwrap().total;
                tell.send((out.len(), captured)).unwrap();
                pieces += 1;
                if pieces == 4 {
                    feed.end("enough");
                } else if pieces > 1 {
                    feed.push(|x| x.resize(x.len() + plan.step, [0.1; 2]));
                }
                Ok(())
            });
            assert_eq!(done.unwrap_err().to_string(), "enough");
        });
        let heard: Vec<_> = (0..4).map(|_| told.recv_timeout(Duration::from_secs(20)).expect("it waits for itself")).collect();
        assert!(heard[1..].iter().all(|x| x.0 == heard[1].0) && heard[3].1 > heard[1].1, "{heard:?}");
    }

    /// Nothing takes sound out in that test, so all that came is still there.
    fn feed_total(x: &[Frame]) -> usize {
        x.len()
    }
}
