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
        let (cfg, plan, cost) = tune(&engine, cfg, o.delay, o.fixed);
        if o.cfg.strong && !cfg.strong {
            eprintln!("The graphics chip is too slow or too busy for the strong model at this delay; using the usual voice models.");
        }
        if cost > 1.8 {
            eprintln!("Warning: this computer is probably too slow for live use ({cost:.1} s per step).");
        }
        Ok(Work { remover: engine.remover(cfg), cfg, plan, cost, report: o.report })
    }

    /// How late the sound is. The app waits for this line.
    fn saying(&self, picture: &str) -> String {
        format!(
            "Delay {:.2} s ({picture}). Each step takes {:.0} ms of every {:.0} ms.",
            secs(self.plan.delay), self.cost * 1e3, secs(self.plan.step) * 1e3
        )
    }

    /// Cleans what `feed` brings until live mode ends. `send` passes sound on to
    /// the speakers. If the picture is shifted, the delay must stay the same, and
    /// what is late is dropped.
    fn run(mut self, feed: &Feed, picture: bool, mut send: impl FnMut(Vec<Frame>) -> Res<()>) -> Res<()> {
        let (p, r) = (self.plan, &mut self.remover);
        let mut ledger = Ledger::default();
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
            let now = feed.input.lock().unwrap().total;
            if ledger.sent == 0 {
                // Some of the buffer time has already passed; wait out the rest.
                ledger.sent = (p.buffer as u64).max(now);
                send(vec![[0.0; 2]; (ledger.sent - now) as usize])?;
            }
            if let Some(m) = &mut meter {
                m.step(&input, &out, spent, ledger.sent, now, picture);
                if let Some(line) = m.line(&r.cfg, load.is_light(&r.cfg)) {
                    // If the app is gone, live mode is about to end properly.
                    let _ = writeln!(std::io::stdout(), "{line}");
                }
            }
            let skip = ledger.send(out.len() as u64, now);
            if skip > 0 && picture {
                late += 1;
                out.drain(..skip as usize);
            }
            send(out)?;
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
}
