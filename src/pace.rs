//! Chooses step size and buffering for live use on this computer.

use crate::Engine;
use mute_music::stream::{Config, Frame, Remover, AHEAD, RATE, SOME};
use mute_music::voice::{Size, EVEN};
use std::time::{Duration, Instant};

/// Allowance for pipes and the sound system's own buffers. On Linux half of the
/// smaller one was enough in tests.
const IO_MARGIN: f32 = if cfg!(target_os = "linux") { 0.04 } else { 0.06 };

/// How much longer than measured a step may take before the sound breaks, not
/// counting `IO_MARGIN`. What counts is the slowest of a few measured steps.
const RESERVE: f32 = 2.0;
/// The same for who asks for less than [`USUAL`]. Who hears gaps can choose a
/// longer delay, or gets it by itself where the picture is not shifted.
const QUICK_RESERVE: f32 = 1.5;
/// Where [`Remover::spare`] fills in for a step that is late, the reserve is shorter by
/// as much as that sounds good, in seconds,
const SPARE: f32 = 0.1;
/// but at least this long.
const SPARE_RESERVE: f32 = 1.25;

/// How much longer than measured the graphics chip may take before the usual
/// networks do its work.
const PATIENCE: f32 = 1.4;

/// The share of the time that steps may take when the delay is up to the program.
const EASY: f32 = 0.65;

/// How much of the future the strong model and the older network need.
const FAR: usize = 4096;

/// The delay to aim for when none was asked for and the quickest good one takes
/// longer.
const USUAL: f32 = 1.0;

/// How the requested delay is divided.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    /// New samples per step.
    pub step: usize,
    /// Time from capturing a sample to playing its output position: filling a
    /// step, processing it, and a reserve for hiccups.
    pub buffer: usize,
    /// Total delay in samples.
    pub delay: usize,
}

/// `cost` is the measured time of one step in seconds.
pub fn plan(cfg: &Config, want: f32, cost: f32) -> Plan {
    let fixed = cfg.delay() as f32 / RATE as f32 + IO_MARGIN + cost * RESERVE;
    // A step may use at most 70 % of the time it covers.
    let step = (want - fixed).max(cost / 0.7).clamp(0.1, cfg.max_step() as f32 / RATE as f32);
    plan_step(cfg, (step * RATE as f32) as usize, cost * RESERVE)
}

/// `work` is the time that a step may take, in seconds.
fn plan_step(cfg: &Config, step: usize, work: f32) -> Plan {
    let buffer = step + ((work + IO_MARGIN) * RATE as f32) as usize;
    Plan { step, buffer, delay: buffer + cfg.delay() }
}

/// What one step costs with networks that remember: something for every step,
/// and more for every sample in it.
#[derive(Clone, Copy)]
struct Cost {
    step: f32,
    sample: f32,
}

impl Cost {
    fn of(&self, n: usize) -> f32 {
        self.step + self.sample * n as f32
    }

    /// From two measured steps. Noise must not make long steps look free.
    fn from(short: (usize, f32), long: (usize, f32)) -> Cost {
        let sample = ((long.1 - short.1) / (long.0 - short.0) as f32).max(0.0);
        Cost { step: (short.1 - sample * short.0 as f32).max(0.0), sample }
    }
}

/// The step for such networks, and what it costs. The longest one that keeps the
/// delay takes the least work per second of sound. If none does, the one with the
/// shortest delay counts. Without a wanted delay, that is the shortest one that is
/// [`EASY`].
fn choose(cfg: &Config, want: Option<f32>, spare: bool, cost: Cost) -> (Plan, f32) {
    // The strong model needs the time to wait for its turn.
    let reserve = if want.is_some_and(|w| w < USUAL) { QUICK_RESERVE } else { RESERVE };
    let work = |cost: f32| if spare && !cfg.strong { (cost * reserve - SPARE).max(cost * SPARE_RESERVE) } else { cost * reserve };
    let steps = |most: f32| {
        let all = cfg.good_steps().into_iter().map(|n| (plan_step(cfg, n, work(cost.of(n))), cost.of(n)));
        all.filter(move |(p, c)| share(p, *c) <= most)
    };
    let quickest = |a: &(Plan, f32), b: &(Plan, f32)| a.0.delay.cmp(&b.0.delay);
    let found = match want {
        Some(want) => steps(0.7).filter(|(p, _)| fits(p, want)).max_by_key(|(p, _)| p.step),
        // Over a network, and without a spare, very short steps are a risk.
        None => steps(EASY).filter(|(p, _)| spare || p.step > EVEN).min_by(quickest),
    };
    found.or_else(|| steps(0.7).min_by(quickest)).unwrap_or_else(|| {
        // Too slow for live use whatever the step.
        let n = cfg.good_steps().pop().unwrap_or(cfg.max_step());
        (plan_step(cfg, n, work(cost.of(n))), cost.of(n))
    })
}

fn fits(p: &Plan, want: f32) -> bool {
    p.delay as f32 <= want * 1.05 * RATE as f32
}

/// Picks the best live settings that this computer can run within a total delay
/// of `want` seconds, or as quickly as it can without losing quality or keeping
/// the computer busy: the full voice network or the small one, half a second of
/// the future or a twentieth, the music network with 4 s of the past or 3 s, and as
/// the last resort the lightest way to keep all sounds. `spare` says whether late steps
/// are bridged. Also returns the time one step takes, in seconds.
pub fn tune(engine: &Engine, cfg: Config, want: Option<f32>, fixed: bool, spare: bool) -> (Config, Plan, f32) {
    let mut known = Known { spare, ..Known::default() };
    let least = if !fixed && (cfg.strong || cfg.finds_music()) { FAR } else { 0 };
    let cfg = Config { lookahead: cfg.lookahead.max(least), ..cfg };
    if want.is_none() && !fixed && !cfg.strong && !cfg.finds_music() {
        let cfg = Config { lookahead: cfg.lookahead.max(SOME), ..cfg };
        let (p, cost) = fit(engine, &cfg, None, 0.7, &mut known, false);
        // On a busy computer it may take more than `EASY`; that is still better
        // than lighter models.
        if fits(&p, USUAL) && share(&p, cost) <= 0.7 {
            return (cfg, p, cost);
        }
    }
    // The strong model needs that long; who asks for it wants its voices.
    let want = if cfg.strong { want.unwrap_or(USUAL).max(USUAL) } else { want.unwrap_or(USUAL) };
    let mut sizes = vec![cfg.size];
    while let Some(size) = lighter(&Config { size: sizes[sizes.len() - 1], ..cfg }) {
        sizes.push(size);
    }
    let mut windows = vec![cfg.window];
    if !fixed && cfg.finds_music() {
        windows.push(Config::live_light().window);
    }
    let mut all: Vec<Config> = sizes.iter().flat_map(|&size| windows.iter().map(move |&window| Config { size, window, strong: false, ..cfg })).collect();
    if !fixed && !cfg.finds_music() {
        // Hearing more of the future leaves less music. The rest of the delay is
        // hardly ever less than this.
        let worth = |n: usize| n as f32 / RATE as f32 + if known.spare { 0.2 } else { 0.35 } <= want;
        let far = AHEAD.into_iter().filter(|&n| n > cfg.lookahead && worth(n));
        let far: Vec<usize> = far.chain([cfg.lookahead]).collect();
        all = all.into_iter().flat_map(|c| far.iter().map(move |&lookahead| Config { lookahead, ..c })).collect();
    }
    if cfg.strong {
        // First choice, if the graphics chip is fast enough. With a longer delay
        // it gets longer steps: they were measured to help as much as hearing more
        // of the future, for a third of the work.
        all.insert(0, cfg);
    }
    if cfg.finds_music() && !cfg.remove_singing {
        all.push(Config { size: Size::Small, more_sounds: false, ..cfg });
    }
    let mut best = None;
    for c in all {
        // Like hearing more of the past, more of the future is not worth a busy
        // computer.
        let most = if c.lookahead > cfg.lookahead { 0.5 } else { f32::INFINITY };
        let (p, cost) = fit(engine, &c, Some(want), most, &mut known, false);
        let busy = share(&p, cost) > most;
        if fits(&p, want) && !busy {
            if c.strong {
                // The usual networks take over when the chip is late, so they must
                // be ready, and the wait must leave them time.
                measure(&mut engine.remover(Config { strong: false, ..c }), p.step.min(RATE / 2), 1);
                return (Config { patience: PATIENCE * cost, ..c }, p, cost);
            }
            return (c, p, cost);
        }
        if best.as_ref().is_none_or(|(_, b, _): &(Config, Plan, f32)| p.delay < b.delay) {
            best = Some((c, p, cost));
        }
    }
    // Nothing fits: take the closest, measured properly.
    let (cfg, ..) = best.unwrap();
    if !cfg.finds_music() {
        let (p, cost) = fit(engine, &cfg, Some(want), f32::INFINITY, &mut known, true);
        return (cfg, p, cost);
    }
    let cost = measure(&mut engine.remover(cfg), cfg.max_step().min(RATE), 3);
    (cfg, plan(&cfg, want, cost), cost)
}

/// The next lighter size that makes a difference.
fn lighter(cfg: &Config) -> Option<Size> {
    match cfg.size {
        Size::Full if cfg.finds_music() || cfg.voices_only => (!cfg.remove_singing).then_some(Size::Small),
        Size::Full => Some(Size::Middle),
        Size::Middle => Some(Size::Small),
        Size::Small => None,
    }
}

/// Part of the time that is spent working.
fn share(p: &Plan, cost: f32) -> f32 {
    cost / p.step as f32 * RATE as f32
}

/// What has been measured about the networks, by size and whether it was the strong
/// model, and whether that was done with care. How far they hear ahead makes little
/// difference.
#[derive(Default)]
struct Known {
    costs: Vec<((Size, bool), Cost, bool)>,
    /// Whether late steps are bridged.
    spare: bool,
}

/// The plan for these settings and the time of one step. `most` is the share of
/// the time they may take. Unless it is the `last` try, one step is enough to rule out
/// settings that are far too slow, so that slow computers do not have to try them all.
fn fit(engine: &Engine, cfg: &Config, want: Option<f32>, most: f32, known: &mut Known, last: bool) -> (Plan, f32) {
    let spare = known.spare;
    let most_delay = want.unwrap_or(USUAL);
    let steps = cfg.good_steps();
    if let [short, _, .., _] = steps[..] {
        let mut r = engine.remover(*cfg);
        let long = steps[(steps.len() - 1).min(5)];
        let costs = |r: &mut Remover, tries| Cost::from((short, measure(r, short, tries)), (long, measure(r, long, tries)));
        let kind = (cfg.size, cfg.strong);
        let mut each = None;
        if !last {
            let first = known.costs.iter().find(|k| k.0 == kind).map(|k| (k.1, k.2));
            let (first, sure) = first.unwrap_or_else(|| {
                // The others take at least so many times as long as the small one,
                // so they need no try of their own on a very slow computer.
                let times = match cfg.size {
                    _ if cfg.strong => 0.0,
                    Size::Full => 3.0,
                    Size::Middle => 2.0,
                    Size::Small => 0.0,
                };
                let least = if times > 0.0 { times * measure(&mut engine.remover(Config { size: Size::Small, ..*cfg }), short, 1) } else { 0.0 };
                let one = if least > most_delay { least } else { measure(&mut r, short, 1) };
                // If this takes so long, a longer step will not save it.
                let hopeless = one > most_delay;
                let c = if hopeless { Cost { step: one, sample: 0.0 } } else { Cost::from((short, one), (long, measure(&mut r, long, 1))) };
                known.costs.push((kind, c, false));
                (c, false)
            });
            let (p, cost) = choose(cfg, want, spare, first);
            if p.delay as f32 > most_delay * 1.2 * RATE as f32 || share(&p, cost) > most * 1.3 {
                return (p, cost);
            }
            each = sure.then_some(first);
        }
        let mut each = each.unwrap_or_else(|| costs(&mut r, 4));
        let (mut p, mut cost) = choose(cfg, want, spare, each);
        for _ in 0..3 {
            let real = measure(&mut r, p.step, 3);
            if real <= cost * 1.05 {
                break;
            }
            each = Cost { step: each.step * real / cost, sample: each.sample * real / cost };
            (p, cost) = choose(cfg, want, spare, each);
        }
        known.costs.retain(|k| k.0 != kind);
        known.costs.push((kind, each, true));
        return (p, cost);
    }
    let want = most_delay;
    // One quick try is enough to rule out settings that are far too slow.
    let quick = measure(&mut engine.remover(*cfg), RATE / 2, 1);
    let mut p = plan(cfg, want, quick);
    if p.delay as f32 > want * 1.2 * RATE as f32 {
        return (p, quick);
    }
    let mut cost = measure(&mut engine.remover(*cfg), RATE / 2, 4);
    p = plan(cfg, want, cost);
    // Longer steps take more time than the one that was measured.
    for _ in 0..3 {
        let real = measure(&mut engine.remover(*cfg), p.step, 3);
        if real <= cost * 1.05 {
            break;
        }
        cost = real;
        p = plan(cfg, want, cost);
    }
    (p, cost)
}

/// Times `tries` steps of `n` samples of noise with all networks at work; the slowest
/// one counts. Hiccups matter less for steps that take long, so those get fewer tries.
pub fn measure(r: &mut Remover, n: usize, tries: usize) -> f32 {
    let mut s = 1u32;
    let noise: Vec<Frame> = (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            [(s >> 16) as f32 / 65536.0 - 0.5; 2]
        })
        .collect();
    let mut out = vec![];
    r.never_rest = true;
    r.step(&noise, &mut out);
    let (start, mut slowest) = (Instant::now(), 0f32);
    for _ in 0..tries {
        out.clear();
        let t = Instant::now();
        r.step(&noise, &mut out);
        slowest = slowest.max(t.elapsed().as_secs_f32());
        if start.elapsed() > Duration::from_secs(1) {
            break;
        }
    }
    slowest
}

/// Switches to lighter settings while the computer is too busy, for example
/// because another program slows the processor down, and back afterwards.
pub struct Load {
    wanted: Config,
    slow: u32,
    since: Instant,
    retry: Duration,
}

impl Load {
    pub fn new(wanted: Config) -> Load {
        Load { wanted, slow: 0, since: Instant::now(), retry: Duration::from_secs(60) }
    }

    /// Whether these settings are lighter than what was wanted.
    pub fn is_light(&self, cfg: &Config) -> bool {
        (cfg.size, cfg.more_sounds, cfg.strong) != (self.wanted.size, self.wanted.more_sounds, self.wanted.strong)
    }

    /// `share` is the time the step took, divided by the time it covers.
    pub fn after_step(&mut self, cfg: &mut Config, share: f32) {
        self.slow = if share > 0.85 { self.slow + 1 } else { 0 };
        let light = self.is_light(cfg);
        if self.slow >= 2 {
            self.slow = 0;
            if cfg.strong {
                cfg.strong = false;
            } else if let Some(size) = lighter(cfg) {
                cfg.size = size;
            } else if cfg.finds_music() && !cfg.remove_singing {
                cfg.more_sounds = false;
            } else {
                return;
            }
            if !light {
                eprintln!("The computer is busy: using a lighter setting for a while.");
            }
            self.since = Instant::now();
        } else if light && share < 0.5 && self.since.elapsed() >= self.retry {
            (cfg.size, cfg.more_sounds, cfg.strong) = (self.wanted.size, self.wanted.more_sounds, self.wanted.strong);
            // If it is still too much, wait longer the next time.
            self.retry = (self.retry * 2).min(Duration::from_secs(600));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_computer_gets_lighter_settings_and_recovers() {
        let mut cfg = Config { more_sounds: true, ..Config::live() };
        let mut l = Load::new(cfg);
        l.after_step(&mut cfg, 0.9);
        l.after_step(&mut cfg, 0.4);
        l.after_step(&mut cfg, 0.9);
        assert_eq!((cfg.size, cfg.more_sounds), (Size::Full, true), "one slow step is no reason");
        l.after_step(&mut cfg, 0.9);
        assert_eq!((cfg.size, cfg.more_sounds), (Size::Small, true));
        l.after_step(&mut cfg, 1.1);
        l.after_step(&mut cfg, 1.1);
        assert_eq!((cfg.size, cfg.more_sounds), (Size::Small, false));
        l.after_step(&mut cfg, 0.2);
        assert!(!cfg.more_sounds, "not back before the wait is over");
        l.retry = Duration::ZERO;
        l.after_step(&mut cfg, 0.2);
        assert_eq!((cfg.size, cfg.more_sounds), (Size::Full, true));
        let mut cfg = Config::live();
        let mut l = Load::new(cfg);
        for size in [Size::Middle, Size::Small, Size::Small] {
            (0..2).for_each(|_| l.after_step(&mut cfg, 0.9));
            assert_eq!(cfg.size, size);
        }
    }

    #[test]
    fn busy_graphics_chip_gets_replaced() {
        let mut cfg = Config { voices_only: true, strong: true, ..Config::live() };
        let mut l = Load::new(cfg);
        (0..2).for_each(|_| l.after_step(&mut cfg, 1.5));
        assert_eq!((cfg.strong, cfg.size), (false, Size::Full));
        l.retry = Duration::ZERO;
        l.after_step(&mut cfg, 0.2);
        assert!(cfg.strong);
    }

    #[test]
    fn plan_respects_the_wanted_delay_when_it_can() {
        let c = Config::default();
        let p = plan(&c, 1.0, 0.1);
        assert!((p.delay as f32 / RATE as f32 - 1.0).abs() < 0.01, "{p:?}");
        assert!(p.step >= (0.1 / 0.7 * RATE as f32) as usize);
        // A slow computer gets a longer delay instead of dropouts.
        let p = plan(&c, 0.3, 0.7);
        assert!(p.step as f32 / RATE as f32 > 0.99 && p.delay > 2 * RATE, "{p:?}");
    }

    #[test]
    fn steps_suit_the_delay_and_the_computer() {
        let c = Config::default();
        let all = c.good_steps();
        // Every step costs this much, and every second of sound a tenth of that.
        let get = |want, step| choose(&c, want, false, Cost { step, sample: step / 10.0 / RATE as f32 });
        // As much time as there is goes into longer steps, which cost less.
        let ((p, _), (q, _)) = (get(Some(1.0), 0.08), get(Some(1.4), 0.08));
        assert!(p.step < q.step && fits(&p, 1.0) && fits(&q, 1.4), "{p:?} {q:?}");
        assert_eq!(get(Some(5.0), 0.08).0.step, *all.last().unwrap());
        // On its own: short, but not at the cost of a busy computer.
        let quick = get(None, 0.02).0;
        assert_eq!(quick.step, all[1]);
        assert_eq!(choose(&c, None, true, Cost { step: 0.02, sample: 0.0 }).0.step, all[0]);
        // A spare saves time, but no more than it lasts.
        for (cost, saved) in [(0.05, 0.0375), (0.4, 0.1)] {
            let buffer = |spare| {
                let p = choose(&c, Some(1.5), spare, Cost { step: cost, sample: 0.0 }).0;
                (p.buffer - p.step) as f32 / RATE as f32
            };
            assert!((buffer(false) - buffer(true) - saved).abs() < 1e-3, "{cost}");
        }
        let (p, cost) = get(None, 0.15);
        assert!(p.step > quick.step && p.delay < RATE && share(&p, cost) <= EASY, "{p:?} {cost}");
        // Whoever asks for the shortest delay does not get a longer one than that.
        for cost in [0.02, 0.05, 0.08, 0.12, 0.2, 0.4, 9.0] {
            let (half, own) = (get(Some(0.5), cost).0, get(None, cost).0);
            assert!(half.delay <= own.delay || fits(&half, 0.5), "{cost}: {half:?} {own:?}");
        }
        // A slow computer gets a longer delay instead of dropouts.
        let (p, cost) = get(Some(1.0), 0.4);
        assert!(p.delay > RATE && share(&p, cost) <= 0.7, "{p:?} {cost}");
        // Too slow altogether.
        assert_eq!(get(Some(1.0), 9.0).0.step, *all.last().unwrap());
        assert_eq!(get(None, 9.0).0.step, *all.last().unwrap());
    }

    #[test]
    fn noise_does_not_make_long_steps_free() {
        let c = Cost::from((10_000, 0.2), (30_000, 0.1));
        assert_eq!((c.of(10_000), c.of(90_000)), (0.2, 0.2));
        let c = Cost::from((10_000, 0.1), (30_000, 0.2));
        assert!((c.of(50_000) - 0.3).abs() < 1e-4);
    }
}
