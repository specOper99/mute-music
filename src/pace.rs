//! Chooses step size and buffering for live use on this computer.

use crate::Engine;
use mute_music::stream::{Config, Frame, Remover, RATE};
use mute_music::voice::Size;
use std::time::Instant;

/// Allowance for pipes and the sound system's own buffers.
const IO_MARGIN: f32 = 0.06;

/// How much longer than measured a step may take before the sound breaks.
const RESERVE: f32 = 2.0;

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
    let n = |s: f32| (s * RATE as f32) as usize;
    let buffer = n(step + cost * RESERVE + IO_MARGIN);
    Plan { step: n(step), buffer, delay: buffer + cfg.delay() }
}

/// Picks the best live settings that this computer can run within a total delay
/// of `want` seconds: the full voice network or the small one, the music network
/// with 4 s of the past or 3 s, and as the last resort the lightest way to keep
/// all sounds. Also returns the time one step takes, in seconds.
pub fn tune(engine: &Engine, cfg: Config, want: f32, fixed: bool) -> (Config, Plan, f32) {
    let mut sizes = vec![cfg.size];
    if cfg.size == Size::Full && !cfg.remove_singing {
        sizes.push(Size::Small);
    }
    let mut windows = vec![cfg.window];
    if !fixed && cfg.finds_music() {
        windows.push(Config::live_light().window);
    }
    let mut all: Vec<Config> = sizes.iter().flat_map(|&size| windows.iter().map(move |&window| Config { size, window, ..cfg })).collect();
    if cfg.finds_music() && !cfg.remove_singing {
        all.push(Config { size: Size::Small, more_sounds: false, ..cfg });
    }
    let mut best = None;
    for cfg in all {
        let (p, cost) = fit(engine, &cfg, want);
        if p.delay as f32 <= want * 1.05 * RATE as f32 {
            return (cfg, p, cost);
        }
        if best.as_ref().is_none_or(|(_, b, _): &(Config, Plan, f32)| p.delay < b.delay) {
            best = Some((cfg, p, cost));
        }
    }
    // Nothing fits: take the closest, measured properly.
    let (cfg, ..) = best.unwrap();
    let cost = measure(&mut engine.remover(cfg), cfg.max_step().min(RATE), 3);
    (cfg, plan(&cfg, want, cost), cost)
}

fn fit(engine: &Engine, cfg: &Config, want: f32) -> (Plan, f32) {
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

/// Times `tries` steps of `n` samples of noise; the slowest one counts.
fn measure(r: &mut Remover, n: usize, tries: usize) -> f32 {
    let mut s = 1u32;
    let noise: Vec<Frame> = (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            [(s >> 16) as f32 / 65536.0 - 0.5; 2]
        })
        .collect();
    let mut out = vec![];
    r.step(&noise, &mut out);
    let time = |_| {
        out.clear();
        let t = Instant::now();
        r.step(&noise, &mut out);
        t.elapsed().as_secs_f32()
    };
    (0..tries).map(time).fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
