//! Chooses step size and buffering for live use on this computer.

use crate::Engine;
use mute_music::stream::{Config, Frame, Remover, RATE};
use std::time::Instant;

/// Allowance for pipes and the sound system's own buffers.
const IO_MARGIN: f32 = 0.06;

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
    let fixed = cfg.delay() as f32 / RATE as f32 + IO_MARGIN + cost * 1.6;
    // A step may use at most 70 % of the time it covers.
    let step = (want - fixed).max(cost / 0.7).clamp(0.1, cfg.max_step() as f32 / RATE as f32);
    let n = |s: f32| (s * RATE as f32) as usize;
    let buffer = n(step + cost * 1.6 + IO_MARGIN);
    Plan { step: n(step), buffer, delay: buffer + cfg.delay() }
}

/// Picks live settings for this computer: the better 4 s window if a step
/// takes little enough time, otherwise the lighter 3 s one. Also returns the
/// time one step takes, in seconds.
pub fn tune(engine: &Engine, cfg: Config, fixed: bool) -> (Config, f32) {
    let cost = measure(&mut engine.remover(cfg));
    if fixed || cost < 0.25 {
        return (cfg, cost);
    }
    let cfg = Config { window: Config::live_light().window, ..cfg };
    (cfg, measure(&mut engine.remover(cfg)))
}

/// Times a few steps on noise; the slowest one counts.
fn measure(r: &mut Remover) -> f32 {
    let mut s = 1u32;
    let noise: Vec<Frame> = (0..RATE / 2)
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
    (0..4).map(time).fold(0.0, f32::max)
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
