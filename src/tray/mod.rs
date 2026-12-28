//! The icon in the taskbar, with a small menu. Each system has its own way;
//! `run` returns only if there is none.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

#[cfg(target_os = "linux")]
pub use linux::run;
#[cfg(target_os = "macos")]
pub use macos::run;
#[cfg(windows)]
pub use windows::run;

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub fn run(_: std::sync::Arc<crate::app::App>) {}

/// The words of the menu: open, remove music, quit.
pub fn words(arabic: bool) -> [&'static str; 3] {
    if arabic { ["افتح كتم الموسيقى", "أزل الموسيقى", "إنهاء"] } else { ["Open Mute Music", "Remove music", "Quit"] }
}

/// What the icon says when the pointer rests on it.
pub fn status(arabic: bool, on: bool) -> &'static str {
    let all = match (crate::app::LIVE, on) {
        (false, _) => ["Mute Music", "كتم الموسيقى"],
        (_, true) => ["Mute Music: music is off", "كتم الموسيقى: الموسيقى مكتومة"],
        (_, false) => ["Mute Music: everything plays as usual", "كتم الموسيقى: كل شيء يعمل كالمعتاد"],
    };
    all[arabic as usize]
}

/// The icon as red, green, blue and opacity: green while music is removed, grey
/// otherwise.
pub fn icon(size: usize, on: bool) -> Vec<[u8; 4]> {
    let ground = if on { [15.0, 118.0, 110.0] } else { [110.0, 120.0, 117.0] };
    // Distance from the line between two heights at x, in units of a 32 x 32 icon.
    let bar = |x: f32, y: f32, (bx, top, end): (f32, f32, f32)| (x - bx).hypot(y - y.clamp(top, end));
    let bars = [(8.0, 13.0, 19.0), (13.0, 9.0, 23.0), (18.0, 12.0, 20.0), (23.0, 14.0, 18.0)];
    const FINE: usize = 4;
    let one = |px: usize, py: usize| {
        let (mut color, mut full) = ([0.0f32; 3], 0.0f32);
        for i in 0..FINE * FINE {
            let at = |p: usize, i: usize| (p as f32 + (i as f32 + 0.5) / FINE as f32) * 32.0 / size as f32;
            let (x, y) = (at(px, i % FINE), at(py, i / FINE));
            let corner = (x - x.clamp(8.0, 24.0)).hypot(y - y.clamp(8.0, 24.0));
            if corner <= 8.0 {
                let white = bars.iter().any(|&b| bar(x, y, b) <= 1.4);
                (0..3).for_each(|c| color[c] += if white { 255.0 } else { ground[c] });
                full += 1.0;
            }
        }
        let c = color.map(|c| (c / full.max(1.0)) as u8);
        [c[0], c[1], c[2], (full * 255.0 / (FINE * FINE) as f32) as u8]
    };
    (0..size * size).map(|i| one(i % size, i / size)).collect()
}
