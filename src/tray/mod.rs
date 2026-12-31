//! The icon in the taskbar, with its menu. Each system has its own way of showing
//! them; what they show is decided here. `run` returns only if there is no way.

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
pub fn run(_: std::sync::Arc<App>) {}

use crate::app::{App, Settings, Setup, State, LIVE};
use std::time::Duration;

/// What the picture of the icon says.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mark {
    Off,
    On,
    /// Getting ready, or waiting for something.
    Busy,
    Bad,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Kind {
    /// Between two groups.
    Line,
    /// Only to be read.
    Note,
    Act,
    Check(bool),
    /// One of several choices.
    Pick(bool),
    Sub(Vec<Item>),
}

#[derive(Clone, PartialEq, Debug)]
pub struct Item {
    pub id: u32,
    pub label: String,
    pub kind: Kind,
    /// Whether it can be chosen now.
    pub usable: bool,
}

/// The icon and its menu as things are now.
#[derive(Clone, PartialEq, Debug)]
pub struct Look {
    pub mark: Mark,
    /// What is happening, and the numbers to it, if any.
    pub title: String,
    pub detail: String,
    pub menu: Vec<Item>,
}

impl Look {
    /// What the icon says when the pointer rests on it, below its name.
    pub fn tip(&self) -> String {
        format!("{}\n{}", self.title, self.detail).trim_end().into()
    }
}

const OPEN: u32 = 1;
const TOGGLE: u32 = 2;
pub const QUIT: u32 = 4;
const LOGIN: u32 = 5;
const UPDATE: u32 = 6;
const STRONG: u32 = 33;

type Words = [&'static str; 2];

/// The first number, the name of the setting, its label in English and Arabic, and
/// the same for each value.
type Choice = (u32, &'static str, Words, &'static [(&'static str, Words)]);

const CHOICES: [Choice; 3] = [
    (30, "quality", ["Quality", "الجودة"], &[
        ("small", ["Light, for slower computers", "خفيفة، للأجهزة الأبطأ"]),
        ("normal", ["Normal", "عادية"]),
        ("strong", ["Strong, clearest voices", "قوية، أوضح الأصوات البشرية"]),
    ]),
    (40, "sounds", ["What to keep", "ما الذي يبقى"], &[
        ("all", ["Voices and sounds", "الأصوات كلها"]),
        ("voices", ["Voices only", "البشرية فقط"]),
        ("more", ["More sounds", "أصوات أكثر"]),
        ("nosinging", ["No singing", "بلا غناء"]),
    ]),
    (50, "delay", ["Delay", "التأخير"], &[
        ("auto", ["Automatic", "تلقائي"]),
        ("0.3", ["Quickest", "الأسرع"]),
        ("0.5", ["Half a second", "نصف ثانية"]),
        ("1", ["1 second", "ثانية واحدة"]),
        ("2", ["2 seconds", "ثانيتان"]),
        ("4", ["4 seconds", "أربع ثوانٍ"]),
    ]),
];

/// What is happening, in one line.
fn headline(state: &State, plays: bool) -> (Mark, Words) {
    match state {
        _ if !LIVE => (Mark::On, ["Mute Music", "كتم الموسيقى"]),
        State::Off => (Mark::Off, ["Off: everything plays as usual", "متوقف: كل شيء يعمل كالمعتاد"]),
        State::Starting => (Mark::Busy, ["Getting ready…", "جارٍ التحضير…"]),
        State::Waiting(t) if t.starts_with("Waiting") => (Mark::Busy, ["Waiting for your permission", "بانتظار إذنك"]),
        State::Waiting(_) => (Mark::Busy, ["Ready: waiting for sound", "جاهز: بانتظار الصوت"]),
        State::On(_) if plays => (Mark::On, ["On: music is being removed", "يعمل: تُزال الموسيقى الآن"]),
        State::On(_) => (Mark::On, ["On: nothing is playing", "يعمل: لا صوت الآن"]),
        State::Failed(_) => (Mark::Bad, ["That did not work", "لم ينجح ذلك"]),
    }
}

pub fn look(app: &App) -> Look {
    let (s, state) = app.now();
    let (now, file) = {
        let w = app.watch();
        (w.now().cloned(), w.file().cloned())
    };
    let ar = app.arabic() as usize;
    let (mark, title) = headline(&state, now.is_some());
    let detail = match (&state, now) {
        // In steps of five, so that the menu does not flicker.
        (State::On(_), Some(n)) => {
            let load = (n.load * 20.0).round() * 5.0;
            if ar == 1 { format!("متأخر {:.1} ث، الحمل {load:.0}%", n.delay) } else { format!("{:.1} s late, load {load:.0} %", n.delay) }
        }
        (State::Failed(why), _) => why.chars().take(90).collect(),
        _ => String::new(),
    };
    let file = file.map(|(name, part)| {
        let mut short: String = name.chars().take(32).collect();
        if short.len() < name.len() {
            short.push('…');
        }
        let part = (part * 100.0).floor();
        if ar == 1 { format!("تنقية {short}: {part:.0}%") } else { format!("Cleaning {short}: {part:.0} %") }
    });
    Look { mark, title: title[ar].into(), menu: menu(&s, title[ar], &detail, file, app.starts_at_login(), strong_exists(), &app.setup(), &app.newer(), ar), detail }
}

/// What is being set up, in one line.
fn setting_up(s: &Setup, ar: usize) -> Option<String> {
    let what = match s.what.as_str() {
        "strong" => ["Setting up the strong model", "إعداد النموذج القوي"],
        "files" => ["Setting up files", "إعداد تنقية الملفات"],
        "update" => ["Updating", "جارٍ التحديث"],
        _ => return None,
    }[ar];
    s.busy.then(|| match s.part() {
        Some(p) => format!("{what}: {:.0}{}", (p * 100.0).floor(), [" %", "%"][ar]),
        None => format!("{what}…"),
    })
}

fn strong_exists() -> bool {
    mute_music::strong::default_file().exists()
}

fn menu(s: &Settings, title: &str, detail: &str, file: Option<String>, login: bool, strong: bool, setup: &Setup, newer: &str, ar: usize) -> Vec<Item> {
    let item = |id, label: &str, kind| Item { id, label: label.into(), kind, usable: true };
    let note = |id, label: &str| Item { usable: false, ..item(id, label, Kind::Note) };
    let line = |id| item(id, "", Kind::Line);
    let mut m = vec![];
    if LIVE {
        m.push(note(10, title));
    }
    if !detail.is_empty() {
        m.push(note(11, detail));
    }
    m.extend(file.map(|f| note(12, &f)));
    m.extend(setting_up(setup, ar).map(|t| note(13, &t)));
    if !m.is_empty() {
        m.push(line(20));
    }
    m.push(item(OPEN, ["Open Mute Music", "افتح كتم الموسيقى"][ar], Kind::Act));
    if LIVE {
        m.push(item(TOGGLE, ["Remove music", "أزل الموسيقى"][ar], Kind::Check(s.on)));
        m.push(line(21));
        for (first, name, label, values) in CHOICES {
            let now = s.choice(name);
            let picks = values.iter().zip(first + 1..).map(|((value, label), id)| {
                let label = if id == STRONG && !strong { ["Strong, needs a download…", "قوية، تحتاج إلى تنزيل…"] } else { *label };
                item(id, label[ar], Kind::Pick(now == *value))
            });
            // The strong model knows voices only.
            let usable = name != "sounds" || s.choice("quality") != "strong";
            m.push(Item { usable, ..item(first, label[ar], Kind::Sub(picks.collect())) });
        }
    }
    m.push(line(22));
    if !newer.is_empty() {
        let label = [format!("Update to version {newer}"), format!("التحديث إلى الإصدار {newer}")];
        m.push(Item { usable: !setup.busy, ..item(UPDATE, &label[ar], Kind::Act) });
    }
    m.push(item(LOGIN, ["Start with the computer", "التشغيل مع بدء الحاسوب"][ar], Kind::Check(login)));
    m.push(item(QUIT, ["Quit", "إنهاء"][ar], Kind::Act));
    m
}

/// All lines of a menu, also those inside others.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn all(items: &[Item]) -> Vec<&Item> {
    items.iter().flat_map(|i| [vec![i], if let Kind::Sub(s) = &i.kind { all(s) } else { vec![] }].concat()).collect()
}

/// Does what the line of the menu with this number says.
pub fn act(app: &App, id: u32) {
    match id {
        OPEN => app.show(),
        TOGGLE => app.toggle(),
        QUIT => app.quit(),
        // Cleaned files that nobody saved yet would be lost; the window says so.
        UPDATE if app.watch().has_files() => app.show_at("#update"),
        UPDATE => app.get("update", false),
        // The window says what it needs and asks first.
        STRONG if !strong_exists() => app.show_at("#strong"),
        LOGIN => {
            if let Err(e) = app.start_at_login(!app.starts_at_login()) {
                eprintln!("mute-music: {e}");
            }
        }
        _ => {
            for (first, name, _, values) in CHOICES {
                if let Some((value, _)) = id.checked_sub(first + 1).and_then(|i| values.get(i as usize)) {
                    app.set(&format!("{name}={value}"));
                }
            }
        }
    }
}

/// Calls `changed` whenever the icon or its menu should look different, with how
/// they looked before, until it returns false.
#[cfg_attr(not(any(target_os = "linux", target_os = "macos", windows)), allow(dead_code))]
fn follow(app: &App, mut changed: impl FnMut(&Look, &Look) -> bool) {
    let (mut version, mut before) = (0, look(app));
    loop {
        // The numbers change without a new version.
        version = app.wait(version, Duration::from_secs(2));
        let now = look(app);
        if now != before && !changed(&before, &now) {
            return;
        }
        before = now;
    }
}

/// The icon as red, green, blue and opacity: green while music is removed, grey
/// otherwise, with a dot in the corner if something is to be said.
pub fn icon(size: usize, mark: Mark) -> Vec<[u8; 4]> {
    let ground = if mark == Mark::On { [15.0, 118.0, 110.0] } else { [110.0, 120.0, 117.0] };
    let dot = match mark {
        Mark::Busy => Some([245.0, 166.0, 35.0]),
        Mark::Bad => Some([214.0, 48.0, 36.0]),
        _ => None,
    };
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
            let from_dot = (x - 24.5).hypot(y - 24.5);
            let shade = match dot {
                Some(c) if from_dot <= 7.0 => Some(c),
                // A clear ring around the dot.
                Some(_) if from_dot <= 9.0 => None,
                _ if corner > 8.0 => None,
                _ if bars.iter().any(|&b| bar(x, y, b) <= 1.4) => Some([255.0; 3]),
                _ => Some(ground),
            };
            if let Some(c) = shade {
                (0..3).for_each(|k| color[k] += c[k]);
                full += 1.0;
            }
        }
        let c = color.map(|c| (c / full.max(1.0)) as u8);
        [c[0], c[1], c[2], (full * 255.0 / (FINE * FINE) as f32) as u8]
    };
    (0..size * size).map(|i| one(i % size, i / size)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_shows_what_is_chosen() {
        let s = Settings::default();
        for ar in 0..2 {
            let mut setup = Setup { what: "strong".into(), busy: true, ..Setup::default() };
            let m = menu(&s, "a", "b", Some("c".into()), false, false, &setup, "9.9.9", ar);
            let every = all(&m);
            let mut ids: Vec<_> = every.iter().map(|i| i.id).collect();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), every.len(), "numbers must differ");
            assert!(ids[0] > 0, "0 is the menu itself");
            assert!(every.iter().all(|i| i.kind == Kind::Line || !i.label.is_empty()));
            let picked: Vec<_> = every.iter().filter(|i| i.kind == Kind::Pick(true)).map(|i| i.id).collect();
            assert_eq!(picked, [32, 41, 51], "normal, all sounds, automatic");
            let find = |id| every.iter().find(|i| i.id == id).unwrap();
            assert!(find(STRONG).label.ends_with('…'), "the strong model is not there");
            assert!(find(UPDATE).label.contains("9.9.9") && !find(UPDATE).usable, "one thing at a time");
            assert_eq!(setting_up(&setup, ar).as_ref(), Some(&find(13).label));
            setup.busy = false;
            assert_eq!(setting_up(&setup, ar), None);
        }
        assert!(menu(&s, "a", "", None, false, true, &Setup::default(), "", 0).iter().all(|i| ![11, 12, 13, UPDATE].contains(&i.id)));
    }

    #[test]
    fn marks_look_different() {
        let all = [Mark::Off, Mark::On, Mark::Busy, Mark::Bad].map(|m| icon(22, m));
        for (i, a) in all.iter().enumerate() {
            assert_eq!(a.len(), 22 * 22);
            assert!(all[..i].iter().all(|b| a != b));
        }
    }
}
