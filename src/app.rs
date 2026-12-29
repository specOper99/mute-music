//! The app: it stays in the background, shows an icon in the taskbar, and opens
//! its window (the web page) when asked. Closing the window does not stop it.
//!
//! Live mode runs as a second process of this program, so that a problem there
//! can never take the app down with it.

use crate::opts::Opts;
use crate::{serve, tray, Res};
use mute_music::strong;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Whether live mode exists on this system.
pub const LIVE: bool = cfg!(any(target_os = "linux", target_os = "macos", windows));

/// What the user chose. Kept in a small text file.
#[derive(Clone, PartialEq, Debug)]
pub struct Settings {
    pub on: bool,
    /// `small`, `normal` or `strong`.
    quality: String,
    /// What to keep, in the words of the web page.
    sounds: String,
    /// Percentage of the music that stays.
    keep: u8,
    /// Seconds, or as short as is good.
    delay: Option<f32>,
    /// `en` or `ar`; empty means the language of the system.
    pub lang: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { on: false, quality: "normal".into(), sounds: "all".into(), keep: 0, delay: None, lang: String::new() }
    }
}

impl Settings {
    /// Takes over what `text` says, as `name=value` with `between` in between.
    /// Leaves out what makes no sense.
    fn read(&mut self, text: &str, between: char) {
        let one_of = |v: &str, all: &[&str]| all.contains(&v).then(|| v.to_string());
        for (k, v) in text.split(between).filter_map(|p| p.trim().split_once('=')) {
            match k {
                "on" => self.on = v == "1",
                "quality" => self.quality = one_of(v, &["small", "normal", "strong"]).unwrap_or(self.quality.clone()),
                "sounds" => self.sounds = one_of(v, &["all", "more", "voices", "nosinging"]).unwrap_or(self.sounds.clone()),
                "keep" => self.keep = v.parse().unwrap_or(self.keep).min(100),
                // Files of version 0.2 say 1 for the quickest choice there was.
                "delay" if v == "auto" || v == "1" && between == '\n' => self.delay = None,
                "delay" | "wait" => self.delay = v.parse().ok().filter(|d| (0.5..=5.0).contains(d)).or(self.delay),
                "lang" => self.lang = one_of(v, &["en", "ar"]).unwrap_or(self.lang.clone()),
                _ => {}
            }
        }
    }

    fn text(&self) -> String {
        format!("on={}\nquality={}\nsounds={}\nkeep={}\n{}={}\nlang={}\n", self.on as u8, self.quality, self.sounds, self.keep, if self.delay.is_some() { "wait" } else { "delay" }, self.late(), self.lang)
    }

    fn late(&self) -> String {
        self.delay.map_or("auto".into(), |d| d.to_string())
    }

    /// The options for live mode.
    fn args(&self) -> Vec<String> {
        let mut a: Vec<String> = ["live", "--delay", &self.late(), "--keep-music", &self.keep.to_string()].map(String::from).into();
        let mut add = |s: &str| a.push(s.into());
        match (self.quality.as_str(), self.sounds.as_str()) {
            // This model knows voices only.
            ("strong", _) => add("--strong"),
            (q, s) => {
                if q == "small" {
                    add("--small");
                }
                match s {
                    "more" => add("--more-sounds"),
                    "voices" => add("--voices-only"),
                    "nosinging" => add("--remove-singing"),
                    _ => {}
                }
            }
        }
        a
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum State {
    Off,
    Starting,
    /// Waits for the first sound, or for permission. With what live mode says.
    Waiting(String),
    /// With what live mode says about its delay and work.
    On(String),
    Failed(String),
}

struct Inner {
    settings: Settings,
    state: State,
    /// Goes up with every change, for those who wait for one.
    version: u64,
}

pub struct App {
    inner: Mutex<Inner>,
    changed: Condvar,
    work: Mutex<mpsc::Sender<Do>>,
    folder: PathBuf,
    pub url: String,
}

enum Do {
    Apply,
    Quit(mpsc::Sender<()>),
}

/// Whether the program was opened from the desktop, without a terminal.
pub fn double_clicked() -> bool {
    #[cfg(windows)]
    return own_console();
    #[cfg(not(windows))]
    std::env::current_exe().is_ok_and(|p| p.to_string_lossy().contains(".app/Contents/MacOS/"))
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetConsoleProcessList(list: *mut u32, len: u32) -> u32;
    fn FreeConsole() -> i32;
}

/// Whether the black window was opened only for this program.
#[cfg(windows)]
fn own_console() -> bool {
    let mut list = [0; 2];
    // SAFETY: the list has the length given.
    unsafe { GetConsoleProcessList(list.as_mut_ptr(), 2) == 1 }
}

fn home() -> PathBuf {
    ["HOME", "USERPROFILE"].iter().find_map(std::env::var_os).map(PathBuf::from).unwrap_or_default()
}

/// Where the settings are.
fn folder() -> PathBuf {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("XDG_CONFIG_HOME").or_else(|| var("APPDATA")).unwrap_or_else(|| home().join(".config")).join("mute-music")
}

/// Whether an app answers on this port, after asking it to open its window if
/// `show` is set.
fn ask_running(port: u16, show: bool) -> bool {
    let ask = || -> std::io::Result<bool> {
        let mut c = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_secs(2))?;
        c.set_read_timeout(Some(Duration::from_secs(5)))?;
        let what = if show { "POST /api/app/show" } else { "GET /api/app" };
        write!(c, "{what} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Mute-Music: 1\r\nContent-Length: 0\r\n\r\n")?;
        let mut b = [0; 2048];
        let n = c.read(&mut b)?;
        Ok(String::from_utf8_lossy(&b[..n]).contains("\"app\":true"))
    };
    ask().unwrap_or(false)
}

pub fn run(o: &Opts) -> Res<()> {
    let folder = folder();
    std::fs::create_dir_all(&folder)?;
    if o.install {
        return install();
    }
    // One app is enough: another start only opens its window.
    let note = folder.join("port");
    if let Some(port) = std::fs::read_to_string(&note).ok().and_then(|t| t.trim().parse().ok()) {
        if ask_running(port, !o.hidden) {
            println!("Mute Music is already running.");
            return Ok(());
        }
    }
    let listener = TcpListener::bind(("127.0.0.1", o.port)).or_else(|_| TcpListener::bind(("127.0.0.1", 0)))?;
    let port = listener.local_addr()?.port();
    std::fs::write(&note, port.to_string())?;

    let mut settings = Settings::default();
    settings.read(&std::fs::read_to_string(folder.join("settings")).unwrap_or_default(), '\n');
    settings.on &= LIVE;
    // In case the computer went off while live mode had turned programs down.
    #[cfg(windows)]
    std::thread::spawn(crate::live::repair);
    let (tx, rx) = mpsc::channel();
    let app = Arc::new(App {
        inner: Mutex::new(Inner { settings, state: State::Off, version: 0 }),
        changed: Condvar::new(),
        work: Mutex::new(tx),
        folder,
        url: format!("http://127.0.0.1:{port}/"),
    });
    let a = app.clone();
    std::thread::spawn(move || a.keep_live(rx));
    let (a, opts) = (app.clone(), o.clone());
    std::thread::spawn(move || {
        if let Err(e) = serve::serve(&opts, listener, Some(a)) {
            eprintln!("mute-music: {e}");
            std::process::exit(1);
        }
    });
    println!("Mute Music is running in the background: {}", app.url);
    #[cfg(windows)]
    if own_console() {
        // SAFETY: closes the black window; nothing is printed that matters.
        unsafe { FreeConsole() };
    }
    if !o.hidden {
        app.show();
    }
    tray::run(app.clone());
    // No icon here; the page still works.
    loop {
        std::thread::park();
    }
}

impl App {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap()
    }

    fn update(&self, change: impl FnOnce(&mut Inner)) {
        let mut i = self.lock();
        change(&mut i);
        i.version += 1;
        drop(i);
        self.changed.notify_all();
    }

    pub fn now(&self) -> (Settings, State) {
        let i = self.lock();
        (i.settings.clone(), i.state.clone())
    }

    /// Whether music is being removed right now.
    pub fn is_on(&self) -> bool {
        matches!(self.lock().state, State::On(_))
    }

    /// Waits until something is newer than `version` and returns what that is.
    pub fn wait(&self, version: u64) -> u64 {
        self.changed.wait_while(self.lock(), |i| i.version <= version).unwrap().version
    }

    /// Whether to speak Arabic.
    pub fn arabic(&self) -> bool {
        self.lang() == "ar"
    }

    /// The chosen language, else that of the system, else empty: the page then
    /// tells us the browser's.
    fn lang(&self) -> String {
        let chosen = self.lock().settings.lang.clone();
        let system = || ["LC_ALL", "LC_MESSAGES", "LANG"].iter().find_map(|n| std::env::var(n).ok().filter(|v| !v.is_empty()));
        if chosen.is_empty() { system().map_or(chosen, |l| if l.starts_with("ar") { "ar" } else { "en" }.into()) } else { chosen }
    }

    /// Changes settings, given as in the query of a web address.
    pub fn set(&self, query: &str) {
        let mut text = String::new();
        self.update(|i| {
            i.settings.read(query, '&');
            i.settings.on &= LIVE;
            text = i.settings.text();
        });
        let _ = std::fs::write(self.folder.join("settings"), text);
        let _ = self.work.lock().unwrap().send(Do::Apply);
    }

    pub fn toggle(&self) {
        let on = self.lock().settings.on;
        self.set(if on { "on=0" } else { "on=1" });
    }

    pub fn show(&self) {
        open_window(&self.url);
    }

    pub fn quit(&self) -> ! {
        let (tx, rx) = mpsc::channel();
        let _ = self.work.lock().unwrap().send(Do::Quit(tx));
        // Live mode puts the usual output back before it ends.
        let _ = rx.recv_timeout(Duration::from_secs(6));
        let _ = std::fs::remove_file(self.folder.join("port"));
        std::process::exit(0)
    }

    /// The state for the web page.
    pub fn json(&self) -> String {
        let (s, state) = self.now();
        let (state, note) = match &state {
            State::Off => ("off", ""),
            State::Starting => ("starting", ""),
            State::Waiting(t) => ("waiting", t.as_str()),
            State::On(t) => ("on", t.as_str()),
            State::Failed(t) => ("failed", t.as_str()),
        };
        format!(
            "{{\"app\":true,\"live\":{LIVE},\"shifts\":{},\"on\":{},\"state\":\"{state}\",\"note\":{},\"quality\":\"{}\",\"sounds\":\"{}\",\"keep\":{},\"delay\":\"{}\",\"lang\":\"{}\",\"strong\":{},\"login\":{}}}",
            // Only the device on Linux can tell players how late the sound is.
            cfg!(target_os = "linux"), s.on, serve::json(note), s.quality, s.sounds, s.keep, s.late(), self.lang(),
            strong::default_file().exists(), starts_at_login()
        )
    }

    /// Runs live mode while it is wanted. Always on the same thread: Linux ends the
    /// process when the thread that started it ends.
    fn keep_live(self: Arc<Self>, work: mpsc::Receiver<Do>) {
        let mut child: Option<(Child, Settings)> = None;
        let (mut failures, mut again) = (0, Instant::now());
        loop {
            match work.recv_timeout(Duration::from_millis(400)) {
                Ok(Do::Quit(done)) => {
                    stop(child.take());
                    let _ = done.send(());
                    return;
                }
                Ok(Do::Apply) => (failures, again) = (0, Instant::now()),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => return,
            }
            let wanted = self.lock().settings.clone();
            if child.as_ref().is_some_and(|(_, s)| !wanted.on || s.args() != wanted.args()) {
                stop(child.take());
            }
            if let Some((c, _)) = &mut child {
                if !matches!(c.try_wait(), Ok(None)) {
                    child = None;
                    failures += 1;
                    again = Instant::now() + Duration::from_secs(5);
                    self.update(|i| {
                        if !matches!(i.state, State::Failed(_)) {
                            i.state = State::Failed("Live mode stopped.".into());
                        }
                    });
                }
            }
            if !wanted.on {
                if self.lock().state != State::Off {
                    self.update(|i| i.state = State::Off);
                }
            } else if child.is_none() && failures < 5 && Instant::now() >= again {
                // Tries a few times: at login the sound system may not be ready.
                match self.start(&wanted) {
                    Ok(c) => child = Some((c, wanted)),
                    Err(e) => {
                        failures += 1;
                        again = Instant::now() + Duration::from_secs(5);
                        self.update(|i| i.state = State::Failed(e.to_string()));
                    }
                }
            }
        }
    }

    fn start(self: &Arc<Self>, s: &Settings) -> Res<Child> {
        self.update(|i| i.state = State::Starting);
        let mut c = Command::new(std::env::current_exe()?);
        c.args(s.args());
        if cfg!(target_os = "linux") {
            c.stdin(Stdio::null());
        } else {
            // Live mode ends when this end is closed, also if the app is killed.
            c.arg("--tied").stdin(Stdio::piped());
        }
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut c = spawn(&mut c)?;
        let outputs: [Box<dyn Read + Send>; 2] = [Box::new(c.stdout.take().unwrap()), Box::new(c.stderr.take().unwrap())];
        for from in outputs {
            let app = self.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(from).lines().map_while(Result::ok) {
                    if let Some(why) = line.strip_prefix("mute-music: ") {
                        app.update(|i| i.state = State::Failed(why.into()));
                    } else if line.starts_with("Delay ") {
                        app.update(|i| i.state = State::On(line));
                    } else if line.starts_with("Listening") || line.starts_with("Waiting") {
                        app.update(|i| i.state = State::Waiting(line));
                    }
                }
            });
        }
        Ok(c)
    }
}

#[cfg(target_os = "linux")]
fn spawn(c: &mut Command) -> Res<Child> {
    crate::live::spawn(c)
}

#[cfg(not(target_os = "linux"))]
fn spawn(c: &mut Command) -> Res<Child> {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(c, 0x0800_0000);
    Ok(c.spawn()?)
}

/// Asks live mode to end, and makes sure of it.
fn stop(child: Option<(Child, Settings)>) {
    let Some((mut c, _)) = child else { return };
    drop(c.stdin.take());
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        // SAFETY: the process has not been waited for, so its number is still its own.
        unsafe { kill(c.id() as i32, 15) };
    }
    for _ in 0..50 {
        if !matches!(c.try_wait(), Ok(None)) {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = c.kill();
    let _ = c.wait();
}

/// Opens the page in a window of its own if a browser can do that, else in the
/// usual browser.
fn open_window(url: &str) {
    let app = format!("--app={url}");
    let mut tries: Vec<Vec<&str>> = vec![];
    if cfg!(windows) {
        tries.push(vec!["cmd", "/c", "start", "", "msedge", &app]);
        tries.push(vec!["rundll32", "url.dll,FileProtocolHandler", url]);
    } else if cfg!(target_os = "macos") {
        for name in ["Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"] {
            if Path::new(&format!("/Applications/{name}.app")).exists() {
                tries.push(vec!["open", "-na", name, "--args", &app]);
            }
        }
        tries.push(vec!["open", url]);
    } else {
        for name in ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"] {
            tries.push(vec![name, &app, "--class=mute-music"]);
        }
        tries.push(vec!["xdg-open", url]);
    }
    for t in tries {
        let c = Command::new(t[0]).args(&t[1..]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
        if let Ok(mut c) = c {
            std::thread::spawn(move || c.wait());
            return;
        }
    }
    eprintln!("Open {url} in a browser.");
}

// ------------------------------------------------- starting with the computer

#[cfg(target_os = "linux")]
fn entry(hidden: bool) -> Res<String> {
    let exe = std::env::current_exe()?;
    // Signs with a meaning in these files.
    let exe = exe.to_string_lossy().replace('\\', "\\\\\\\\").replace('"', "\\\\\"").replace('$', "\\\\$").replace('`', "\\\\`").replace('%', "%%");
    Ok(format!(
        "[Desktop Entry]\nType=Application\nName=Mute Music\nName[ar]=كتم الموسيقى\nComment=Hear the words without the music\nComment[ar]=اسمع الكلام بلا موسيقى\nExec=\"{exe}\" app{}\nIcon=mute-music\nCategories=AudioVideo;Audio;\nStartupWMClass=mute-music\nTerminal=false\n",
        if hidden { " --hidden" } else { "" }
    ))
}

#[cfg(target_os = "linux")]
fn login_file() -> PathBuf {
    folder().with_file_name("autostart").join("mute-music.desktop")
}

#[cfg(target_os = "macos")]
fn login_file() -> PathBuf {
    home().join("Library/LaunchAgents/mute-music.app.plist")
}

#[cfg(windows)]
const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";

fn starts_at_login() -> bool {
    #[cfg(windows)]
    return quiet("reg").args(["query", RUN_KEY, "/v", "MuteMusic"]).status().is_ok_and(|s| s.success());
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    return login_file().exists();
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    false
}

/// A helper program that opens no window of its own.
#[cfg(windows)]
fn quiet(name: &str) -> Command {
    use std::os::windows::process::CommandExt;
    let mut c = Command::new(name);
    c.creation_flags(0x0800_0000).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    c
}

/// Starts the app with the computer from now on, or no longer.
pub fn start_at_login(on: bool) -> Res<()> {
    #[cfg(windows)]
    {
        let run = format!("\"{}\" app --hidden", std::env::current_exe()?.display());
        let mut c = quiet("reg");
        if on {
            c.args(["add", RUN_KEY, "/v", "MuteMusic", "/t", "REG_SZ", "/d", &run, "/f"]);
        } else {
            c.args(["delete", RUN_KEY, "/v", "MuteMusic", "/f"]);
        }
        if !c.status()?.success() {
            return Err("Windows did not accept the change".into());
        }
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let file = login_file();
        if !on {
            return match std::fs::remove_file(file) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
                _ => Ok(()),
            };
        }
        std::fs::create_dir_all(file.parent().unwrap())?;
        #[cfg(target_os = "linux")]
        let text = entry(true)?;
        #[cfg(target_os = "macos")]
        let text = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\"><dict><key>Label</key><string>mute-music.app</string><key>RunAtLoad</key><true/><key>ProgramArguments</key><array><string>{}</string><string>app</string><string>--hidden</string></array></dict></plist>\n",
            std::env::current_exe()?.to_string_lossy().replace('&', "&amp;").replace('<', "&lt;")
        );
        std::fs::write(file, text)?;
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    if on {
        return Err("not possible on this system".into());
    }
    Ok(())
}

/// Puts the app into the menu of apps.
#[cfg(target_os = "linux")]
fn install() -> Res<()> {
    let data = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()).map_or_else(|| home().join(".local/share"), PathBuf::from);
    let (apps, icons) = (data.join("applications"), data.join("icons/hicolor/scalable/apps"));
    std::fs::create_dir_all(&apps)?;
    std::fs::create_dir_all(&icons)?;
    std::fs::write(icons.join("mute-music.svg"), include_str!("icon.svg"))?;
    std::fs::write(apps.join("mute-music.desktop"), entry(false)?)?;
    println!("Mute Music is now in your menu of apps.");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn install() -> Res<()> {
    Err("--install is only needed on Linux".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_and_ignore_nonsense() {
        let mut s = Settings::default();
        s.read("on=1&quality=strong&sounds=voices&keep=250&delay=99&lang=xx&evil=1", '&');
        assert_eq!(s, Settings { on: true, quality: "strong".into(), sounds: "voices".into(), keep: 100, ..Settings::default() });
        let mut t = Settings::default();
        t.read(&s.text(), '\n');
        assert_eq!(s, t);
        assert_eq!(s.args(), ["live", "--delay", "auto", "--keep-music", "100", "--strong"]);
        for (delay, kept) in [("1", Some(1.0)), ("0.5", Some(0.5)), ("auto", None)] {
            s.read(&format!("delay={delay}"), '&');
            t.read(&s.text(), '\n');
            assert_eq!((s.delay, t.delay), (kept, kept));
        }
        s.read("delay=2", '\n');
        assert_eq!(s.delay, Some(2.0));
        s.read("delay=1", '\n');
        assert_eq!(s.delay, None, "the quickest choice of version 0.2");
        s.read("quality=small&sounds=more", '&');
        assert_eq!(s.args()[5..], ["--small", "--more-sounds"]);
        for quality in ["small", "normal", "strong"] {
            for sounds in ["all", "more", "voices", "nosinging"] {
                s.read(&format!("quality={quality}&sounds={sounds}"), '&');
                assert!(Opts::parse(s.args().into_iter()).is_ok(), "{quality} {sounds}");
            }
        }
    }
}
