//! `mute-music get`: brings what is not part of the program, so that nobody has to
//! do it by hand: the strong model, ffmpeg, and newer versions of the program. The
//! app runs this too, as a second process, and shows how far it is.

use crate::convert::convert;
use crate::fetch::{get, get_exactly, helper, leads_to, stop};
use crate::unpack::gunzip;
use crate::{fetch, once, opts::Opts, Res};
use mute_music::strong;
use std::fs;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The strong model, as its author published it: always this same file.
const MODEL: &str = "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/ac9b0614ab3cd7f77219e18ba494dfd93956c348/MelBandRoformer.ckpt";
const MODEL_SIZE: u64 = 913_106_900;
const MODEL_SHA: &str = "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e";
/// What must come out of it.
const STRONG_SHA: &str = "5484ea4a460adc3a78813683671238c9ec16b4fd6c1d2476fddbd1bf4d9aa7a4";

/// ffmpeg and ffprobe 6.1.1, ready to run.
const FFMPEG: &str = "https://github.com/eugeneware/ffmpeg-static/releases/download/b6.1.1/";
type Packed = (&'static str, u64, &'static str);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const TOOLS: [Packed; 2] = [
    ("linux-x64", 29_354_986, "bfe8a8fc511530457b528c48d77b5737527b504a3797a9bc4866aeca69c2dffa"),
    ("linux-x64", 29_276_839, "25d9b6ccb05e3d9de9e04e31e2506d8dd7f9f0418981965ac6df12e8d3afd067"),
];
#[cfg(all(target_os = "linux", not(target_arch = "x86_64")))]
const TOOLS: [Packed; 2] = [
    ("linux-arm64", 25_568_691, "754a678672298bc68156adff58aa7385a592c2b30b1d0ae8750c45c915c4bac0"),
    ("linux-arm64", 25_493_573, "2ab6aba60ee84412dff9188720703376cb4e7aaf7e0b5e43aa8249f2acae5bf8"),
];
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
const TOOLS: [Packed; 2] = [
    ("darwin-x64", 25_296_431, "929b375c1182d956c51f7ac25e0b2b0411fb01f6f407aa15c9758efeb4242106"),
    ("darwin-x64", 25_239_438, "d4da574d6e2e197bd259b47d69cf262df9e312af24ad960444f6d806d3d4c186"),
];
#[cfg(all(target_os = "macos", not(target_arch = "x86_64")))]
const TOOLS: [Packed; 2] = [
    ("darwin-arm64", 19_246_198, "8923876afa8db5585022d7860ec7e589af192f441c56793971276d450ed3bbfa"),
    ("darwin-arm64", 19_207_077, "d986a8ec7b030899fe66a8a288ed809a3543338705a3ce178cfb85869c5d80be"),
];
// Windows on ARM runs it too.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const TOOLS: [Packed; 2] = [
    ("win32-x64", 29_581_307, "8883a3dffbd0a16cf4ef95206ea05283f78908dbfb118f73c83f4951dcc06d77"),
    ("win32-x64", 29_521_644, "f309e6223ad89d2fe54bccd420a7709b66fd27540674e92309578ed491a43c8d"),
];

const HOME: &str = "https://github.com/specOper99/mute-music/releases";

/// The name of this system in the names of the published files.
const SYSTEM: &str = if cfg!(target_os = "macos") {
    "macos.tar.gz"
} else if cfg!(windows) {
    if cfg!(target_arch = "aarch64") { "windows-arm64.zip" } else { "windows-x64.zip" }
} else if cfg!(target_arch = "aarch64") {
    "linux-arm64.tar.gz"
} else {
    "linux-x64.tar.gz"
};

/// Millions of bytes to download for the strong model and for ffmpeg.
pub fn sizes() -> [u64; 2] {
    [MODEL_SIZE / 1_000_000, (TOOLS[0].1 + TOOLS[1].1) / 1_000_000]
}

/// The folder for what does not come with the program.
fn folder() -> PathBuf {
    strong::default_file().parent().map(Path::to_path_buf).unwrap_or_default()
}

/// Where our own copy of `ffmpeg` or `ffprobe` is, or belongs.
pub fn tool(name: &str) -> PathBuf {
    folder().join("tools").join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

/// Held while the program is replaced.
static EXCHANGE: Mutex<()> = Mutex::new(());

/// Removes what was downloaded for something that is not wanted any more.
fn forget() {
    let parts = [folder(), folder().join("tools")].map(|d| fs::read_dir(d).into_iter().flatten().flatten());
    for f in parts.into_iter().flatten().map(|f| f.path()).filter(|f| f.extension().is_some_and(|e| e == "part")) {
        remove(&f);
    }
}

/// Says how far the work is: to the app in lines of their own, to people in one line
/// that changes.
struct Say {
    app: bool,
    last: (String, u64),
}

impl Say {
    fn step(&mut self, name: &str, done: u64, total: u64) {
        let part = (done * 100).checked_div(total).unwrap_or(0).min(100);
        if self.last == (name.into(), part) {
            return;
        }
        let new = self.last.0 != name;
        self.last = (name.into(), part);
        let mut out = std::io::stdout();
        // If nobody reads it any more, the work ends in another way.
        let _ = if self.app {
            writeln!(out, "Step {name} {done} {total}")
        } else {
            let words = match name {
                "fetch" => "Downloading",
                "check" => "Checking what arrived",
                "make" => "Making the model's file",
                "drivers" => "Installing the driver for the graphics chip",
                _ => "Setting it up",
            };
            let part = if total > 0 { format!(" {part} %") } else { String::new() };
            if out.is_terminal() {
                write!(out, "{}\r\x1b[K{words}{part}", if new { "\n" } else { "" }).and_then(|_| out.flush())
            } else if new {
                writeln!(out, "{words}")
            } else {
                Ok(())
            }
        };
    }
}

pub fn run(o: &Opts) -> Res<()> {
    if o.tied {
        // The app closes this when it ends, and says something first if the work is
        // not wanted any more.
        std::thread::spawn(|| {
            let mut b = [0];
            let unwanted = std::io::stdin().read(&mut b).is_ok_and(|n| n > 0);
            // Never in the middle of putting a new version in place.
            let _whole = EXCHANGE.lock();
            stop();
            if unwanted {
                forget();
            }
            std::process::exit(3)
        });
    }
    fs::create_dir_all(folder())?;
    let _only = once::lock(&folder().join("get.lock")).ok_or("something is being set up already; wait for it")?;
    let mut say = Say { app: o.report, last: Default::default() };
    let done = match o.args.first().map(String::as_str) {
        Some("strong") => get_strong(&mut say)?,
        Some("files") => get_tools(&mut say)?,
        Some("update") => update(&mut say)?,
        _ => return Err("say what to get: strong (the strong model), files (ffmpeg, to clean files) or update".into()),
    };
    if !o.report {
        println!("{}{done}", if std::io::stdout().is_terminal() { "\n" } else { "" });
    }
    Ok(())
}

// ----------------------------------------------------------- the strong model

fn get_strong(say: &mut Say) -> Res<String> {
    let to = strong::default_file();
    if to.exists() {
        return Ok("The strong model is already here.".into());
    }
    // Nobody should download that much for nothing.
    let chip = strong::chip().or_else(|e| if drivers(say)? { strong::chip() } else { Err(e) });
    let hint = if cfg!(target_os = "macos") {
        ". It does not work on Macs yet"
    } else {
        ". If the graphics chip is not too old, the newest driver from its maker may help"
    };
    let chip = chip.map_err(|e| format!("the strong model cannot run on this computer: {e}{hint}"))?;
    let (raw, part) = (folder().join("MelBandRoformer.ckpt.part"), to.with_extension("part"));
    get_exactly(MODEL, &raw, MODEL_SIZE, MODEL_SHA, |step, n| say.step(step, n, if step == "fetch" { MODEL_SIZE } else { 0 }))?;
    let made = convert(&raw, &part, |n, total| say.step("make", n, total)).and_then(|_| Ok(fetch::sha256(fs::File::open(&part)?)?));
    if !matches!(&made, Ok(sha) if sha == STRONG_SHA) {
        let _ = fs::remove_file(&part);
        return Err(made.err().unwrap_or("the model's file did not come out as it should".into()));
    }
    fs::rename(&part, &to)?;
    let _ = fs::remove_file(&raw);
    Ok(format!("The strong model is ready. It will run on {chip}."))
}

/// Installs what makes graphics chips compute on Linux, if it is missing. The system
/// asks for the password itself. False if there is nothing to install.
#[cfg(target_os = "linux")]
fn drivers(say: &mut Say) -> Result<bool, String> {
    let some = |d: &str| fs::read_dir(d).is_ok_and(|mut d| d.next().is_some());
    if strong::has_driver() && ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d"].into_iter().any(some) {
        return Ok(false);
    }
    let ways: [&[&str]; 4] = [
        &["apt-get", "install", "-y", "libvulkan1", "mesa-vulkan-drivers"],
        &["dnf", "install", "-y", "vulkan-loader", "mesa-vulkan-drivers"],
        &["pacman", "-S", "--noconfirm", "--needed", "vulkan-icd-loader", "vulkan-radeon", "vulkan-intel"],
        &["zypper", "--non-interactive", "install", "libvulkan1", "libvulkan_radeon", "libvulkan_intel"],
    ];
    let Some(way) = ways.into_iter().find(|w| in_path(w[0]).is_some()) else { return Ok(false) };
    say.step("drivers", 0, 0);
    let o = helper("pkexec").args(way).output();
    match o {
        Ok(o) if o.status.success() => Ok(true),
        Ok(o) if matches!(o.status.code(), Some(126 | 127)) => Err("its driver is missing, and the permission to install it was not given".into()),
        Ok(o) => Err(format!("its driver could not be installed: {}", String::from_utf8_lossy(&o.stderr).trim().lines().last().unwrap_or("no reason given"))),
        Err(_) => Err(format!("its driver is missing. Install it with: sudo {}", way.join(" "))),
    }
}

#[cfg(not(target_os = "linux"))]
fn drivers(_: &mut Say) -> Result<bool, String> {
    Ok(false)
}

/// Where the program `name` is, among those that can be started by name.
pub fn in_path(name: &str) -> Option<PathBuf> {
    let name = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(&name)).find(|p| p.is_file())
}

// --------------------------------------------------------------------- ffmpeg

fn get_tools(say: &mut Say) -> Res<String> {
    fs::create_dir_all(folder().join("tools"))?;
    let total = TOOLS[0].1 + TOOLS[1].1;
    let mut before = 0;
    for (name, (system, size, sha)) in ["ffmpeg", "ffprobe"].into_iter().zip(TOOLS) {
        let to = tool(name);
        if works(&to) {
            before += size;
            continue;
        }
        let packed = to.with_file_name(format!("{name}.gz.part"));
        get_exactly(&format!("{FFMPEG}{name}-{system}.gz"), &packed, size, sha, |step, n| match step {
            "fetch" => say.step(step, before + n, total),
            _ => say.step(step, 0, 0),
        })?;
        let raw = gunzip(&fs::read(&packed)?).ok_or("what arrived cannot be unpacked")?;
        let part = to.with_extension("part");
        fs::write(&part, raw)?;
        runnable(&part)?;
        fs::rename(&part, &to)?;
        let _ = fs::remove_file(&packed);
        if !works(&to) {
            let _ = fs::remove_file(&to);
            return Err(format!("{name} does not run on this computer. Install ffmpeg yourself, from https://ffmpeg.org/download.html").into());
        }
        before += size;
    }
    Ok("ffmpeg is ready: files can be cleaned now.".into())
}

fn works(at: &Path) -> bool {
    at.is_file() && quiet(at).arg("-version").output().is_ok_and(|o| o.status.success())
}

fn quiet(at: &Path) -> Command {
    let mut c = Command::new(at);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
    c.stdin(std::process::Stdio::null());
    c
}

fn runnable(_at: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    fs::set_permissions(_at, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
    Ok(())
}

// -------------------------------------------------------------- newer versions

/// The three numbers of a version.
fn numbers(v: &str) -> Option<[u32; 3]> {
    let all: Vec<u32> = v.split('.').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    all.try_into().ok()
}

/// The newest published version, if it is newer than this one.
pub fn newer() -> Res<Option<String>> {
    let to = leads_to(&format!("{HOME}/latest"))?;
    let v = to.rsplit("/v").next().unwrap_or("");
    let new = numbers(v).ok_or("the answer names no version")?;
    Ok((Some(new) > numbers(VERSION)).then(|| v.into()))
}

/// What has to be exchanged: the program, or on a Mac the app around it.
fn ourselves() -> Res<PathBuf> {
    let exe = crate::exe()?;
    if !cfg!(target_os = "macos") {
        return Ok(exe);
    }
    if exe.to_string_lossy().contains("/AppTranslocation/") {
        return Err("macOS runs this app from a place that cannot be changed. Move Mute Music to your Applications folder, open it there and try again".into());
    }
    exe.ancestors().nth(3).filter(|a| a.extension().is_some_and(|e| e == "app")).map(Path::to_path_buf)
        .ok_or("this program was not installed as an app, so update it the way you got it".into())
}

fn beside(at: &Path, end: &str) -> PathBuf {
    let mut name = at.file_name().unwrap_or_default().to_os_string();
    name.push(end);
    at.with_file_name(name)
}

fn remove(at: &Path) {
    let _ = if at.is_dir() { fs::remove_dir_all(at) } else { fs::remove_file(at) };
}

/// Removes what an update left behind: the version before, if it was still in use, or
/// a new one that did not get into its place.
pub fn tidy() {
    // Not while another process is at it.
    let _only = once::lock(&folder().join("get.lock"));
    if let (Ok(me), Some(_)) = (ourselves(), &_only) {
        remove(&beside(&me, ".old"));
        remove(&beside(&me, ".new"));
    }
}

fn update(say: &mut Say) -> Res<String> {
    let Some(v) = newer()? else { return Ok(format!("This is the newest version ({VERSION}).")) };
    let me = ourselves()?;
    // On the same disk as the program, so that the exchange is one quick step.
    let room = beside(&me, ".new");
    remove(&room);
    fs::create_dir(&room).map_err(|e| format!("the folder of the program cannot be changed ({e}). Get the new version from {HOME}/latest"))?;
    let done = exchange(say, &v, &me, &room);
    remove(&room);
    done?;
    Ok(format!("Mute Music is now version {v}. If the app is open, quit it and open it again."))
}

fn exchange(say: &mut Say, v: &str, me: &Path, room: &Path) -> Res<()> {
    let name = format!("mute-music-{SYSTEM}");
    let (sums, packed) = (room.join("sums"), room.join(&name));
    get(&format!("{HOME}/download/v{v}/SHA256SUMS"), &sums, |_| ())?;
    let sums = fs::read_to_string(sums)?;
    let sha = sums.lines().filter_map(|l| l.split_once("  ")).find(|(_, n)| *n == name).ok_or("the new version has no file for this system")?.0;
    // Its size is not known before; close enough to show how far it is.
    let about = if cfg!(target_os = "macos") { 58_000_000 } else { 29_000_000 };
    get(&format!("{HOME}/download/v{v}/{name}"), &packed, |n| say.step("fetch", n.min(about), about))?;
    say.step("check", 0, 0);
    if fetch::sha256(fs::File::open(&packed)?)? != sha {
        return Err("what arrived is not the expected file, so nothing was changed. Try again later".into());
    }
    say.step("swap", 0, 0);
    let o = helper("tar").arg("-xf").arg(&packed).arg("-C").arg(room).output().map_err(|e| format!("cannot unpack the new version ({e})"))?;
    if !o.status.success() {
        return Err(format!("cannot unpack the new version: {}", String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("no reason given")).into());
    }
    let new = room.join("mute-music").join(if cfg!(target_os = "macos") { "Mute Music.app" } else if cfg!(windows) { "mute-music.exe" } else { "mute-music" });
    // It must start here, and be what it says.
    let program = if cfg!(target_os = "macos") { new.join("Contents/MacOS/mute-music") } else { new.clone() };
    let says = quiet(&program).arg("version").output().map_err(|e| format!("the new version does not start here ({e}), so nothing was changed"))?;
    if String::from_utf8_lossy(&says.stdout).trim() != format!("mute-music {v}") {
        return Err("the new version does not work here, so nothing was changed".into());
    }
    let _whole = EXCHANGE.lock();
    if cfg!(target_os = "linux") {
        return Ok(fs::rename(&new, me)?);
    }
    // Here a program that runs can be moved, but not replaced.
    let old = beside(me, ".old");
    remove(&old);
    fs::rename(me, &old)?;
    if let Err(e) = fs::rename(&new, me) {
        fs::rename(&old, me)?;
        return Err(e.into());
    }
    remove(&old);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_are_compared_as_numbers() {
        assert!(numbers("0.10.0") > numbers("0.9.9") && numbers("1.0.0") > numbers("0.99.0"));
        assert!(numbers(VERSION).is_some());
        for v in ["", "1", "1.2", "1.2.x", "1.2.3.4", "../1.2.3"] {
            assert!(numbers(v).is_none(), "{v}");
        }
    }

    /// Needs the author's file in `MODEL`; the result must be the same as that of
    /// tools/export_strong.py.
    #[test]
    #[ignore]
    fn converts_the_strong_model() {
        let from = std::env::var_os("MODEL").unwrap();
        let to = std::env::temp_dir().join(format!("mute-music-strong-{}", std::process::id()));
        convert(Path::new(&from), &to, |_, _| ()).unwrap();
        let sha = fetch::sha256(fs::File::open(&to).unwrap()).unwrap();
        fs::remove_file(to).unwrap();
        assert_eq!(sha, STRONG_SHA);
    }
}
