//! Live mode for Linux: a "No Music" output device for the whole system.
//!
//!   any app -> "No Music" -> this program -> the real speakers
//!
//! It uses PipeWire's own tools, so nothing has to be installed or left
//! behind. The visible device is a PipeWire filter whose only job is to tell
//! players how long the processing takes, so they delay the picture to match.

use crate::pace::tune;
use crate::{opts::Opts, to_bytes, to_frames, Engine, Res};
use mute_music::stream::{Config, Frame, RATE};
use mute_music::voice::Size;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const NAME: &str = "mute-music";
const TITLE: &str = "No Music";

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn signal(sig: i32, handler: usize) -> usize;
    fn prctl(op: i32, a: usize, b: usize, c: usize, d: usize) -> i32;
}

extern "C" fn on_signal(_: i32) {
    STOP.store(true, Relaxed);
}

/// Starts a helper that is stopped by the system if this program dies.
fn spawn(cmd: &mut Command) -> Res<Child> {
    // SAFETY: prctl(PR_SET_PDEATHSIG, SIGTERM) is safe to call after fork.
    unsafe {
        cmd.pre_exec(|| {
            prctl(1, 15, 0, 0, 0);
            Ok(())
        });
    }
    let name = cmd.get_program().to_string_lossy().into_owned();
    cmd.spawn().map_err(|e| format!("cannot start '{name}' ({e}). Live mode needs PipeWire and its tools").into())
}

struct Children(Vec<Child>);

impl Drop for Children {
    fn drop(&mut self) {
        for c in &mut self.0 {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn output_of(cmd: &str, args: &[&str]) -> Res<String> {
    let o = Command::new(cmd).args(args).stderr(Stdio::null()).output();
    let o = o.map_err(|e| format!("cannot run '{cmd}' ({e}). Live mode needs PipeWire and its tools"))?;
    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
}

/// Reads a device name such as `{"name":"alsa_output..."}` from the metadata.
fn default_sink(key: &str) -> Res<Option<String>> {
    let text = output_of("pw-metadata", &["0", key])?;
    Ok(parse_name(&text, key))
}

fn parse_name(text: &str, key: &str) -> Option<String> {
    let line = text.lines().find(|l| l.contains(&format!("key:'{key}'")))?;
    let rest = &line[line.find("\"name\"")? + 6..];
    let rest = &rest[rest.find('"')? + 1..];
    Some(rest[..rest.find('"')?].to_string())
}

const CONFIGURED: &str = "default.configured.audio.sink";

/// Makes our device the default output and puts the old choice back on drop.
struct DefaultSink(Option<String>);

impl DefaultSink {
    fn take() -> Res<DefaultSink> {
        let old = default_sink(CONFIGURED)?.filter(|n| n != NAME);
        Self::set(NAME);
        Ok(DefaultSink(old))
    }

    fn set(name: &str) {
        let v = format!("{{ \"name\": \"{name}\" }}");
        let _ = output_of("pw-metadata", &["0", CONFIGURED, &v, "Spa:String:JSON"]);
    }
}

impl Drop for DefaultSink {
    fn drop(&mut self) {
        // If the user picked another device meanwhile, leave that alone.
        if !matches!(default_sink(CONFIGURED), Ok(Some(n)) if n == NAME) {
            return;
        }
        match &self.0 {
            Some(n) => Self::set(n),
            None => {
                let _ = output_of("pw-metadata", &["-d", "0", CONFIGURED]);
            }
        }
    }
}

fn filter_config(delay: f32) -> String {
    format!(
        r#"context.properties = {{ log.level = 1 }}
context.spa-libs = {{ audio.convert.* = audioconvert/libspa-audioconvert support.* = support/libspa-support }}
context.modules = [
  {{ name = libpipewire-module-rt args = {{ nice.level = -11 }} flags = [ ifexists nofail ] }}
  {{ name = libpipewire-module-protocol-native }}
  {{ name = libpipewire-module-client-node }}
  {{ name = libpipewire-module-adapter }}
  {{ name = libpipewire-module-filter-chain args = {{
      node.description = "{TITLE}"
      media.name = "{TITLE}"
      filter.graph = {{ nodes = [ {{
        type = builtin name = announce label = delay
        config = {{ max-delay = 0.01 latency = {delay:.3} }}
        control = {{ "Delay (s)" = 0.0 }}
      }} ] }}
      audio.channels = 2
      audio.position = [ FL FR ]
      capture.props = {{ node.name = {NAME} media.class = Audio/Sink priority.session = 1 node.group = {NAME} node.link-group = {NAME} }}
      playback.props = {{ node.name = {NAME}.link target.object = {NAME}.in node.group = {NAME} node.dont-reconnect = true }}
  }} }}
]
"#
    )
}

struct Input {
    frames: Vec<Frame>,
    /// Samples captured since the start; doubles as the clock of the speakers.
    total: u64,
    ended: bool,
}

pub fn run(o: &Opts) -> Res<()> {
    let speakers = match &o.output {
        Some(s) => s.clone(),
        None => default_sink("default.audio.sink")?
            .ok_or("no default output device found. Is PipeWire running?")?,
    };
    if speakers == NAME {
        return Err("live mode is already running (its device is the default output)".into());
    }
    let engine = Engine::new(o.threads);
    let mut cfg = o.cfg;
    if !o.fixed && o.delay >= 1.75 && cfg.remove_singing {
        // There is time to hear more of what follows, which improves quality.
        cfg.lookahead = Config::files().lookahead;
    }
    let (cfg, p, cost) = tune(&engine, cfg, o.delay, o.fixed);
    let mut r = engine.remover(cfg);
    let secs = |n: usize| n as f32 / RATE as f32;
    if cost > 1.8 {
        eprintln!("Warning: this computer is probably too slow for live use ({cost:.1} s per step).");
    }

    // SAFETY: the handler only stores to an atomic.
    unsafe {
        for sig in [1, 2, 15] {
            signal(sig, on_signal as *const () as usize);
        }
    }
    let raw = ["--raw", "--rate", "44100", "--channels", "2", "--format", "f32", "--latency", "20ms"];
    let mut kids = Children(vec![]);
    let mut player = spawn(
        Command::new("pw-cat")
            .arg("--playback")
            .args(raw)
            .args(["--target", &speakers, "--media-role", "Movie", "-P"])
            // The shared link group keeps this stream on the real speakers when
            // the default changes, and stops PipeWire from ever connecting it
            // to our own device, which would be a feedback loop.
            .arg(format!("{{ node.name = {NAME}.out node.group = {NAME} node.link-group = {NAME} }}"))
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::null()),
    )?;
    let mut to_speakers = player.stdin.take().unwrap();
    kids.0.push(player);
    let mut recorder = spawn(
        Command::new("pw-cat")
            .arg("--record")
            .args(raw)
            .arg("-P")
            .arg(format!("{{ node.name = {NAME}.in media.class = Audio/Sink/Internal node.group = {NAME} }}"))
            .arg("-")
            .stdin(Stdio::null())
            .stdout(Stdio::piped()),
    )?;
    let mut from_apps = recorder.stdout.take().unwrap();
    kids.0.push(recorder);

    let dir = std::env::var_os("XDG_RUNTIME_DIR").map_or_else(std::env::temp_dir, Into::into);
    let conf = dir.join(format!("mute-music-{}.conf", std::process::id()));
    std::fs::write(&conf, filter_config(secs(p.delay)))?;
    kids.0.push(spawn(Command::new("pipewire").arg("-c").arg(&conf).stdin(Stdio::null()))?);
    let ready = (0..50).any(|_| {
        std::thread::sleep(Duration::from_millis(100));
        output_of("pw-cli", &["info", NAME]).is_ok_and(|t| t.contains("Audio/Sink"))
    });
    let _ = std::fs::remove_file(&conf);
    if !ready {
        return Err("PipeWire did not create the output device".into());
    }
    let _default = if o.set_default { Some(DefaultSink::take()?) } else { None };

    println!("\"{TITLE}\" is running. Sound goes to: {speakers}");
    println!(
        "Delay {:.2} s (players that support it shift the video to match). Each step takes {:.0} ms of every {:.0} ms.",
        secs(p.delay), cost * 1e3, secs(p.step) * 1e3
    );
    if o.set_default {
        println!("It is now the default output. Press Ctrl+C to stop and go back.");
    } else {
        println!("Choose \"{TITLE}\" as the output of any app. Press Ctrl+C to stop.");
    }

    let shared = Arc::new((Mutex::new(Input { frames: vec![], total: 0, ended: false }), Condvar::new()));
    let feed = shared.clone();
    std::thread::spawn(move || {
        let mut buf = vec![0u8; 8 * 512];
        let mut have = 0;
        loop {
            let n = from_apps.read(&mut buf[have..]).unwrap_or(0);
            let mut q = feed.0.lock().unwrap();
            if n == 0 {
                q.ended = true;
                feed.1.notify_one();
                return;
            }
            have += n;
            let whole = have / 8 * 8;
            to_frames(&buf[..whole], &mut q.frames);
            q.total += whole as u64 / 8;
            feed.1.notify_one();
            drop(q);
            buf.copy_within(whole..have, 0);
            have -= whole;
        }
    });
    let (tx, rx) = mpsc::channel::<Vec<Frame>>();
    let writer = std::thread::spawn(move || {
        let mut b = vec![];
        for frames in rx {
            b.clear();
            to_bytes(&frames, &mut b);
            if to_speakers.write_all(&b).is_err() {
                return;
            }
        }
    });

    let mut ledger = Ledger::default();
    let mut late = 0u32;
    let mut load = Load::new(cfg);
    let mut next_note = Instant::now() + Duration::from_secs(5);
    loop {
        let mut q = shared.0.lock().unwrap();
        while q.frames.len() < p.step && !q.ended && !STOP.load(Relaxed) {
            q = shared.1.wait_timeout(q, Duration::from_millis(200)).unwrap().0;
        }
        if STOP.load(Relaxed) {
            break;
        }
        if q.ended {
            return Err("the connection to PipeWire was closed".into());
        }
        // Falling behind makes the next step larger, which is cheaper per second.
        let n = q.frames.len().min(cfg.max_step());
        let input: Vec<Frame> = q.frames.drain(..n).collect();
        drop(q);
        let mut out = Vec::with_capacity(n);
        let took = Instant::now();
        r.step(&input, &mut out);
        load.after_step(&mut r.cfg, took.elapsed().as_secs_f32() / secs(n));
        let now = shared.0.lock().unwrap().total;
        if ledger.sent == 0 {
            // Some of the buffer time has already passed; wait out the rest.
            ledger.sent = (p.buffer as u64).max(now);
            tx.send(vec![[0.0; 2]; (ledger.sent - now) as usize])?;
        }
        let skip = ledger.send(out.len() as u64, now);
        if skip > 0 {
            late += 1;
            out.drain(..skip as usize);
        }
        if writer.is_finished() || tx.send(out).is_err() {
            return Err("the connection to the speakers was closed".into());
        }
        if late > 0 && Instant::now() > next_note {
            eprintln!("The computer was too busy {late} time(s); try a longer --delay.");
            (late, next_note) = (0, Instant::now() + Duration::from_secs(30));
        }
    }
    println!("\nStopped.");
    Ok(())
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

/// Switches to lighter settings while the computer is too busy, for example
/// because another program slows the processor down, and back afterwards.
struct Load {
    wanted: Config,
    slow: u32,
    since: Instant,
    retry: Duration,
}

impl Load {
    fn new(wanted: Config) -> Load {
        Load { wanted, slow: 0, since: Instant::now(), retry: Duration::from_secs(60) }
    }

    /// `share` is the time the step took, divided by the time it covers.
    fn after_step(&mut self, cfg: &mut Config, share: f32) {
        self.slow = if share > 0.85 { self.slow + 1 } else { 0 };
        let light = cfg.size != self.wanted.size || cfg.more_sounds != self.wanted.more_sounds;
        if self.slow >= 2 {
            self.slow = 0;
            if cfg.size == Size::Full {
                cfg.size = Size::Small;
            } else if cfg.finds_music() && !cfg.remove_singing {
                cfg.more_sounds = false;
            } else {
                return;
            }
            if !light {
                eprintln!("The computer is busy: using a lighter setting for a while.");
            }
            self.since = Instant::now();
        } else if light && share < 0.5 && self.since.elapsed() > self.retry {
            (cfg.size, cfg.more_sounds) = (self.wanted.size, self.wanted.more_sounds);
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
    }

    #[test]
    fn ledger_drops_only_what_is_late() {
        let mut l = Ledger { sent: 1000 };
        assert_eq!(l.send(500, 900), 0);
        assert_eq!(l.send(500, 1700), 200);
        assert_eq!(l.send(500, 9000), 500);
    }

    #[test]
    fn reads_device_names() {
        let t = "Found \"default\" metadata 31\nupdate: id:0 key:'default.audio.sink' value:'{\"name\":\"alsa.x\"}' type:'Spa:String:JSON'\n";
        assert_eq!(parse_name(t, "default.audio.sink").as_deref(), Some("alsa.x"));
        assert_eq!(parse_name(t, "default.audio.source"), None);
    }
}
