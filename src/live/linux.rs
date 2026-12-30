//! Live mode for Linux: a "No Music" output device for the whole system.
//!
//!   any app -> "No Music" -> this program -> the real speakers
//!
//! It uses PipeWire's own tools, so nothing has to be installed or left
//! behind. The visible device is a PipeWire filter whose only job is to tell
//! players how long the processing takes, so they delay the picture to match.

use super::{secs, stop_on_signals, Feed, Work};
use crate::{once, opts::Opts, to_bytes, to_frames, Res};
use mute_music::stream::Frame;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

const NAME: &str = "mute-music";
const TITLE: &str = "No Music";

/// With less sound than this left (25 ms), the speakers get the spare one.
const LOW: u64 = 1100;

extern "C" {
    fn prctl(op: i32, a: usize, b: usize, c: usize, d: usize) -> i32;
}

/// Starts a helper that is stopped by the system if this program dies.
pub fn spawn(cmd: &mut Command) -> Res<Child> {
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

pub fn run(o: &Opts) -> Res<()> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
    // Two at a time would feed each other. An earlier one may just be ending.
    let start = Instant::now();
    let _only = loop {
        match once::lock(&dir.join("mute-music-live.lock")) {
            Some(l) => break l,
            None if start.elapsed() < Duration::from_secs(3) => std::thread::sleep(Duration::from_millis(100)),
            None => return Err("live mode is already running".into()),
        }
    };
    let speakers = match &o.output {
        Some(s) => s.clone(),
        None => default_sink("default.audio.sink")?
            .ok_or("no default output device found. Is PipeWire running?")?,
    };
    if speakers == NAME {
        return Err("live mode is already running (its device is the default output)".into());
    }
    let work = Work::prepare(o)?;
    stop_on_signals();
    let raw = ["--raw", "--rate", "44100", "--channels", "2", "--format", "f32", "--latency", "10ms"];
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

    let conf = dir.join(format!("mute-music-{}.conf", std::process::id()));
    std::fs::write(&conf, filter_config(secs(work.plan.delay)))?;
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
    println!("{}", work.saying("players that support it shift the video to match"));
    if o.set_default {
        println!("It is now the default output. Press Ctrl+C to stop and go back.");
    } else {
        println!("Choose \"{TITLE}\" as the output of any app. Press Ctrl+C to stop.");
    }

    let feed = Arc::new(Feed::default());
    let (tx, rx) = mpsc::channel::<Vec<Frame>>();
    let (into, spare) = (feed.clone(), tx.clone());
    std::thread::spawn(move || {
        let mut buf = vec![0u8; 8 * 512];
        let mut have = 0;
        loop {
            let n = from_apps.read(&mut buf[have..]).unwrap_or(0);
            if n == 0 {
                return into.end("the connection to PipeWire was closed");
            }
            have += n;
            let whole = have / 8 * 8;
            into.push(|frames| to_frames(&buf[..whole], frames));
            into.bridge(LOW, |x| _ = spare.send(x));
            buf.copy_within(whole..have, 0);
            have -= whole;
        }
    });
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

    work.run(&feed, true, |out, _| {
        if writer.is_finished() || tx.send(out).is_err() {
            return Err("the connection to the speakers was closed".into());
        }
        Ok(())
    })?;
    println!("\nStopped.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_device_names() {
        let t = "Found \"default\" metadata 31\nupdate: id:0 key:'default.audio.sink' value:'{\"name\":\"alsa.x\"}' type:'Spa:String:JSON'\n";
        assert_eq!(parse_name(t, "default.audio.sink").as_deref(), Some("alsa.x"));
        assert_eq!(parse_name(t, "default.audio.source"), None);
    }
}
