//! Command-line options.

use mute_music::stream::{Config, RATE};
use mute_music::strong::default_file;
use mute_music::voice::{Size, EVEN};
use std::path::PathBuf;

pub const HELP: &str = "\
mute-music - removes music from anything you play, keeps speech and sounds

Usage:
  mute-music app               open a window and stay in the taskbar, also when
                               the window is closed
  mute-music live              remove music from everything this computer plays
                               (Linux with PipeWire, Windows 10 version 2004 or
                               newer, macOS 14.2 or newer)
  mute-music clean FILE...     make copies of audio or video files without music
  mute-music serve             open a web page to clean files and browser tabs,
                               for this computer or for other devices
  mute-music pipe              filter raw audio from stdin to stdout
                               (32-bit float, stereo, 44100 Hz)
  mute-music bench             show how fast this computer is
  mute-music get strong        download and set up the strong model (913 MB)
  mute-music get files         the same for ffmpeg, which cleaning files needs
  mute-music get update        bring this program to the newest version

Options:
  --keep-music PERCENT   leave some of the music in (default 0)
  --voices-only          keep voices and nothing else: lets the least music
                         through, but footsteps, doors and applause go too
  --strong               keep voices only, found by the strong model: clearer
                         voices. Needs a good graphics chip and, once,
                         \"mute-music get strong\"
  --strong-file FILE     the same, with the file at another place
  --more-sounds          keep more of the deep and quiet sounds that can go with
                         the music while nobody speaks, but let more music
                         through and need more work
  --middle               use the small networks only, three times: half of the
                         work, a little more music left. Live mode picks this,
                         or --small, by itself if the full setting takes too
                         long for the delay
  --small                use one small network once: a fifth of the work, more
                         music left
  --remove-singing       treat singing as music: songs go mostly quiet
  --threads N            processor threads to use (default: half of them, up
                         to 8)

app:
  --hidden               start without opening the window
  --install              add it to the menu of apps (Linux)

live:
  --delay SECONDS        total delay to aim for: 0.3 is quickest but leaves a
                         little more music; 1, 2 and 4 leave less. Without it,
                         or with \"auto\": as short as this computer can without
                         losing quality
  --output NAME          play through this device instead of the current default
  --no-default           do not make \"No Music\" the default output (Linux)

clean:
  -o, --out FILE         name of the result (default: FILE.nomusic.EXT)
  --overwrite            replace the result if it already exists

serve:
  --port N               port to listen on (default 8765)
  --host ADDRESS         address to listen on (default 127.0.0.1, this computer
                         only; use 0.0.0.0 to allow other devices)

Every voice is kept, also singing and shouting. With --remove-singing, melodic
recitation may be silenced too, because it can sound like singing.
";

#[derive(Debug, Clone)]
pub struct Opts {
    pub command: String,
    pub args: Vec<String>,
    pub cfg: Config,
    /// The window was chosen by hand, so do not tune it.
    pub fixed: bool,
    /// Samples per step when working on files.
    pub step: usize,
    pub threads: usize,
    /// File of the strong model.
    pub strong: PathBuf,
    /// Seconds; without it, as short as this computer can without losing quality.
    pub delay: Option<f32>,
    pub output: Option<String>,
    pub set_default: bool,
    /// Live mode ends when its input is closed. The app uses this.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    pub tied: bool,
    /// Live mode prints its numbers twice a second. The app uses this too.
    pub report: bool,
    pub out: Option<String>,
    pub overwrite: bool,
    pub port: u16,
    pub host: String,
    /// For the app: no window at the start; only add it to the menu of apps.
    pub hidden: bool,
    pub install: bool,
}

fn number(name: &str, v: &str, min: f32, max: f32) -> Result<f32, String> {
    v.parse::<f32>()
        .ok()
        .filter(|n| (min..=max).contains(n))
        .ok_or(format!("{name} takes a number from {min} to {max}, not '{v}'"))
}

impl Opts {
    pub fn parse(mut it: impl Iterator<Item = String>) -> Result<Opts, String> {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let mut o = Opts {
            command: String::new(),
            args: vec![],
            cfg: Config::default(),
            fixed: false,
            step: 0,
            threads: 0,
            strong: default_file(),
            delay: None,
            output: None,
            set_default: true,
            tied: false,
            report: false,
            out: None,
            overwrite: false,
            port: 8765,
            host: "127.0.0.1".into(),
            hidden: false,
            install: false,
        };
        let (mut window, mut lookahead, mut ahead) = (None, None, None);
        let mut only_names = false;
        while let Some(a) = it.next() {
            let mut val = || it.next().ok_or(format!("{a} needs a value"));
            let samples = |s: f32| (s * RATE as f32) as usize;
            match a.as_str() {
                _ if only_names => o.args.push(a),
                "--" => only_names = true,
                "-h" | "--help" => o.command = "help".into(),
                "--version" => o.command = "version".into(),
                "--keep-music" => o.cfg.music = number(&a, &val()?, 0.0, 100.0)? / 100.0,
                "--small" => o.cfg.size = Size::Small,
                "--middle" => o.cfg.size = Size::Middle,
                "--voices-only" => o.cfg.voices_only = true,
                "--strong" => o.cfg.strong = true,
                "--strong-file" => (o.cfg.strong, o.strong) = (true, val()?.into()),
                "--more-sounds" => o.cfg.more_sounds = true,
                // Became the default; still accepted.
                "--less-music" => o.cfg.more_sounds = false,
                "--remove-singing" => o.cfg.remove_singing = true,
                "--threads" => o.threads = number(&a, &val()?, 1.0, 64.0)? as usize,
                "--delay" => {
                    let v = val()?;
                    o.delay = if v == "auto" { None } else { Some(number(&a, &v, 0.2, 5.0)?) }
                }
                "--output" => o.output = Some(val()?),
                "--tied" => o.tied = true,
                "--report" => o.report = true,
                "--no-default" => o.set_default = false,
                "-o" | "--out" => o.out = Some(val()?),
                "--overwrite" => o.overwrite = true,
                "--port" => o.port = number(&a, &val()?, 0.0, 65535.0)? as u16,
                "--hidden" => o.hidden = true,
                "--install" => o.install = true,
                "--host" => o.host = val()?,
                // For experiments; see tools/evaluate.py.
                "--window" => window = Some(samples(number(&a, &val()?, 0.5, 12.0)?).div_ceil(512) * 512),
                "--lookahead" => lookahead = Some(samples(number(&a, &val()?, 0.0, 6.0)?)),
                "--ahead" => ahead = Some(samples(number(&a, &val()?, 0.0, 6.0)?)),
                "--step" => o.step = samples(number(&a, &val()?, 0.05, 6.0)?),
                _ if a.starts_with('-') && a.len() > 1 => return Err(format!("unknown option {a}")),
                _ if o.command.is_empty() => o.command = a,
                _ => o.args.push(a),
            }
        }
        if o.cfg.strong && (o.cfg.more_sounds || o.cfg.remove_singing || o.cfg.size != Size::Full) {
            return Err("use --strong without --small, --middle, --more-sounds or --remove-singing".into());
        }
        o.cfg.voices_only |= o.cfg.strong;
        let base = if o.command == "live" { Config::live() } else { Config::files() };
        o.fixed = window.is_some();
        o.cfg.window = window.unwrap_or(base.window);
        o.cfg.lookahead = base.lookahead;
        if o.command != "live" && !o.fixed {
            o.cfg = o.cfg.patient();
        }
        o.cfg.lookahead = lookahead.unwrap_or(o.cfg.lookahead);
        if o.cfg.voices_only && o.cfg.remove_singing {
            return Err("use either --voices-only or --remove-singing".into());
        }
        if o.cfg.more_sounds && (o.cfg.voices_only || o.cfg.remove_singing) {
            return Err("use --more-sounds without --voices-only or --remove-singing".into());
        }
        if o.threads == 0 {
            // Half the logical cores is one thread per physical core on most
            // PCs.
            o.threads = (cores / 2).clamp(1, 8);
        }
        if o.step == 0 {
            // The networks only remember if steps fit them.
            o.step = if o.cfg.finds_music() { RATE * 2 } else { RATE * 2 / EVEN * EVEN };
        }
        o.cfg.ahead = ahead.unwrap_or(base.ahead);
        if o.cfg.max_step() < RATE / 10 {
            return Err("--window must be at least 1.2 s longer than --lookahead".into());
        }
        Ok(o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Result<Opts, String> {
        Opts::parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn reads_options_in_any_order() {
        let o = parse("--keep-music 25 clean a.mp3 --threads 3 b.mp3 -- --odd.mp3").unwrap();
        assert_eq!((o.command.as_str(), o.threads, o.cfg.music), ("clean", 3, 0.25));
        assert_eq!(o.args, ["a.mp3", "b.mp3", "--odd.mp3"]);
        let live = parse("live").unwrap();
        assert_eq!(live.cfg.lookahead, Config::live().lookahead);
        assert!((1..=8).contains(&live.threads));
        assert!(!live.cfg.finds_music());
        assert!(o.cfg.lookahead > Config::files().lookahead, "files can wait");
        assert_eq!(parse("clean --more-sounds a.mp3").unwrap().cfg.lookahead, Config::files().lookahead);
        assert!(parse("live --more-sounds").unwrap().cfg.finds_music());
        assert!(!parse("live --less-music").unwrap().cfg.finds_music(), "the old name of the default");
    }

    #[test]
    fn rejects_nonsense() {
        for s in ["clean --what", "live --delay", "live --delay soon", "live --delay NaN", "--threads 0", "live --voices-only --remove-singing", "live --more-sounds --voices-only", "live --strong --small", "clean --strong-file", "pipe --window 1 --lookahead 1"] {
            assert!(parse(s).is_err(), "{s}");
        }
    }
}
