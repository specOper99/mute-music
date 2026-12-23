//! Command-line options.

use mute_music::stream::{Config, RATE};

pub const HELP: &str = "\
mute-music - removes music from anything you play, keeps speech and sounds

Usage:
  mute-music live              remove music from everything this computer plays
                               (Linux with PipeWire)
  mute-music clean FILE...     make copies of audio or video files without music
  mute-music serve             open a web page to clean files and browser tabs,
                               for this computer or for other devices
  mute-music pipe              filter raw audio from stdin to stdout
                               (32-bit float, stereo, 44100 Hz)
  mute-music bench             show how fast this computer is

Options:
  --keep-music PERCENT   leave some of the music in (default 0)
  --keep-singing         leave in singing that has no instruments with it
  --threads N            processor threads to use (default: half of them, up to
                         8 for files and 4 for live and serve)

live:
  --delay SECONDS        total delay to aim for (default 1.0)
  --output NAME          play through this device instead of the current default
  --no-default           do not make \"No Music\" the default output

clean:
  -o, --out FILE         name of the result (default: FILE.nomusic.EXT)
  --overwrite            replace the result if it already exists

serve:
  --port N               port to listen on (default 8765)
  --host ADDRESS         address to listen on (default 127.0.0.1, this computer
                         only; use 0.0.0.0 to allow other devices)

Singing counts as music. Melodic recitation can sound like singing to this
program; use --keep-singing for it.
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
    pub delay: f32,
    pub output: Option<String>,
    pub set_default: bool,
    pub out: Option<String>,
    pub overwrite: bool,
    pub port: u16,
    pub host: String,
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
            delay: 1.0,
            output: None,
            set_default: true,
            out: None,
            overwrite: false,
            port: 8765,
            host: "127.0.0.1".into(),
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
                "--keep-singing" => o.cfg.keep_singing = true,
                "--threads" => o.threads = number(&a, &val()?, 1.0, 64.0)? as usize,
                "--delay" => o.delay = number(&a, &val()?, 0.2, 5.0)?,
                "--output" => o.output = Some(val()?),
                "--no-default" => o.set_default = false,
                "-o" | "--out" => o.out = Some(val()?),
                "--overwrite" => o.overwrite = true,
                "--port" => o.port = number(&a, &val()?, 0.0, 65535.0)? as u16,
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
        let base = if o.command == "live" { Config::live() } else { Config::files() };
        o.fixed = window.is_some();
        o.cfg.window = window.unwrap_or(base.window);
        o.cfg.lookahead = lookahead.unwrap_or(base.lookahead);
        if o.threads == 0 {
            // Half the logical cores is one thread per physical core on most
            // PCs. Live steps are short, and more than 4 threads were measured
            // to double the processor use without finishing any sooner.
            let most = if matches!(o.command.as_str(), "live" | "serve") { 4 } else { 8 };
            o.threads = (cores / 2).clamp(1, most);
        }
        if o.step == 0 {
            o.step = RATE * 2;
        }
        o.cfg.ahead = ahead.unwrap_or(base.ahead);
        if o.cfg.window < o.cfg.lookahead + 17408 {
            return Err("--window must be at least 0.4 s longer than --lookahead".into());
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
        assert!((1..=4).contains(&live.threads));
    }

    #[test]
    fn rejects_nonsense() {
        for s in ["clean --what", "live --delay", "live --delay soon", "live --delay NaN", "--threads 0", "pipe --window 1 --lookahead 1"] {
            assert!(parse(s).is_err(), "{s}");
        }
    }
}
