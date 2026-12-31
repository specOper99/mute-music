//! Command line for mute-music.
#![allow(clippy::chunks_exact_to_as_chunks, clippy::too_many_arguments)]

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
mod live;
mod app;
mod convert;
mod fetch;
mod get;
mod media;
#[cfg(target_os = "macos")]
mod objc;
mod once;
mod opts;
mod pace;
mod serve;
mod stats;
mod tray;
mod unpack;

use mute_music::{
    pool::Pool,
    stream::{Config, Frame, Nets, Remover, RATE},
    strong::Strong,
    voice::{Size, EVEN},
};
use opts::Opts;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn main() {
    let o = match Opts::parse(std::env::args().skip(1)) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("mute-music: {e}\nTry: mute-music help");
            std::process::exit(2);
        }
    };
    let r = match o.command.as_str() {
        "app" => app::run(&o),
        "live" => live(&o),
        #[cfg(windows)]
        "live-guard" => live::guard(&o),
        "clean" => clean(&o),
        "serve" => serve::run(&o),
        "pipe" => pipe(&o),
        "bench" => bench(&o),
        "get" => get::run(&o),
        "version" => {
            println!("mute-music {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        // Opened with a double click rather than from a terminal.
        "" if app::double_clicked() => app::run(&o),
        "help" | "" => {
            print!("{}", opts::HELP);
            Ok(())
        }
        other => Err(format!("unknown command '{other}'. Try: mute-music help").into()),
    };
    if let Err(e) = r {
        eprintln!("mute-music: {e}");
        std::process::exit(1);
    }
}

/// Where this program is, also after an update has replaced it.
pub fn exe() -> Res<PathBuf> {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    if EXE.get().is_none() {
        let _ = EXE.set(std::env::current_exe()?);
    }
    Ok(EXE.get().unwrap().clone())
}

/// The loaded network and thread pool, shared by everything in the process.
#[derive(Clone)]
pub struct Engine {
    nets: Arc<Nets>,
    pool: Arc<Pool>,
    /// File of the strong model, and whether it could be loaded.
    strong: PathBuf,
    loaded: Arc<OnceLock<Result<(), String>>>,
}

impl Engine {
    pub fn new(threads: usize) -> Engine {
        Engine { nets: Arc::new(Nets::default()), pool: Arc::new(Pool::new(threads)), strong: PathBuf::new(), loaded: Arc::default() }
    }

    /// With the strong model, if the options ask for it.
    pub fn open(o: &Opts) -> Res<Engine> {
        let e = Engine { strong: o.strong.clone(), ..Engine::new(o.threads) };
        if o.cfg.strong {
            e.load_strong()?;
        }
        Ok(e)
    }

    /// Loads the strong model unless that has been tried before.
    pub fn load_strong(&self) -> Result<(), String> {
        // It may still come.
        if self.loaded.get().is_none() && !self.strong.exists() {
            return Err("the strong model is not here yet. Get it with: mute-music get strong".into());
        }
        let load = || {
            let at = self.strong.display();
            let file = std::fs::read(&self.strong).map_err(|e| format!("cannot read the strong model at {at} ({e})"))?;
            let s = Strong::new(&file).map_err(|e| format!("the strong model does not work here: {e}"))?;
            eprintln!("The strong model runs on {}.", s.chip());
            self.nets.set_strong(s);
            Ok(())
        };
        self.loaded.get_or_init(load).clone()
    }

    pub fn remover(&self, cfg: Config) -> Remover {
        Remover::new(self.nets.clone(), self.pool.clone(), cfg)
    }
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
fn live(o: &Opts) -> Res<()> {
    live::run(o)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn live(_: &Opts) -> Res<()> {
    Err("live mode does not exist for this system. Use 'mute-music serve' and clean a browser tab instead".into())
}

fn clean(o: &Opts) -> Res<()> {
    if o.args.is_empty() {
        return Err("name at least one file, for example: mute-music clean talk.mp4".into());
    }
    if o.out.is_some() && o.args.len() > 1 {
        return Err("--out works with one file at a time".into());
    }
    let engine = Engine::open(o)?;
    let mut failed = 0;
    for name in &o.args {
        if let Err(e) = clean_one(&engine, o, Path::new(name)) {
            eprintln!("{name}: {e}");
            failed += 1;
        }
    }
    if failed > 0 {
        return Err(format!("{failed} of {} files failed", o.args.len()).into());
    }
    Ok(())
}

fn clean_one(engine: &Engine, o: &Opts, src: &Path) -> Res<()> {
    let info = media::probe(src)?;
    let dst = o.out.as_ref().map_or_else(|| media::output_name(src, info.video), Into::into);
    if dst.exists() {
        if std::fs::canonicalize(&dst)? == std::fs::canonicalize(src)? {
            return Err("the result would replace the original; choose another name with --out".into());
        }
        if !o.overwrite {
            return Err(format!("{} already exists; add --overwrite to replace it", dst.display()).into());
        }
    }
    let start = Instant::now();
    let show = io::stderr().is_terminal();
    let mut done = 0.0;
    let never = std::sync::atomic::AtomicBool::new(false);
    media::clean(engine, o.cfg, o.step, src, &dst, info.video, &never, |s| {
        done = s;
        if show && info.seconds > 0.0 {
            eprint!("\r{:3.0} %  {:.1}x speed ", (s / info.seconds * 100.0).min(100.0), s / start.elapsed().as_secs_f64());
        }
    })?;
    if show {
        eprint!("\r\x1b[K");
    }
    println!("{}  ({done:.0} s of sound in {:.0} s)", dst.display(), start.elapsed().as_secs_f64());
    Ok(())
}

fn bench(o: &Opts) -> Res<()> {
    if o.cfg.strong {
        let cfg = Config { strong: true, voices_only: true, ..Config::live() };
        let (cfg, p, cost) = pace::tune(&Engine::open(o)?, cfg, o.delay, false, false);
        let seconds = |n: usize| n as f32 / RATE as f32;
        println!("{}: {:.0} ms for every {:.0} ms of sound at a delay of {:.2} s.", if cfg.strong { "Strong model" } else { "Too slow for the strong model; others" }, cost * 1e3, seconds(p.step) * 1e3, seconds(p.delay));
        return Ok(());
    }
    let mut threads = vec![1, 2, 4, 8, o.threads];
    threads.sort();
    threads.dedup();
    println!("Share of real time in live mode (below 70 % is good), and speed for files.");
    println!("threads   all sounds: full  middle   small   more sounds: full   small   voices only: full   small   files");
    for n in threads.into_iter().filter(|&n| n <= std::thread::available_parallelism().map_or(1, |n| n.get())) {
        let e = Engine::new(n);
        let time = |cfg: Config, step: usize| pace::measure(&mut e.remover(cfg), step, 3);
        let live = |c: Config| {
            // The steps live mode takes when it is free to choose.
            let step = c.good_steps().get(1).copied().unwrap_or(RATE / 2);
            [Size::Full, Size::Middle, Size::Small].map(|size| time(Config { size, ..c }, step) / step as f32 * RATE as f32 * 100.0)
        };
        let [a, m, b] = live(Config::live());
        let [e1, _, e2] = live(Config { more_sounds: true, ..Config::live() });
        let [c, _, d] = live(Config { voices_only: true, ..Config::live() });
        let step = RATE * 2 / EVEN * EVEN;
        let file = step as f32 / RATE as f32 / time(Config::files(), step);
        println!("{n:7}   {a:14.0} %   {m:3.0} %   {b:3.0} %   {e1:15.0} %   {e2:3.0} %   {c:15.0} %   {d:3.0} %   {file:4.1}x");
    }
    Ok(())
}

/// Raw audio in, raw audio out: 32-bit float, stereo, 44100 Hz.
fn pipe(o: &Opts) -> Res<()> {
    let mut r = Engine::open(o)?.remover(o.cfg);
    filter(&mut r, o.step, io::stdin().lock(), io::stdout().lock(), |_| {})?;
    Ok(())
}

/// Reads until `buf` is full or the input ends.
pub fn read_full(r: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

pub fn to_frames(b: &[u8], out: &mut Vec<Frame>) {
    let f = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    out.extend(b.chunks_exact(8).map(|b| [f(b), f(&b[4..])]));
}

pub fn to_bytes(x: &[Frame], out: &mut Vec<u8>) {
    out.extend(x.iter().flatten().flat_map(|v| v.to_le_bytes()));
}

/// Cleans a whole stream. The output has the same length and timing as the
/// input. `progress` receives the number of samples written so far.
pub fn filter(
    r: &mut Remover, step: usize, mut input: impl Read, mut output: impl Write, mut progress: impl FnMut(u64),
) -> io::Result<()> {
    let step = step.min(r.cfg.max_step());
    let mut skip = r.cfg.delay();
    let mut flush = skip;
    let mut bytes = vec![0u8; step * 8];
    let (mut x, mut y, mut b, mut total) = (vec![], vec![], vec![], 0u64);
    loop {
        let n = read_full(&mut input, &mut bytes)?;
        x.clear();
        to_frames(&bytes[..n], &mut x);
        let ended = n < bytes.len();
        if ended {
            // Push silence to get the last real samples out.
            let pad = flush.min(step - x.len());
            x.resize(x.len() + pad, [0.0; 2]);
            flush -= pad;
        }
        y.clear();
        r.step(&x, &mut y);
        let drop = skip.min(y.len());
        skip -= drop;
        b.clear();
        to_bytes(&y[drop..], &mut b);
        output.write_all(&b)?;
        total += (y.len() - drop) as u64;
        progress(total);
        if ended && flush == 0 {
            return output.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_keeps_length_and_timing() {
        let e = Engine::new(2);
        for n in [0usize, 10, 5_000, 20_000, 40_001] {
            let x: Vec<Frame> = (0..n).map(|i| [(i as f32 * 0.05).sin() * 0.2; 2]).collect();
            let mut input = vec![];
            to_bytes(&x, &mut input);
            let cfg = Config { window: 64 * 512, lookahead: 2048, passes: 1, music: 1.0, ..Config::default() };
            let mut out = vec![];
            filter(&mut e.remover(cfg), 10_000, &input[..], &mut out, |_| {}).unwrap();
            assert_eq!(out.len(), input.len(), "{n} samples");
            let mut y = vec![];
            to_frames(&out, &mut y);
            assert!(x.iter().zip(&y).all(|(a, b)| (a[0] - b[0]).abs() < 1e-5));
        }
    }
}
