//! Self-hosted web page: clean files, or listen to a browser tab live.
//!
//! A deliberately small HTTP/1.1 server. Every request that changes anything
//! must carry the `X-Mute-Music` header, which other websites cannot send, so
//! a page you visit cannot use your server behind your back.

use crate::app::App;
use crate::pace::{tune, Load, Plan};
use crate::{media, opts::Opts, stats, Engine, Res};
use mute_music::stream::{Config, Frame, Remover, RATE};
use mute_music::voice::Size;
use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const PAGE: &str = include_str!("page.html");
const MAX_UPLOAD: u64 = 8 << 30;
const MAX_JOBS: usize = 20;
const MAX_STREAMS: usize = 4;
const MAX_CONNECTIONS: usize = 64;
const KEEP_JOBS: Duration = Duration::from_secs(2 * 3600);
const KEEP_STREAMS: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, PartialEq)]
enum State {
    Waiting,
    Working,
    Done,
    Failed,
}

struct Job {
    name: String,
    src: PathBuf,
    dst: PathBuf,
    cfg: Config,
    state: State,
    progress: f64,
    error: String,
    video: bool,
    cancel: Arc<AtomicBool>,
    touched: Instant,
    /// Goes up with each new file.
    number: u64,
    /// When the work on it began.
    begun: Option<Instant>,
}

struct Session {
    remover: Mutex<(Remover, Load)>,
    touched: Mutex<Instant>,
}

struct Server {
    engine: Engine,
    files: Config,
    step: usize,
    /// What suits this computer for listening live, found out when first needed,
    /// for each kind of work and delay.
    live: Mutex<HashMap<Kind, (Config, Plan)>>,
    /// Set if this is the page of the app.
    app: Option<Arc<App>>,
    port: u16,
    /// The same for keeping more sounds, for removing singing and for the strong
    /// model, once needed.
    /// Voices only are found by the strong model.
    strong: bool,
    dir: PathBuf,
    jobs: Mutex<HashMap<String, Job>>,
    streams: Mutex<HashMap<String, Arc<Session>>>,
    queue: Mutex<mpsc::Sender<String>>,
    connections: AtomicUsize,
    uploads: AtomicU64,
}

pub fn run(o: &Opts) -> Res<()> {
    let listener = TcpListener::bind((o.host.as_str(), o.port))
        .map_err(|e| format!("cannot listen on {}:{} ({e}); try another --port", o.host, o.port))?;
    serve(o, listener, None)
}

/// Serves the page; for the app if there is one.
pub fn serve(o: &Opts, listener: TcpListener, app: Option<Arc<App>>) -> Res<()> {
    let at = listener.local_addr()?;
    let engine = Engine::open(o)?;
    let dir = work_dir(at.port())?;
    let (tx, rx) = mpsc::channel::<String>();
    let s = Arc::new(Server {
        engine,
        files: o.cfg,
        step: o.step,
        live: Default::default(),
        app,
        port: at.port(),
        strong: o.cfg.strong,
        dir,
        jobs: Mutex::default(),
        streams: Mutex::default(),
        queue: Mutex::new(tx),
        connections: AtomicUsize::new(0),
        uploads: AtomicU64::new(0),
    });
    let w = s.clone();
    std::thread::spawn(move || rx.iter().for_each(|id| w.work(&id)));
    let w = s.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(10));
        w.tidy();
    });

    if s.app.is_none() {
        s.live_plan(Config::live(), None);
        println!("Open http://{} in a browser. Press Ctrl+C to stop.", if at.ip().is_unspecified() { format!("localhost:{}", at.port()) } else { at.to_string() });
    }
    if !at.ip().is_loopback() {
        println!("Other devices on your network can use it at this computer's address, port {}. There is no password.", at.port());
        println!("Live listening in a browser needs https or localhost; cleaning files works everywhere.");
    }
    for c in listener.incoming() {
        let Ok(c) = c else { continue };
        if s.connections.fetch_add(1, SeqCst) >= MAX_CONNECTIONS {
            s.connections.fetch_sub(1, SeqCst);
            continue;
        }
        let s = s.clone();
        std::thread::spawn(move || {
            let _ = s.connection(c);
            s.connections.fetch_sub(1, SeqCst);
        });
    }
    Ok(())
}

/// A private folder for uploads. Leftovers of an earlier run are removed.
fn work_dir(port: u16) -> Res<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("mute-music").join(format!("serve-{port}"));
    std::fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    }
    for f in std::fs::read_dir(&dir)?.flatten() {
        let n = f.file_name().to_string_lossy().into_owned();
        if n.starts_with("job-") || n.starts_with(".job-") {
            let _ = std::fs::remove_file(f.path());
        }
    }
    Ok(dir)
}

/// 128 unguessable bits, from the operating system's random numbers.
fn new_id() -> String {
    let r = || std::collections::hash_map::RandomState::new().build_hasher().finish();
    // Keys of one thread are related, so take each half from its own thread.
    let other = std::thread::spawn(r).join().unwrap();
    format!("{:016x}{other:016x}", std::thread::spawn(r).join().unwrap())
}

pub fn json(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => o.extend(['\\', c]),
            c if (c as u32) < 32 => o += &format!("\\u{:04x}", c as u32),
            c => o.push(c),
        }
    }
    o + "\""
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let (mut o, mut i) = (vec![], 0);
    while i < b.len() {
        let hex = || u8::from_str_radix(std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?, 16).ok();
        match (b[i], if b[i] == b'%' { hex() } else { None }) {
            (_, Some(v)) => {
                o.push(v);
                i += 3;
            }
            (c, _) => {
                o.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&o).into_owned()
}

fn percent_encode(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// Strong, small, more sounds, no singing, and tenths of a second of delay (0: as
/// short as is good).
type Kind = (bool, bool, bool, bool, u32);

struct Request {
    method: String,
    path: String,
    query: String,
    headers: HashMap<String, String>,
    length: u64,
}

type Conn = BufReader<TcpStream>;

fn read_request(c: &mut Conn) -> io::Result<Option<Request>> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let mut head = c.take(16 << 10);
    let mut line = String::new();
    if head.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut p = line.split_whitespace();
    let (Some(method), Some(target)) = (p.next(), p.next()) else { return Err(bad("request line")) };
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut r = Request { method: method.into(), path: path.into(), query: query.into(), headers: HashMap::new(), length: 0 };
    loop {
        let mut line = String::new();
        if head.read_line(&mut line)? == 0 {
            return Err(bad("headers too long"));
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            r.headers.insert(k.trim().to_ascii_lowercase(), v.trim().into());
        }
    }
    if r.headers.contains_key("transfer-encoding") {
        return Err(bad("chunked uploads are not supported"));
    }
    if let Some(n) = r.headers.get("content-length") {
        r.length = n.parse().map_err(|_| bad("content-length"))?;
    }
    Ok(Some(r))
}

struct Reply {
    status: &'static str,
    kind: &'static str,
    body: Vec<u8>,
    /// More lines for the head.
    extra: String,
}

fn reply(status: &'static str, body: String) -> Reply {
    Reply { status, kind: "application/json", body: body.into_bytes(), extra: String::new() }
}

fn problem(status: &'static str, why: &str) -> Reply {
    reply(status, format!("{{\"error\":{}}}", json(why)))
}

impl Server {
    fn connection(&self, c: TcpStream) -> io::Result<()> {
        c.set_nodelay(true)?;
        c.set_read_timeout(Some(Duration::from_secs(60)))?;
        c.set_write_timeout(Some(Duration::from_secs(60)))?;
        let mut c = BufReader::with_capacity(64 << 10, c);
        while let Some(r) = read_request(&mut c)? {
            let changes = r.method != "GET" && r.method != "HEAD";
            if changes && !r.headers.contains_key("x-mute-music") {
                self.send(&mut c, problem("403 Forbidden", "missing X-Mute-Music header"), true)?;
                return Ok(());
            }
            if self.app.is_some() && !self.is_local(&r) {
                self.send(&mut c, problem("403 Forbidden", "open this page at 127.0.0.1"), true)?;
                return Ok(());
            }
            let parts: Vec<&str> = r.path.trim_matches('/').split('/').collect();
            if let ("GET", ["api", "jobs", id, "file"]) = (r.method.as_str(), &parts[..]) {
                self.download(&mut c, &r, id)?;
                continue;
            }
            let mut left = r.length;
            let out = match (r.method.as_str(), &parts[..]) {
                ("GET", [""]) => Reply { status: "200 OK", kind: "text/html; charset=utf-8", body: PAGE.into(), extra: String::new() },
                (_, ["api", "app", ..]) => self.control(&r, &parts[2..]),
                ("GET", ["api", "jobs"]) => self.list(),
                ("POST", ["api", "jobs"]) => self.upload(&mut c, &r, &mut left)?,
                ("GET", ["api", "jobs", id]) => self.status(id),
                ("DELETE", ["api", "jobs", id]) => self.delete(id),
                ("POST", ["api", "stream"]) => self.open_stream(&r),
                ("POST", ["api", "stream", id]) => self.stream(&mut c, id, &mut left)?,
                ("DELETE", ["api", "stream", id]) => {
                    self.streams.lock().unwrap().remove(*id);
                    reply("200 OK", "{}".into())
                }
                _ => problem("404 Not Found", "no such page"),
            };
            // An unread body would be mistaken for the next request.
            let close = left > 0;
            self.send(&mut c, out, close)?;
            if close {
                return Ok(());
            }
        }
        Ok(())
    }

    fn send(&self, c: &mut Conn, r: Reply, close: bool) -> io::Result<()> {
        let head = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\n{}{}\r\n",
            r.status, r.kind, r.body.len(), r.extra, if close { "Connection: close\r\n" } else { "" }
        );
        let mut m = head.into_bytes();
        m.extend(r.body);
        c.get_mut().write_all(&m)
    }

    /// What suits this computer for listening live with these options and a delay
    /// of `want` seconds, or a short one that costs no quality. Measured once, which takes a moment; the app leaves it
    /// until somebody wants to listen to a tab.
    fn live_plan(&self, cfg: Config, want: Option<f32>) -> (Config, Plan) {
        let kind = (cfg.strong, cfg.size == Size::Small, cfg.more_sounds, cfg.remove_singing, want.map_or(0, |w| (w * 10.0) as u32));
        let mut known = self.live.lock().unwrap();
        let (c, plan) = *known.entry(kind).or_insert_with(|| {
            // "Voices only" does less work than keeping the other sounds, so the
            // same plan will do.
            let (c, plan, _) = tune(&self.engine, Config { music: 0.0, voices_only: cfg.strong, ..cfg }, want, false, false);
            (c, plan)
        });
        (Config { music: cfg.music, voices_only: cfg.voices_only, ..c }, plan)
    }

    /// Whether the browser means this computer. Another website could otherwise
    /// point its own name here and use the app.
    fn is_local(&self, r: &Request) -> bool {
        let host = r.headers.get("host").map_or("", |h| h.as_str());
        ["127.0.0.1", "localhost"].iter().any(|n| host == format!("{n}:{}", self.port))
    }

    /// What the page can ask of the app.
    fn control(&self, r: &Request, what: &[&str]) -> Reply {
        let Some(app) = &self.app else { return problem("404 Not Found", "this is not the app") };
        if app.is_ending() {
            return problem("503 Service Unavailable", "the app is about to end");
        }
        match (r.method.as_str(), what) {
            ("GET", []) => {}
            ("POST", []) => app.set(&r.query),
            ("POST", ["show"]) => app.show(),
            ("POST", ["login"]) => {
                if let Err(e) = app.start_at_login(r.query == "on=1") {
                    return problem("500 Internal Server Error", &e.to_string());
                }
            }
            ("POST", ["get", "stop"]) => app.stop_setup(),
            ("POST", ["get", what @ ("strong" | "files" | "update" | "look")]) => app.get(what, r.query == "use=1"),
            ("POST", ["quit"]) => {
                app.ending();
                let app = app.clone();
                std::thread::spawn(move || {
                    // Lets the answer out first.
                    std::thread::sleep(Duration::from_millis(300));
                    app.quit()
                });
            }
            _ => return problem("404 Not Found", "no such page"),
        }
        // Numbers only for who asks for them.
        let after = r.query.split('&').find_map(|p| p.strip_prefix("after=")?.parse().ok()).filter(|_| r.method == "GET");
        reply("200 OK", app.json(after))
    }

    fn keep(r: &Request) -> f32 {
        let v = r.query.split('&').find_map(|p| p.strip_prefix("keep="));
        v.and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).map_or(0.0, |v| v.clamp(0.0, 100.0) / 100.0)
    }

    /// `base` with what the page asks for.
    fn wish(&self, r: &Request, base: Config) -> Result<Config, String> {
        let value = |name: &str| r.query.split('&').find_map(|p| p.strip_prefix(name)?.strip_prefix('='));
        let (sounds, quality) = (value("sounds"), value("quality"));
        let is = |s| sounds == Some(s);
        if quality == Some("strong") {
            self.engine.load_strong()?;
            return Ok(Config { music: Self::keep(r), voices_only: true, strong: true, ..base });
        }
        let size = if quality == Some("small") { Size::Small } else { base.size };
        Ok(Config { size, strong: base.strong && is("voices"), music: Self::keep(r), voices_only: is("voices"), more_sounds: is("more"), remove_singing: is("nosinging"), ..base })
    }

    // ------------------------------------------------------------ files

    fn upload(&self, c: &mut Conn, r: &Request, left: &mut u64) -> io::Result<Reply> {
        if r.length == 0 {
            return Ok(problem("400 Bad Request", "the file is empty"));
        }
        if r.length > MAX_UPLOAD {
            return Ok(problem("413 Content Too Large", "the file is larger than 8 GB"));
        }
        if self.jobs.lock().unwrap().len() >= MAX_JOBS {
            return Ok(problem("503 Service Unavailable", "too many files are waiting; remove some first"));
        }
        let cfg = match self.wish(r, self.files) {
            Ok(c) => c.patient(),
            Err(e) => return Ok(problem("400 Bad Request", &e)),
        };
        let name = percent_decode(r.headers.get("x-file-name").map_or("audio", |s| s));
        let name = name.rsplit(['/', '\\']).next().unwrap_or("audio").chars().filter(|c| !c.is_control()).take(150).collect::<String>();
        let id = new_id();
        let src = self.dir.join(format!("job-{id}.in"));
        let mut f = File::create(&src)?;
        let copied = io::copy(&mut c.take(r.length), &mut f);
        *left -= copied.as_ref().map_or(0, |n| *n);
        if !matches!(copied, Ok(n) if n == r.length) {
            let _ = std::fs::remove_file(&src);
            return Err(io::Error::other("upload interrupted"));
        }
        let job = Job {
            name, dst: PathBuf::new(), src, cfg, state: State::Waiting, progress: 0.0,
            error: String::new(), video: false, cancel: Arc::default(), touched: Instant::now(),
            number: self.uploads.fetch_add(1, Relaxed), begun: None,
        };
        self.jobs.lock().unwrap().insert(id.clone(), job);
        let _ = self.queue.lock().unwrap().send(id.clone());
        Ok(reply("201 Created", format!("{{\"id\":{}}}", json(&id))))
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut Job)) {
        if let Some(j) = self.jobs.lock().unwrap().get_mut(id) {
            j.touched = Instant::now();
            f(j);
        }
    }

    fn work(&self, id: &str) {
        let (src, name, cfg, cancel) = match self.jobs.lock().unwrap().get(id) {
            Some(j) => (j.src.clone(), j.name.clone(), j.cfg, j.cancel.clone()),
            None => return,
        };
        let r = (|| -> Res<()> {
            let info = media::probe(&src)?;
            let ext = media::output_name(&PathBuf::from(&name), info.video);
            let title = ext.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let dst = src.with_extension(format!("out.{}", ext.extension().unwrap_or_default().to_string_lossy()));
            self.update(id, |j| {
                (j.state, j.dst, j.name, j.video) = (State::Working, dst.clone(), title, info.video);
                j.begun = Some(Instant::now());
            });
            self.tell(Some((name.clone(), 0.0)));
            media::clean(&self.engine, cfg, self.step, &src, &dst, info.video, &cancel, |s| {
                let part = if info.seconds > 0.0 { (s / info.seconds).min(1.0) } else { 0.0 };
                self.update(id, |j| j.progress = part);
                self.tell(Some((name.clone(), part)));
            })
        })();
        self.tell(None);
        if let (Ok(()), Some(a)) = (&r, &self.app) {
            a.watch().file_done();
        }
        let _ = std::fs::remove_file(&src);
        self.update(id, |j| match &r {
            Ok(()) => (j.state, j.progress) = (State::Done, 1.0),
            Err(e) => {
                j.state = State::Failed;
                // Do not reveal where files are kept.
                j.error = e.to_string().replace(&*src.to_string_lossy(), "the file").replace("file:the file: ", "");
            }
        });
    }

    /// Lets the icon show what is being worked on.
    fn tell(&self, file: Option<(String, f64)>) {
        if let Some(a) = &self.app {
            a.watch().working_on(file);
        }
    }

    /// All files, the oldest first, so that a new window shows them again. Only for
    /// the app: other pages may have several visitors, who must not see each
    /// other's files.
    fn list(&self) -> Reply {
        if self.app.is_none() {
            return problem("404 Not Found", "this is not the app");
        }
        let jobs = self.jobs.lock().unwrap();
        let mut all: Vec<_> = jobs.iter().collect();
        all.sort_by_key(|(_, j)| j.number);
        let all: Vec<String> = all.iter().map(|(id, j)| format!("{{\"id\":{},\"name\":{}}}", json(id), json(&j.name))).collect();
        reply("200 OK", format!("[{}]", all.join(",")))
    }

    fn status(&self, id: &str) -> Reply {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(j) = jobs.get_mut(id) else { return problem("404 Not Found", "this file is no longer here") };
        j.touched = Instant::now();
        let state = match j.state {
            State::Waiting => "waiting",
            State::Working => "working",
            State::Done => "done",
            State::Failed => "failed",
        };
        // Too early to tell at first.
        let left = j.begun.filter(|b| j.state == State::Working && j.progress > 0.02 && b.elapsed() > Duration::from_secs(4));
        let left = left.map_or("null".into(), |b| format!("{:.0}", b.elapsed().as_secs_f64() * (1.0 / j.progress - 1.0)));
        reply("200 OK", format!(
            "{{\"state\":\"{state}\",\"left\":{left},\"progress\":{:.4},\"name\":{},\"video\":{},\"error\":{}}}",
            j.progress, json(&j.name), j.video, json(&j.error)
        ))
    }

    fn delete(&self, id: &str) -> Reply {
        if let Some(j) = self.jobs.lock().unwrap().remove(id) {
            Self::discard(&j);
        }
        reply("200 OK", "{}".into())
    }

    fn discard(j: &Job) {
        j.cancel.store(true, Relaxed);
        let _ = std::fs::remove_file(&j.src);
        if j.state == State::Done {
            let _ = std::fs::remove_file(&j.dst);
        }
    }

    fn download(&self, c: &mut Conn, r: &Request, id: &str) -> io::Result<()> {
        let found = self.jobs.lock().unwrap().get_mut(id).filter(|j| j.state == State::Done).map(|j| {
            j.touched = Instant::now();
            (j.dst.clone(), j.name.clone())
        });
        let Some((path, name)) = found else {
            return self.send(c, problem("404 Not Found", "this file is no longer here"), false);
        };
        let mut f = File::open(path)?;
        let size = f.metadata()?.len();
        let (start, end) = match r.headers.get("range").map(|v| parse_range(v, size)) {
            Some(None) => return self.send(c, problem("416 Range Not Satisfiable", "bad range"), false),
            Some(Some(x)) => x,
            None => (0, size),
        };
        let kind = match name.rsplit('.').next().unwrap_or("") {
            "mp4" | "mov" => "video/mp4",
            "webm" => "video/webm",
            "mkv" => "video/x-matroska",
            "mp3" => "audio/mpeg",
            "flac" => "audio/flac",
            "wav" => "audio/wav",
            "ogg" | "opus" => "audio/ogg",
            _ => "audio/mp4",
        };
        let partial = r.headers.contains_key("range");
        let how = if r.query == "save" { "attachment" } else { "inline" };
        let mut h = format!(
            "HTTP/1.1 {}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nX-Content-Type-Options: nosniff\r\nContent-Disposition: {how}; filename*=UTF-8''{}\r\n",
            if partial { "206 Partial Content" } else { "200 OK" }, end - start, percent_encode(&name)
        );
        if partial {
            h += &format!("Content-Range: bytes {start}-{}/{size}\r\n", end - 1);
        }
        let out = c.get_mut();
        out.write_all((h + "\r\n").as_bytes())?;
        f.seek(SeekFrom::Start(start))?;
        let n = io::copy(&mut f.take(end - start), out)?;
        if n < end - start { Err(io::Error::other("file changed")) } else { Ok(()) }
    }

    // ------------------------------------------------------------- live

    fn open_stream(&self, r: &Request) -> Reply {
        let wish = match self.wish(r, Config { strong: self.strong, ..Config::live() }) {
            Ok(c) => c,
            Err(e) => return problem("400 Bad Request", &e),
        };
        let value = |name: &str| r.query.split('&').find_map(|p| p.strip_prefix(name)?.strip_prefix('='));
        let want = value("delay").and_then(|v| v.parse().ok()).filter(|v| (0.3..=5.0).contains(v));
        // The page opens a second session to change options without a break, and
        // names those it already has.
        let own = |id: &String| value("with").is_some_and(|w| w.split(',').any(|w| w == id));
        let (mut cfg, pace) = self.live_plan(wish, want);
        let mut all = self.streams.lock().unwrap();
        if all.len() >= MAX_STREAMS {
            return problem("503 Service Unavailable", "too many people are listening right now");
        }
        if !all.keys().all(own) {
            // The plans are for one listener at a time.
            cfg.size = Size::Small;
            cfg.strong = false;
        }
        let quality = stats::model(&cfg);
        let id = new_id();
        let s = Session { remover: Mutex::new((self.engine.remover(cfg), Load::new(cfg))), touched: Mutex::new(Instant::now()) };
        all.insert(id.clone(), Arc::new(s));
        reply("201 Created", format!(
            "{{\"id\":{},\"rate\":{RATE},\"step\":{},\"maxStep\":{},\"buffer\":{},\"trail\":{},\"quality\":\"{quality}\"}}",
            json(&id), pace.step, cfg.max_step(), pace.buffer, cfg.delay()
        ))
    }

    /// 16-bit stereo in, the same number of samples out.
    fn stream(&self, c: &mut Conn, id: &str, left: &mut u64) -> io::Result<Reply> {
        let Some(s) = self.streams.lock().unwrap().get(id).cloned() else {
            return Ok(problem("404 Not Found", "this live session has ended"));
        };
        let max = Config::live().window as u64 * 4;
        if *left > max || !left.is_multiple_of(4) {
            return Ok(problem("400 Bad Request", "wrong amount of audio"));
        }
        let mut b = vec![0u8; *left as usize];
        c.read_exact(&mut b)?;
        *left = 0;
        let v = |b: &[u8]| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0;
        let x: Vec<Frame> = b.chunks_exact(4).map(|b| [v(b), v(&b[2..])]).collect();
        let mut y = Vec::with_capacity(x.len());
        *s.touched.lock().unwrap() = Instant::now();
        let (share, model) = {
            let mut s = s.remover.lock().unwrap();
            let (r, load) = &mut *s;
            let start = Instant::now();
            // A lighter setting may take less at once than the page was told.
            for x in x.chunks(r.cfg.max_step()) {
                r.step(x, &mut y);
            }
            let share = start.elapsed().as_secs_f32() * RATE as f32 / x.len().max(1) as f32;
            load.after_step(&mut r.cfg, share);
            (share, stats::model(&r.cfg))
        };
        *s.touched.lock().unwrap() = Instant::now();
        let body = y.iter().flatten().flat_map(|v| ((v * 32768.0).round() as i16).to_le_bytes()).collect();
        Ok(Reply { status: "200 OK", kind: "application/octet-stream", body, extra: format!("X-Load: {share:.3}\r\nX-Model: {model}\r\n") })
    }

    fn tidy(&self) {
        self.streams.lock().unwrap().retain(|_, s| s.touched.lock().unwrap().elapsed() < KEEP_STREAMS);
        self.jobs.lock().unwrap().retain(|_, j| {
            let keep = matches!(j.state, State::Waiting | State::Working) || j.touched.elapsed() < KEEP_JOBS;
            if !keep {
                Self::discard(j);
            }
            keep
        });
    }
}

/// `bytes=a-b` as a half-open range within `size`.
fn parse_range(v: &str, size: u64) -> Option<(u64, u64)> {
    let (a, b) = v.strip_prefix("bytes=")?.split_once('-')?;
    let (start, end) = match (a.trim(), b.trim()) {
        ("", n) => (size.saturating_sub(n.parse().ok()?), size),
        (a, "") => (a.parse().ok()?, size),
        (a, b) => (a.parse().ok()?, b.parse::<u64>().ok()?.checked_add(1)?.min(size)),
    };
    (start < end).then_some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bytes=0-", 10), Some((0, 10)));
        assert_eq!(parse_range("bytes=2-4", 10), Some((2, 5)));
        assert_eq!(parse_range("bytes=-3", 10), Some((7, 10)));
        assert_eq!(parse_range("bytes=5-99", 10), Some((5, 10)));
        for bad in ["bytes=10-", "bytes=4-2", "bytes=x-", "lines=1-2", "bytes=-0"] {
            assert_eq!(parse_range(bad, 10), None, "{bad}");
        }
    }

    #[test]
    fn names_survive_the_trip() {
        let n = "تجربة a%b.mp4";
        assert_eq!(percent_decode(&percent_encode(n)), n);
        assert_eq!(percent_decode("50%"), "50%");
        assert_eq!(json("a\"b\\\n"), "\"a\\\"b\\\\\\u000a\"");
    }

    #[test]
    fn ids_differ() {
        let ids: std::collections::HashSet<_> = (0..50).map(|_| new_id()).collect();
        assert!(ids.len() == 50 && ids.iter().all(|i| i.len() == 32));
    }
}
