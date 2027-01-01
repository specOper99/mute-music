//! Tests of the finished program: files, raw audio and the web server.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const EXE: &str = env!("CARGO_BIN_EXE_mute-music");

fn have_ffmpeg() -> bool {
    let ok = Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success());
    if !ok {
        assert!(std::env::var_os("REQUIRE_FFMPEG").is_none(), "ffmpeg is not installed");
        eprintln!("skipped: ffmpeg is not installed");
    }
    ok
}

fn temp(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Three seconds of tones, optionally with a picture.
fn make(path: &Path, video: bool, sound: bool) {
    let mut c = Command::new("ffmpeg");
    c.args(["-v", "error", "-y"]);
    if video {
        c.args(["-f", "lavfi", "-i", "testsrc2=s=64x64:r=10:d=3"]);
    }
    if sound {
        c.args(["-f", "lavfi", "-i", "aevalsrc=0.2*sin(440*2*PI*t)+0.1*sin(660*2*PI*t):s=48000:d=3"]);
    }
    assert!(c.arg(path).status().unwrap().success());
}

#[test]
fn pipe_returns_as_much_as_it_gets() {
    let input = vec![0u8; 8 * 30_001];
    let mut p = Command::new(EXE).arg("pipe").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = p.stdin.take().unwrap();
    let n = input.len();
    std::thread::spawn(move || stdin.write_all(&input));
    assert_eq!(p.wait_with_output().unwrap().stdout.len(), n);
}

#[test]
fn cleans_files_and_protects_existing_ones() {
    if !have_ffmpeg() {
        return;
    }
    let d = temp("clean");
    let (video, silent, trick) = (d.join("a b.mp4"), d.join("silent.mp4"), d.join("trick.mp4"));
    make(&video, true, true);
    make(&silent, true, false);
    std::fs::write(&trick, "#EXTM3U\n/etc/hostname\n").unwrap();
    let run = |args: &[&str]| Command::new(EXE).current_dir(&d).arg("clean").args(args).output().unwrap();

    assert!(run(&["a b.mp4"]).status.success());
    assert!(d.join("a b.nomusic.mp4").exists());
    assert!(!run(&["a b.mp4"]).status.success(), "must not replace a result silently");
    assert!(run(&["a b.mp4", "--overwrite"]).status.success());
    let before = std::fs::read(&video).unwrap();
    assert!(!run(&["a b.mp4", "-o", "./a b.mp4", "--overwrite"]).status.success());
    assert_eq!(std::fs::read(&video).unwrap(), before, "the original must never change");
    for (f, why) in [("silent.mp4", "no sound"), ("trick.mp4", "cannot be read"), ("none.mp4", "cannot be read")] {
        let o = run(&[f]);
        assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains(why), "{f}: {o:?}");
    }
    let left: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|f| f.file_name()).collect();
    assert_eq!(left.len(), 4, "leftover files: {left:?}");
}

/// The loudness (root mean square) of the first channel, as it is in the file.
fn loudness(path: &Path, channels: usize) -> f64 {
    let o = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(path).args(["-f", "f32le", "-"]).output().unwrap();
    assert!(o.status.success(), "{o:?}");
    let first = o.stdout.chunks_exact(4 * channels).map(|b| f32::from_le_bytes(b[..4].try_into().unwrap()) as f64);
    let (n, sum) = first.fold((0, 0.0), |(n, sum), v| (n + 1, sum + v * v));
    (sum / n as f64).sqrt()
}

#[test]
fn copies_are_as_loud_as_the_original() {
    if !have_ffmpeg() {
        return;
    }
    let d = temp("loudness");
    for (name, channels) in [("one", 1), ("two", 2)] {
        // Nearly as loud as a file can be, so that raising it too far shows.
        let (src, dst) = (d.join(format!("{name}.wav")), d.join(format!("{name}.nomusic.wav")));
        let tone = vec!["0.95*sin(440*2*PI*t)"; channels].join("|");
        let tone = format!("aevalsrc={tone}:s=44100:d=3");
        assert!(Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", &tone]).arg(&src).status().unwrap().success());
        // With all of the music left in, the copy has to be the same.
        let o = Command::new(EXE).args(["clean", "--keep-music", "100"]).arg(&src).output().unwrap();
        assert!(o.status.success(), "{o:?}");
        let change = 20.0 * (loudness(&dst, 2) / loudness(&src, channels)).log10();
        assert!(change.abs() < 0.1, "{name}: {change:.2} dB");
    }
}

struct Server(Child, String);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Server {
    fn start(dir: &Path) -> Server {
        let mut c = Command::new(EXE)
            .args(["serve", "--port", "0", "--threads", "2"])
            .env("XDG_CACHE_HOME", dir)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(c.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let addr = line.split("http://").nth(1).unwrap().split(' ').next().unwrap().to_string();
        Server(c, addr)
    }

    fn ask(&self, head: &str, body: &[u8]) -> (u16, Vec<u8>) {
        let mut s = TcpStream::connect(&self.1).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(90))).unwrap();
        let host = if head.contains("\r\nHost:") { "" } else { "\r\nHost: x" };
        s.write_all(format!("{head}{host}\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes()).unwrap();
        let _ = s.write_all(body);
        let mut r = BufReader::new(s);
        let (mut status, mut len, mut line) = (0, 0, String::new());
        while r.read_line(&mut line).unwrap() > 0 && line != "\r\n" {
            if status == 0 {
                status = line.split(' ').nth(1).unwrap().parse().unwrap();
            }
            if let Some(n) = line.strip_prefix("Content-Length: ") {
                len = n.trim().parse().unwrap();
            }
            line.clear();
        }
        let mut b = vec![0; len];
        r.read_exact(&mut b).unwrap();
        (status, b)
    }

    fn json(&self, head: &str, body: &[u8]) -> (u16, String) {
        let (s, b) = self.ask(head, body);
        (s, String::from_utf8(b).unwrap())
    }
}

fn field<'a>(json: &'a str, name: &str) -> &'a str {
    json.split(&format!("\"{name}\":\"")).nth(1).unwrap().split('"').next().unwrap()
}

const OK: &str = "HTTP/1.1\r\nX-Mute-Music: 1";

#[test]
fn server_guards_and_streams() {
    let s = Server::start(&temp("stream"));
    let page = s.json("GET / HTTP/1.1", b"");
    assert!(page.0 == 200 && page.1.contains("<title>Mute Music"));
    assert_eq!(s.ask("POST /api/stream HTTP/1.1", b"").0, 403, "other websites must not get in");
    assert_eq!(s.ask("GET /../../etc/passwd HTTP/1.1", b"").0, 404);
    assert_eq!(s.ask("GET /api/jobs HTTP/1.1", b"").0, 404, "visitors must not see each other's files");

    let (code, r) = s.json(&format!("POST /api/stream {OK}"), b"");
    assert_eq!(code, 201);
    let at = format!("POST /api/stream/{} {OK}", field(&r, "id"));
    assert_eq!(s.ask(&at, &[0; 4 * 5000]), (200, vec![0; 4 * 5000]));
    assert_eq!(s.ask(&at, &[0; 4 * 5000 + 1]).0, 400);
    assert_eq!(s.ask(&at.replace("POST", "DELETE"), b"").0, 200);
    assert_eq!(s.ask(&at, &[0; 4]).0, 404);
}

#[test]
fn tab_options_take_effect() {
    let s = Server::start(&temp("options"));
    let open = |options: &str| {
        let (code, r) = s.json(&format!("POST /api/stream?{options} {OK}"), b"");
        assert_eq!(code, 201, "{options}: {r}");
        r
    };
    let number = |r: &str, name: &str| -> usize {
        r.split(&format!("\"{name}\":")).nth(1).unwrap().split([',', '}']).next().unwrap().parse().unwrap()
    };
    let close = |r: &str| assert_eq!(s.ask(&format!("DELETE /api/stream/{} {OK}", field(r, "id")), b"").0, 200);

    // A longer delay is used where the computer keeps up, and nonsense counts as the usual one.
    let [long, auto, odd] = ["4", "auto", "-3"].map(|d| {
        let r = open(&format!("quality=small&delay={d}"));
        assert_eq!(field(&r, "quality"), "small");
        close(&r);
        number(&r, "buffer") + number(&r, "trail")
    });
    // A computer too slow for a short delay takes what it needs.
    assert!(long > auto || auto > 44100 * 21 / 20, "{long} {auto}");
    assert_eq!(odd, auto);

    // Changing options keeps the quality; a second listener gets the light one.
    let first = open("sounds=all");
    let changed = open(&format!("sounds=voices&with={}", field(&first, "id")));
    assert_eq!(field(&changed, "quality"), field(&first, "quality"));
    assert_eq!(field(&open("sounds=all"), "quality"), "small");
}

#[test]
fn server_cleans_an_upload_and_forgets_it() {
    if !have_ffmpeg() {
        return;
    }
    let d = temp("jobs");
    make(&d.join("in.mp3"), false, true);
    let s = Server::start(&d);
    let head = format!("POST /api/jobs {OK}\r\nX-File-Name: ..%2F..%2Fmy%20talk.mp3");
    let (code, r) = s.json(&head, &std::fs::read(d.join("in.mp3")).unwrap());
    assert_eq!(code, 201, "{r}");
    let url = format!("/api/jobs/{}", field(&r, "id"));
    let start = Instant::now();
    let done = loop {
        let (_, r) = s.json(&format!("GET {url} HTTP/1.1"), b"");
        match field(&r, "state") {
            "done" => break r,
            "failed" => panic!("{r}"),
            _ => assert!(start.elapsed() < Duration::from_secs(200), "{r}"),
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(field(&done, "name"), "my talk.nomusic.mp3");
    let (code, all) = s.ask(&format!("GET {url}/file HTTP/1.1"), b"");
    assert!(code == 200 && all.len() > 1000);
    let (code, part) = s.ask(&format!("GET {url}/file HTTP/1.1\r\nRange: bytes=100-199"), b"");
    assert_eq!((code, &part[..]), (206, &all[100..200]));
    assert_eq!(s.ask(&format!("DELETE {url} {OK}"), b"").0, 200);
    assert_eq!(s.ask(&format!("GET {url}/file HTTP/1.1"), b"").0, 404);
    let port = s.1.rsplit(':').next().unwrap();
    let left = std::fs::read_dir(d.join(format!("mute-music/serve-{port}"))).unwrap().count();
    assert_eq!(left, 0, "uploaded files must be deleted");
}

/// However many are started at the same moment, one stays, and one started while the
/// last one ends takes its place.
#[test]
fn only_one_app_wins_a_race() {
    let d = temp("race");
    let start = || {
        let mut c = Command::new(EXE);
        c.args(["app", "--hidden", "--port", "0", "--threads", "2"]).env("XDG_CONFIG_HOME", &d).env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent");
        c.stdout(Stdio::piped()).spawn().unwrap()
    };
    let first_line = |c: &mut Child| {
        let mut line = String::new();
        BufReader::new(c.stdout.take().unwrap()).read_line(&mut line).unwrap();
        line
    };
    let mut all: Vec<Child> = (0..6).map(|_| start()).collect();
    let mut running = vec![];
    for mut c in all.drain(..) {
        let line = first_line(&mut c);
        if let Some(a) = line.trim().split("http://").nth(1) {
            running.push(Server(c, a.trim_end_matches('/').to_string()));
        } else {
            assert!(line.contains("already running"), "{line}");
            assert!(c.wait().unwrap().success());
        }
    }
    assert_eq!(running.len(), 1);

    let old = &running[0];
    assert_eq!(old.ask(&format!("POST /api/app/quit {OK}\r\nHost: {}", old.1), b"").0, 200);
    let mut next = start();
    let line = first_line(&mut next);
    let _next = Server(next, String::new());
    assert!(line.contains("in the background"), "{line}");
}

/// The app waits in the background, remembers what was chosen, and runs only once.
#[test]
fn app_stays_and_runs_only_once() {
    let d = temp("app");
    let command = || {
        let mut c = Command::new(EXE);
        // Not on the taskbar of whoever runs the tests.
        c.args(["app", "--hidden", "--port", "0", "--threads", "2"]).env("XDG_CONFIG_HOME", &d).env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent");
        c
    };
    let mut c = command().stdout(Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    BufReader::new(c.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let address = line.trim().split("http://").nth(1).unwrap().trim_end_matches('/').to_string();
    let mut app = Server(c, address);
    let ask = |app: &Server, what: &str| app.json(&format!("{what} {OK}\r\nHost: {}", app.1), b"");

    assert_eq!(app.ask("GET /api/app HTTP/1.1", b"").0, 403, "another name for this computer must not work");
    assert_eq!(app.ask(&format!("POST /api/app/quit HTTP/1.1\r\nHost: {}", app.1), b"").0, 403, "other websites must not get in");
    let (code, r) = ask(&app, "POST /api/app?quality=small&keep=20&delay=2&lang=ar");
    assert_eq!((code, field(&r, "quality"), field(&r, "lang"), field(&r, "state")), (200, "small", "ar", "off"), "{r}");
    let (_, r) = ask(&app, "GET /api/app?after=0");
    assert!(r.contains("\"samples\":[]") && r.contains("\"since\":null"), "{r}");
    assert_eq!(ask(&app, "GET /api/jobs"), (200, "[]".into()));
    let again = command().output().unwrap();
    assert!(String::from_utf8_lossy(&again.stdout).contains("already running"));

    assert_eq!(ask(&app, "POST /api/app/quit").0, 200);
    let start = Instant::now();
    while app.0.try_wait().unwrap().is_none() {
        assert!(start.elapsed() < Duration::from_secs(20), "the app does not end");
        std::thread::sleep(Duration::from_millis(50));
    }
    let kept = std::fs::read_to_string(d.join("mute-music/settings")).unwrap();
    assert!(kept.contains("quality=small") && kept.contains("keep=20") && kept.contains("lang=ar"), "{kept}");
}

/// A server that stands in for the internet: knows some paths, each with a whole answer.
fn stand_in(pages: Vec<(&'static str, String)>) -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", l.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            let mut head = String::new();
            let mut r = BufReader::new(s.try_clone().unwrap());
            while r.read_line(&mut head).is_ok_and(|n| n > 2) {}
            let path = head.split(' ').nth(1).unwrap_or("");
            let page = pages.iter().find(|(p, _)| path.starts_with(p)).map_or("HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n", |(_, a)| a);
            let _ = s.write_all(page.as_bytes());
        }
    });
    address
}

/// What `get` does in a folder of its own, with the stand-in as the internet.
fn get(d: &Path, server: &str, exe: &Path, what: &str) -> (bool, String) {
    let o = Command::new(exe).args(["get", what]).env("XDG_DATA_HOME", d).env("MUTE_MUSIC_TEST_SERVER", server).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&[o.stdout, o.stderr].concat()).into())
}

#[test]
fn get_refuses_what_it_does_not_expect() {
    let d = temp("get");
    let wrong = "HTTP/1.0 200 OK\r\nContent-Length: 5\r\n\r\nwrong".to_string();
    let server = stand_in(vec![("/github.com/eugeneware/", wrong)]);
    let (ok, said) = get(&d, &server, EXE.as_ref(), "files");
    assert!(!ok && said.contains("not the expected file"), "{said}");
    assert_eq!(std::fs::read_dir(d.join("mute-music/tools")).unwrap().count(), 0, "nothing may stay");
    let (ok, said) = get(&d, "http://127.0.0.1:1", EXE.as_ref(), "files");
    assert!(!ok && said.contains("no connection"), "{said}");
    assert!(!get(&d, &server, EXE.as_ref(), "something").0);
}

/// Only on Linux: on a Mac there is an app around the program.
#[test]
#[cfg(target_os = "linux")]
fn update_changes_nothing_unless_all_is_well() {
    let d = temp("update");
    // Not this very file, which other tests use.
    let exe = d.join("program");
    std::fs::copy(EXE, &exe).unwrap();
    let to = |v: &str| ("/github.com/specOper99/mute-music/releases/latest", format!("HTTP/1.0 302 Found\r\nLocation: https://example.org/tag/v{v}\r\nContent-Length: 0\r\n\r\n"));
    for old in [env!("CARGO_PKG_VERSION"), "0.0.9"] {
        let (ok, said) = get(&d, &stand_in(vec![to(old)]), &exe, "update");
        assert!(ok && said.contains("newest version"), "{said}");
    }
    let zeros = "0".repeat(64);
    let sums = ["x64", "arm64"].map(|a| format!("{zeros}  mute-music-linux-{a}.tar.gz\n")).concat();
    let sums = format!("HTTP/1.0 200 OK\r\nContent-Length: {}\r\n\r\n{sums}", sums.len());
    let bad = "HTTP/1.0 200 OK\r\nContent-Length: 5\r\n\r\nwrong".to_string();
    let release = "/github.com/specOper99/mute-music/releases/download/v99.0.0/";
    let pages = vec![to("99.0.0"), ("/github.com/specOper99/mute-music/releases/download/v99.0.0/SHA256SUMS", sums), (release, bad)];
    let (ok, said) = get(&d, &stand_in(pages), &exe, "update");
    assert!(!ok && said.contains("nothing was changed"), "{said}");
    assert_eq!(std::fs::read(&exe).unwrap(), std::fs::read(EXE).unwrap());
    assert!(!d.join("program.new").exists());
}
