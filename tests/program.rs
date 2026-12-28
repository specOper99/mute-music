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
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        s.write_all(format!("{head}\r\nHost: x\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes()).unwrap();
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

    let (code, r) = s.json(&format!("POST /api/stream {OK}"), b"");
    assert_eq!(code, 201);
    let at = format!("POST /api/stream/{} {OK}", field(&r, "id"));
    assert_eq!(s.ask(&at, &[0; 4 * 5000]), (200, vec![0; 4 * 5000]));
    assert_eq!(s.ask(&at, &[0; 4 * 5000 + 1]).0, 400);
    assert_eq!(s.ask(&at.replace("POST", "DELETE"), b"").0, 200);
    assert_eq!(s.ask(&at, &[0; 4]).0, 404);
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
