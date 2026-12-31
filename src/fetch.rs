//! Downloads with the program that every system brings for that (curl, or wget),
//! and checks what arrived.

use crate::Res;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

/// The download that runs now.
static NOW: Mutex<Option<Child>> = Mutex::new(None);

/// Where to get `url` from. Tests have a server of their own on this computer.
fn address(url: &str) -> String {
    match test_server() {
        Some(s) => format!("{s}/{}", url.trim_start_matches("https://")),
        None => url.into(),
    }
}

fn test_server() -> Option<String> {
    let port: u16 = std::env::var("MUTE_MUSIC_TEST_SERVER").ok()?.strip_prefix("http://127.0.0.1:")?.parse().ok()?;
    Some(format!("http://127.0.0.1:{port}"))
}

/// A helper program that belongs to the system, without a window of its own.
pub fn helper(name: &str) -> Command {
    // Others may have put a program of the same name before it.
    #[cfg(windows)]
    let name = std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap_or("C:\\Windows".into())).join("System32").join(format!("{name}.exe"));
    let mut c = Command::new(name);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
    c.stdin(Stdio::null());
    c
}

fn curl() -> Command {
    let mut c = helper("curl");
    let only = if test_server().is_some() { "=http" } else { "=https" };
    c.args(["-sS", "--connect-timeout", "20", "--proto", only, "--proto-redir", only]);
    c
}

fn missing(e: io::Error) -> String {
    format!("cannot start the program for downloads ({e}). Install curl and try again")
}

/// Downloads to `to`, or what is still missing there. `far` gets the bytes so far.
pub fn get(url: &str, to: &Path, mut far: impl FnMut(u64)) -> Res<()> {
    let url = address(url);
    let mut c = curl();
    // Gives up if nearly nothing arrives for a minute.
    c.args(["-fL", "--retry", "3", "--speed-limit", "500", "--speed-time", "60", "-C", "-", "-o"]).arg(to).arg(&url);
    let quiet = |c: &mut Command| {
        c.stdout(Stdio::null()).stderr(Stdio::piped());
        // It must not go on alone if this program is ended.
        #[cfg(target_os = "linux")]
        return crate::live::spawn(c).map_err(|e| io::Error::other(e.to_string()));
        #[cfg(not(target_os = "linux"))]
        c.spawn()
    };
    let child = quiet(&mut c).or_else(|e| {
        let mut c = helper("wget");
        c.args(["-nv", "-c", "--tries=3", "--timeout=60", "-O"]).arg(to).arg(&url);
        quiet(&mut c).map_err(|_| e)
    });
    let mut child = child.map_err(missing)?;
    let mut said = child.stderr.take().unwrap();
    *NOW.lock().unwrap() = Some(child);
    let done = loop {
        std::thread::sleep(Duration::from_millis(150));
        far(to.metadata().map_or(0, |m| m.len()));
        if let Some(c) = NOW.lock().unwrap().as_mut() {
            if let Some(s) = c.try_wait()? {
                break s;
            }
        }
    };
    *NOW.lock().unwrap() = None;
    if !done.success() {
        let mut why = String::new();
        let _ = said.read_to_string(&mut why);
        return Err(format!("the download did not work: {}", reason(&why)).into());
    }
    Ok(())
}

/// Why curl or wget did not do it, in fewer words.
fn reason(said: &str) -> &str {
    let last = said.trim().lines().last().unwrap_or("it stopped").trim_start_matches("curl: ");
    match last.split(' ').next() {
        Some("(6)" | "(7)") => "there is no connection to the internet",
        Some("(23)") => "it could not be stored. Is the disk full?",
        _ => last,
    }
}

/// Ends the download that runs now. What has arrived stays, to continue later.
pub fn stop() {
    if let Some(mut c) = NOW.lock().unwrap().take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Downloads a file of known size and checksum to `to`. What does not fit is
/// thrown away.
pub fn get_exactly(url: &str, to: &Path, size: u64, sha: &str, mut far: impl FnMut(&str, u64)) -> Res<()> {
    let here = || to.metadata().map_or(0, |m| m.len());
    if here() > size {
        std::fs::remove_file(to)?;
    }
    if here() < size {
        get(url, to, |n| far("fetch", n))?;
    }
    far("check", 0);
    if here() != size || sha256(File::open(to)?)? != sha {
        let _ = std::fs::remove_file(to);
        return Err("what arrived is not the expected file, so it was thrown away. Try again later".into());
    }
    Ok(())
}

/// Where a web address leads to.
pub fn leads_to(url: &str) -> Res<String> {
    let url = address(url);
    let o = match curl().args(["-I", "-m", "30", &url]).output() {
        Ok(o) => o,
        Err(e) => helper("wget").args(["-S", "--spider", "--max-redirect=0", "--tries=1", "--timeout=30", &url]).env("LC_ALL", "C").output().map_err(|_| missing(e))?,
    };
    let said = [o.stdout, o.stderr].concat();
    let said = String::from_utf8_lossy(&said);
    let to = said.lines().filter_map(|l| l.trim().split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case("location"));
    match to {
        Some((_, to)) => Ok(to.trim().split(" [").next().unwrap().into()),
        None => Err(format!("cannot look for a new version: {}", reason(&said)).into()),
    }
}

/// The SHA-256 checksum, as usual in lower-case hexadecimal numbers.
pub fn sha256(mut from: impl Read) -> io::Result<String> {
    // Made from the first 32 bits behind the point of the cube roots of the first 64
    // primes, and of the square roots of the first 8.
    let primes = (2u64..).filter(|n| (2..*n).take_while(|d| d * d <= *n).all(|d| n % d != 0));
    let root = |p: u64, power: u32| {
        // The largest r with r^power <= p * 2^(32 * power).
        let (mut low, mut high) = (0u128, 1u128 << 36);
        while high - low > 1 {
            let r = (low + high) / 2;
            if r.pow(power) <= (p as u128) << (32 * power) { low = r } else { high = r }
        }
        low as u32
    };
    let k: Vec<u32> = primes.clone().take(64).map(|p| root(p, 3)).collect();
    let mut h: Vec<u32> = primes.take(8).map(|p| root(p, 2)).collect();
    let mut block = |b: &[u8]| {
        let mut w = [0u32; 64];
        for (w, b) in w.iter_mut().zip(b.chunks_exact(4)) {
            *w = u32::from_be_bytes(b.try_into().unwrap());
        }
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let a = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let b = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            w[i] = w[i - 16].wrapping_add(a).wrapping_add(w[i - 7]).wrapping_add(b);
        }
        let mut s: [u32; 8] = h[..].try_into().unwrap();
        for i in 0..64 {
            let [a, b, c, d, e, f, g, l] = s;
            let x = l
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add(e & f ^ !e & g)
                .wrapping_add(k[i])
                .wrapping_add(w[i]);
            let y = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add(a & b ^ a & c ^ b & c);
            s = [x.wrapping_add(y), a, b, c, d.wrapping_add(x), e, f, g];
        }
        h.iter_mut().zip(s).for_each(|(h, s)| *h = h.wrapping_add(s));
    };
    let (mut buffer, mut have, mut total) = (vec![0u8; 1 << 18], 0, 0u64);
    loop {
        let n = from.read(&mut buffer[have..])?;
        have += n;
        total += n as u64;
        if n == 0 {
            break;
        }
        let whole = have / 64 * 64;
        buffer[..whole].chunks_exact(64).for_each(&mut block);
        buffer.copy_within(whole..have, 0);
        have -= whole;
    }
    let mut end = buffer[..have].to_vec();
    end.push(0x80);
    end.resize((have + 9).div_ceil(64) * 64 - 8, 0);
    end.extend((total * 8).to_be_bytes());
    end.chunks_exact(64).for_each(&mut block);
    Ok(h.iter().map(|v| format!("{v:08x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksums_are_right() {
        // From the standard, FIPS 180-4.
        assert_eq!(sha256(&b""[..]).unwrap(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256(&b"abc"[..]).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let two = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(sha256(&two[..]).unwrap(), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(sha256(io::repeat(b'a').take(1_000_000)).unwrap(), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }
}
