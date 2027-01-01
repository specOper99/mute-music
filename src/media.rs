//! Cleaning audio and video files with the help of ffmpeg.

use crate::{filter, get, Engine, Res};
use mute_music::stream::{Config, RATE};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Container formats that may be opened. Leaves out playlist-like formats,
/// which could make ffmpeg read other files or network addresses.
const FORMATS: &str = "aac,ac3,aiff,amr,ape,asf,avi,caf,eac3,flac,flv,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,ogg,opus,wav,w64,wv";

/// Where ffmpeg or ffprobe is: the computer's own, or the one this program got.
fn find(name: &str) -> Option<PathBuf> {
    // Programs opened from the desktop of a Mac are not told of these places.
    let known = ["/opt/homebrew/bin", "/usr/local/bin"].map(|d| Path::new(d).join(name));
    let known = known.into_iter().find(|p| cfg!(target_os = "macos") && p.exists());
    known.or_else(|| get::in_path(name)).or_else(|| Some(get::tool(name)).filter(|p| p.is_file()))
}

/// Whether files can be cleaned.
pub fn ready() -> bool {
    ["ffmpeg", "ffprobe"].iter().all(|n| find(n).is_some())
}

fn tool(name: &str) -> Command {
    let mut c = Command::new(find(name).unwrap_or(name.into()));
    // No black window for each run.
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
    c.args(["-v", "error"]).stdin(Stdio::null());
    if name == "ffmpeg" {
        c.args(["-nostdin", "-y"]);
    }
    c
}

fn input(c: &mut Command, path: &Path) {
    // The file: prefix keeps names such as "http:x" or "-x" from being special.
    let mut p = std::ffi::OsString::from("file:");
    p.push(path);
    c.args(["-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS, "-i"]).arg(p);
}

pub struct Info {
    pub seconds: f64,
    pub video: bool,
    /// Whether the sound has a single channel.
    mono: bool,
}

pub fn probe(path: &Path) -> Res<Info> {
    let mut c = tool("ffprobe");
    c.args(["-show_entries", "format=duration:stream=codec_type,channels:stream_disposition=attached_pic", "-of", "flat"]);
    input(&mut c, path);
    let o = c.output().map_err(|e| format!("cannot run ffprobe ({e}). Cleaning files needs ffmpeg; get it with: mute-music get files"))?;
    let t = String::from_utf8_lossy(&o.stdout);
    if !o.status.success() {
        let why = String::from_utf8_lossy(&o.stderr);
        return Err(format!("this file cannot be read: {}", why.lines().last().unwrap_or("unknown format")).into());
    }
    let value = |key: &str| t.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=').map(|v| v.trim_matches('"')));
    let stream = |i: usize, k: &str| value(&format!("streams.stream.{i}.{k}"));
    let kinds = || (0..64).map_while(|i| stream(i, "codec_type").map(|k| (i, k)));
    let (sound, _) = kinds().find(|(_, k)| *k == "audio").ok_or("this file has no sound")?;
    Ok(Info {
        seconds: value("format.duration").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        video: kinds().any(|(i, k)| k == "video" && stream(i, "disposition.attached_pic") != Some("1")),
        mono: stream(sound, "channels") == Some("1"),
    })
}

/// `talk.mp4` becomes `talk.nomusic.mp4`; unusual audio formats become m4a.
pub fn output_name(input: &Path, video: bool) -> PathBuf {
    let ext = input.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let ext = match ext.as_str() {
        "mp4" | "mkv" | "mov" if video => ext.as_str(),
        "webm" if video => "webm",
        _ if video => "mkv",
        "mp3" | "flac" | "wav" | "ogg" | "opus" | "m4a" => ext.as_str(),
        _ => "m4a",
    };
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or("audio".into());
    input.with_file_name(format!("{stem}.nomusic.{ext}"))
}

fn audio_codec(out: &Path) -> &'static [&'static str] {
    match out.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "mp3" => &["-c:a", "libmp3lame", "-q:a", "2"],
        "flac" => &["-c:a", "flac"],
        "wav" => &["-c:a", "pcm_s16le"],
        "ogg" | "opus" | "webm" => &["-c:a", "libopus", "-b:a", "160k"],
        _ => &["-c:a", "aac", "-b:a", "192k"],
    }
}

/// Writes a copy of `src` without music. The picture is copied untouched.
/// `progress` gets the seconds done; setting `cancel` stops early.
pub fn clean(
    e: &Engine, cfg: Config, step: usize, src: &Path, dst: &Path, info: &Info, cancel: &AtomicBool,
    mut progress: impl FnMut(f64),
) -> Res<()> {
    let need = |e| format!("cannot run ffmpeg ({e}). Cleaning files needs it; get it with: mute-music get files");
    let mut c = tool("ffmpeg");
    input(&mut c, src);
    // Fill gaps, so sound that starts late or has holes stays in sync.
    let fill = "aresample=44100:async=1:first_pts=0";
    // ffmpeg makes a single channel 3 dB quieter when it puts it on two, so
    // raise it by as much before. The samples are floats: nothing is cut off.
    let sound = if info.mono { format!("{fill},volume=sqrt(2):precision=float") } else { fill.into() };
    c.args(["-map", "0:a:0", "-af", &sound, "-ac", "2", "-f", "f32le", "-"]);
    let mut dec = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(need)?;

    // Work under a temporary name, so a half-written file is never mistaken
    // for a finished one.
    let part = dst.with_file_name(format!(
        ".{}.part.{}", dst.file_stem().unwrap_or_default().to_string_lossy(),
        dst.extension().unwrap_or_default().to_string_lossy()
    ));
    let mut c = tool("ffmpeg");
    c.args(["-f", "f32le", "-ar", "44100", "-ac", "2", "-i", "pipe:0"]).stdin(Stdio::piped());
    input(&mut c, src);
    c.args(["-map", "0:a", "-map_metadata", "1"]);
    if info.video {
        c.args(["-map", "1:V", "-c:v", "copy"]);
        if dst.extension().is_some_and(|e| e == "mkv") {
            c.args(["-map", "1:s?", "-c:s", "copy"]);
        }
    }
    c.args(audio_codec(dst));
    if dst.extension().is_some_and(|e| e == "mp4" || e == "m4a" || e == "mov") {
        c.args(["-movflags", "+faststart"]);
    }
    let mut to = std::ffi::OsString::from("file:");
    to.push(&part);
    let mut enc = c.arg(to).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().map_err(need)?;

    struct Watch<'a, R>(R, &'a AtomicBool);
    impl<R: std::io::Read> std::io::Read for Watch<'_, R> {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            if self.1.load(Relaxed) {
                return Err(std::io::Error::other("cancelled"));
            }
            self.0.read(b)
        }
    }
    let from = Watch(dec.stdout.take().unwrap(), cancel);
    let r = filter(&mut e.remover(cfg), step, from, enc.stdin.take().unwrap(), |n| progress(n as f64 / RATE as f64));
    if r.is_err() {
        let _ = dec.kill();
    }
    if cancel.load(Relaxed) {
        let _ = enc.kill();
    }
    let (dec, enc) = (dec.wait_with_output()?, enc.wait_with_output()?);
    let fail = |what: &str, o: &std::process::Output| -> Res<()> {
        let _ = std::fs::remove_file(&part);
        let t = String::from_utf8_lossy(&o.stderr);
        Err(format!("{what}: {}", t.lines().last().unwrap_or("ffmpeg stopped")).into())
    };
    if cancel.load(Relaxed) {
        let _ = std::fs::remove_file(&part);
        return Err("cancelled".into());
    }
    if !enc.status.success() {
        return fail("could not write the result", &enc);
    }
    if !dec.status.success() {
        return fail("could not read the sound", &dec);
    }
    r?;
    std::fs::rename(&part, dst)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_results_sensibly() {
        // Windows puts its own sign between folders.
        let n = |i: &str, v| output_name(Path::new(i), v).to_string_lossy().replace('\\', "/");
        assert_eq!(n("/a/talk.mp4", true), "/a/talk.nomusic.mp4");
        assert_eq!(n("/a/talk.avi", true), "/a/talk.nomusic.mkv");
        assert_eq!(n("song.MP3", false), "song.nomusic.mp3");
        assert_eq!(n("voice.mp4", false), "voice.nomusic.m4a");
        assert_eq!(n("noext", false), "noext.nomusic.m4a");
    }
}
