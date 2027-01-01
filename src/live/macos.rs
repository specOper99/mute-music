//! Live mode for macOS 14.2 and newer, with nothing to install: a "tap" takes
//! what all other programs play and silences the original.
//!
//!   any app -> tap -> this program -> the speakers
//!
//! The tap and the speakers are put together as one private device. So both have
//! the same clock, and macOS removes everything if this program dies.
//!
//! Without permission a tap brings silence, and says nothing about it. So the
//! original is silenced only after the tap has brought some sound.

use super::sound::{Notes, Queue, Resampler, Speaker};
use super::{stop_on_signals, stop_with_parent, Feed, Work, STOP};
use crate::objc::*;
use crate::{opts::Opts, Res};
use mute_music::stream::{Frame, RATE};
use std::ffi::{c_char, c_void};
use std::os::fd::AsRawFd;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[repr(C)]
struct Address {
    what: u32,
    scope: u32,
    element: u32,
}

#[repr(C)]
struct Buffer {
    channels: u32,
    bytes: u32,
    data: *mut f32,
}

/// AudioBufferList; more buffers follow the first.
#[repr(C)]
struct Buffers {
    count: u32,
    first: [Buffer; 1],
}

impl Buffers {
    /// The channels as (first sample, distance between samples, samples).
    unsafe fn channels<'a>(this: *const Buffers) -> impl Iterator<Item = (*mut f32, usize, usize)> + 'a {
        let all = if this.is_null() { &[] } else { std::slice::from_raw_parts((*this).first.as_ptr(), (*this).count as usize) };
        all.iter().filter(|b| !b.data.is_null() && b.channels > 0).flat_map(|b| {
            let c = b.channels as usize;
            (0..c).map(move |i| (b.data.add(i), c, b.bytes as usize / 4 / c))
        })
    }
}

type Callback = unsafe extern "C" fn(u32, *const c_void, *const Buffers, *const c_void, *mut Buffers, *const c_void, *mut c_void) -> i32;

#[link(name = "CoreAudio", kind = "framework")]
extern "C" {
    fn AudioObjectGetPropertyData(id: u32, at: *const Address, about_len: u32, about: *const c_void, len: *mut u32, to: *mut c_void) -> i32;
    fn AudioObjectGetPropertyDataSize(id: u32, at: *const Address, about_len: u32, about: *const c_void, len: *mut u32) -> i32;
    fn AudioObjectSetPropertyData(id: u32, at: *const Address, about_len: u32, about: *const c_void, len: u32, from: *const c_void) -> i32;
    fn AudioHardwareCreateAggregateDevice(description: Id, id: *mut u32) -> i32;
    fn AudioHardwareDestroyAggregateDevice(id: u32) -> i32;
    fn AudioDeviceCreateIOProcID(id: u32, f: Callback, with: *mut c_void, proc: *mut *mut c_void) -> i32;
    fn AudioDeviceDestroyIOProcID(id: u32, proc: *mut c_void) -> i32;
    fn AudioDeviceStart(id: u32, proc: *mut c_void) -> i32;
    fn AudioDeviceStop(id: u32, proc: *mut c_void) -> i32;
}

extern "C" {
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    fn flock(file: i32, how: i32) -> i32;
}

const SYSTEM: u32 = 1;
const DEFAULT_OUTPUT: &[u8; 4] = b"dOut";
const DEVICES: &[u8; 4] = b"dev#";
const PROCESSES: &[u8; 4] = b"prs#";
const PROCESS_OF: &[u8; 4] = b"id2p";
const PLAYS: &[u8; 4] = b"piro";
const NAME: &[u8; 4] = b"lnam";
const UID: &[u8; 4] = b"uid ";
const SAMPLE_RATE: &[u8; 4] = b"nsrt";
const STREAMS: &[u8; 4] = b"stm#";
const STREAMS_USED: &[u8; 4] = b"suse";
const DESCRIPTION: &[u8; 4] = b"tdsc";
const BUFFER: &[u8; 4] = b"fsiz";
const BUFFER_RANGE: &[u8; 4] = b"fsz#";
const SILENCE_WHILE_TAPPED: isize = 2;

fn at(what: &[u8; 4], scope: &[u8; 4]) -> Address {
    Address { what: u32::from_be_bytes(*what), scope: u32::from_be_bytes(*scope), element: 0 }
}

fn check(what: &str, status: i32) -> Res<()> {
    if status == 0 { Ok(()) } else { Err(format!("macOS could not {what} (error {status})").into()) }
}

/// A property with one plain value. `T` must be what macOS stores there.
unsafe fn get<T: Copy>(id: u32, what: &[u8; 4], about: Option<i32>) -> Option<T> {
    let mut v = std::mem::MaybeUninit::<T>::zeroed();
    let mut len = size_of::<T>() as u32;
    let (n, p) = about.as_ref().map_or((0, null()), |a| (4, (a as *const i32).cast()));
    let status = AudioObjectGetPropertyData(id, &at(what, b"glob"), n, p, &mut len, v.as_mut_ptr().cast());
    (status == 0 && len as usize == size_of::<T>()).then(|| v.assume_init())
}

fn list(id: u32, what: &[u8; 4], scope: &[u8; 4]) -> Vec<u32> {
    let (at, mut len) = (at(what, scope), 0);
    // SAFETY: the list has the size macOS asked for.
    unsafe {
        if AudioObjectGetPropertyDataSize(id, &at, 0, null(), &mut len) != 0 {
            return vec![];
        }
        let mut v = vec![0u32; len as usize / 4];
        if AudioObjectGetPropertyData(id, &at, 0, null(), &mut len, v.as_mut_ptr().cast()) != 0 {
            return vec![];
        }
        v.truncate(len as usize / 4);
        v
    }
}

fn string(id: u32, what: &[u8; 4]) -> Option<String> {
    // SAFETY: these properties are strings, which the reader has to release.
    unsafe {
        let s = get::<Id>(id, what, None).filter(|s| !s.is_null())?;
        let c = send!(s, "UTF8String"; *const c_char);
        let text = (!c.is_null()).then(|| std::ffi::CStr::from_ptr(c).to_string_lossy().into_owned());
        send!(s, "release"; ());
        text
    }
}

/// The device to play through: the one asked for, or what the user has chosen in
/// macOS.
fn speakers(wanted: Option<&str>) -> Res<u32> {
    match wanted {
        Some(w) => list(SYSTEM, DEVICES, b"glob")
            .into_iter()
            .find(|&d| [NAME, UID].iter().any(|what| string(d, what).as_deref() == Some(w)))
            .ok_or(format!("there is no output device called '{w}'").into()),
        // SAFETY: the property is one device.
        None => unsafe { get::<u32>(SYSTEM, DEFAULT_OUTPUT, None) }.filter(|&d| d != 0).ok_or("no output device found".into()),
    }
}

fn sample_rate(device: u32) -> f64 {
    // SAFETY: the property is one f64.
    unsafe { get::<f64>(device, SAMPLE_RATE, None) }.unwrap_or(0.0)
}

/// Whether another program holds the speakers open.
fn others_play(me: u32) -> bool {
    // SAFETY: the property is one u32.
    list(SYSTEM, PROCESSES, b"glob").into_iter().any(|p| p != me && unsafe { get::<u32>(p, PLAYS, None) } == Some(1))
}

/// What the callback of the sound system works with.
struct Io {
    feed: Arc<Feed>,
    queue: Arc<Mutex<Queue>>,
    speaker: Speaker,
    /// None if the rates are the same.
    down: Option<Resampler>,
    piece: Vec<Frame>,
    shared: Arc<Shared>,
    /// The trial: never wait for another thread.
    inbox: Arc<Inbox>,
    trial: bool,
    waiting: Vec<Frame>,
    captured: u64,
    times: Times,
}

/// Cleaned sound that the speakers have not taken over yet.
#[derive(Default)]
struct Inbox {
    steps: Mutex<Vec<(Vec<Frame>, Vec<Frame>)>>,
    gaps: AtomicU32,
}

/// When each turn came and how long it took.
#[derive(Default)]
struct Times {
    first: Option<Instant>,
    last: Option<Instant>,
    input: f64,
    output: f64,
}

/// Turns in which something was unusual, in millionths of a second: when, time since
/// the one before, first lock, second lock, queue, playing, all, jump of the input and
/// of the output in samples.
static LOG: [[AtomicI64; 9]; 512] = [const { [const { AtomicI64::new(0) }; 9] }; 512];
static LOGGED: AtomicUsize = AtomicUsize::new(0);
/// Turns; longest time for each part; how often a lock took more than 0.1 ms.
static MOST: [AtomicI64; 7] = [const { AtomicI64::new(0) }; 7];

fn report() {
    let (mut seen, mut next) = (0, Instant::now() + Duration::from_secs(5));
    while !STOP.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(250));
        while seen < LOGGED.load(Acquire).min(LOG.len()) {
            println!("TURN {:?}", LOG[seen].each_ref().map(|v| v.load(Relaxed)));
            seen += 1;
        }
        if Instant::now() > next {
            println!("MOST {:?}", MOST.each_ref().map(|v| v.load(Relaxed)));
            next += Duration::from_secs(5);
        }
    }
}

#[derive(Default)]
struct Shared {
    /// The tap has brought sound, so there is permission.
    heard: AtomicBool,
    /// Another program plays, but nothing was heard yet.
    missed: AtomicBool,
    /// The original is silent, so the cleaned sound may play.
    open: AtomicBool,
    turns: AtomicU64,
}

/// Called by macOS for every few hundred samples.
unsafe extern "C" fn turn(_: u32, _: *const c_void, input: *const Buffers, input_time: *const c_void, output: *mut Buffers, output_time: *const c_void, with: *mut c_void) -> i32 {
    let began = Instant::now();
    let io = &mut *with.cast::<Io>();
    io.shared.turns.fetch_add(1, Relaxed);
    // The tap comes after what the device itself may record.
    let from: Vec<_> = Buffers::channels(input).collect();
    let open = io.shared.open.load(Acquire);
    if let [.., l, r] = from[..] {
        let n = l.2.min(r.2);
        let frame = |i: usize| [*l.0.add(i * l.1), *r.0.add(i * r.1)];
        if !open {
            if (0..n).any(|i| frame(i) != [0.0; 2]) {
                io.shared.heard.store(true, Release);
            }
        } else {
            io.piece.clear();
            io.piece.extend((0..n).map(frame));
            if io.trial {
                let before = io.waiting.len();
                match &mut io.down {
                    Some(d) => d.run(&io.piece, 0.0, &mut io.waiting),
                    None => io.waiting.extend_from_slice(&io.piece),
                }
                io.captured += (io.waiting.len() - before) as u64;
                io.feed.offer(&mut io.waiting);
            } else { match &mut io.down {
                Some(d) => io.feed.push(|to| d.run(&io.piece, 0.0, to)),
                None => io.feed.push(|to| to.extend_from_slice(&io.piece)),
            } }
        }
    }
    let pushed = Instant::now();
    let to: Vec<_> = Buffers::channels(output).collect();
    for &(p, step, n) in &to {
        (0..n).for_each(|i| *p.add(i * step) = 0.0);
    }
    if !open {
        return 0;
    }
    let captured = if io.trial { io.captured } else { io.feed.input.lock().unwrap().total };
    let looked = Instant::now();
    // In the trial nobody else has it.
    let mut queue = io.queue.lock().unwrap();
    if io.trial {
        if let Ok(mut steps) = io.inbox.steps.try_lock() {
            for (new, next) in steps.drain(..) {
                queue.send(new, next, captured);
            }
        }
        io.inbox.gaps.fetch_add(std::mem::take(&mut queue.gaps), Relaxed);
    }
    let got = Instant::now();
    let mut samples = 0;
    match to[..] {
        [(p, step, n)] => {
            samples = n;
            io.speaker.play(&mut queue, captured, n, |i, x| *p.add(i * step) = (x[0] + x[1]) / 2.0)
        }
        [l, r, ..] => {
            samples = l.2.min(r.2);
            io.speaker.play(&mut queue, captured, l.2.min(r.2), |i, x| {
                *l.0.add(i * l.1) = x[0];
                *r.0.add(i * r.1) = x[1];
            })
        }
        [] => {}
    }
    let (played, t) = (Instant::now(), &mut io.times);
    let us = |a: Instant, b: Instant| b.saturating_duration_since(a).as_micros() as i64;
    // AudioTimeStamp begins with the place in samples.
    let place = |p: *const c_void| if p.is_null() { 0.0 } else { *p.cast::<f64>() };
    let (input, output) = (place(input_time), place(output_time));
    if let (Some(first), Some(last)) = (t.first, t.last) {
        let all = us(began, played);
        let line = [us(first, began), us(last, began), us(began, pushed), us(pushed, looked), us(looked, got), us(got, played), all,
            (input - t.input) as i64 - samples as i64, (output - t.output) as i64 - samples as i64];
        MOST[0].fetch_add(1, Relaxed);
        for (i, v) in line[2..7].iter().enumerate() {
            MOST[i + 1].fetch_max(*v, Relaxed);
        }
        MOST[6].fetch_add((line[2] + line[3] + line[4] > 100) as i64, Relaxed);
        if all > 2000 || line[1] > 1_600_000 * samples as i64 / 48000 || line[7] != 0 || line[8] != 0 {
            let i = LOGGED.load(Relaxed);
            if i < LOG.len() {
                LOG[i].iter().zip(line).for_each(|(to, v)| to.store(v, Relaxed));
                LOGGED.store(i + 1, Release);
            }
        }
    } else {
        t.first = Some(began);
    }
    (t.last, t.input, t.output) = (Some(began), input, output);
    0
}

/// A tap together with the speakers. Everything ends when it is dropped.
struct Tap {
    tap: u32,
    description: Id,
    both: u32,
    proc: *mut c_void,
    io: *mut Io,
    speakers: u32,
    rate: f64,
}

type CreateTap = unsafe extern "C" fn(Id, *mut u32) -> i32;
type DestroyTap = unsafe extern "C" fn(u32) -> i32;

/// A function that older versions of macOS do not have.
fn newer(name: &std::ffi::CStr) -> Res<*mut c_void> {
    // SAFETY: looks among all loaded libraries (RTLD_DEFAULT).
    let f = unsafe { dlsym(-2isize as *mut c_void, name.as_ptr()) };
    if f.is_null() {
        return Err("removing music from everything needs macOS 14.2 or newer. Files and browser tabs work on this Mac too".into());
    }
    Ok(f)
}

impl Tap {
    fn new(speakers: u32, me: u32, feed: &Arc<Feed>, queue: &Arc<Mutex<Queue>>, inbox: &Arc<Inbox>, shared: &Arc<Shared>) -> Res<Tap> {
        let rate = sample_rate(speakers);
        let uid = string(speakers, UID).ok_or("the output device is gone")?;
        let mut t = Tap { tap: 0, description: null_mut(), both: 0, proc: null_mut(), io: null_mut(), speakers, rate };
        // SAFETY: every message and function has the types its documentation gives;
        // what is made here is released in `drop`, also after an error.
        unsafe {
            let create: CreateTap = std::mem::transmute(newer(c"AudioHardwareCreateProcessTap")?);
            let pool = objc_autoreleasePoolPush();
            let done = (|| {
                let number = |v: isize| send!(class("NSNumber"), "numberWithInteger:", v => isize; Id);
                let array = |v: Id| send!(class("NSArray"), "arrayWithObject:", v => Id; Id);
                let dictionary = |pairs: &[(&str, Id)]| {
                    let d = send!(class("NSMutableDictionary"), "dictionary"; Id);
                    for &(k, v) in pairs {
                        send!(d, "setObject:forKey:", v => Id, text(k) => Id; ());
                    }
                    d
                };
                let d = send!(class("CATapDescription"), "alloc"; Id);
                let d = send!(d, "initStereoGlobalTapButExcludeProcesses:", array(number(me as isize)) => Id; Id);
                t.description = d;
                send!(d, "setName:", text("Mute Music") => Id; ());
                send!(d, "setPrivate:", 1 => i8; ());
                if shared.open.load(Relaxed) {
                    send!(d, "setMuteBehavior:", SILENCE_WHILE_TAPPED => isize; ());
                }
                check("listen to the other programs", create(d, &mut t.tap))?;
                let tap = send!(send!(d, "UUID"; Id), "UUIDString"; Id);
                let own = send!(send!(class("NSUUID"), "UUID"; Id), "UUIDString"; Id);
                let both = dictionary(&[
                    ("name", text("Mute Music")),
                    ("uid", own),
                    ("private", number(1)),
                    ("stacked", number(0)),
                    // The speakers give the clock.
                    ("master", text(&uid)),
                    ("subdevices", array(dictionary(&[("uid", text(&uid))]))),
                    ("taps", array(dictionary(&[("uid", tap), ("drift", number(1))]))),
                ]);
                check("connect to the output device", AudioHardwareCreateAggregateDevice(both, &mut t.both))?;
                // The tap joins a moment later.
                let own = list(speakers, STREAMS, b"inpt").len();
                let wait = Instant::now();
                while list(t.both, STREAMS, b"inpt").len() <= own {
                    if wait.elapsed() > Duration::from_secs(2) {
                        return Err("macOS did not connect the sound of the other programs".into());
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                let same = rate == RATE as f64;
                t.io = Box::into_raw(Box::new(Io {
                    feed: feed.clone(),
                    queue: queue.clone(),
                    speaker: Speaker::new(rate, false),
                    down: (!same).then(|| Resampler::new(rate, RATE as f64)),
                    piece: Vec::with_capacity(8192),
                    shared: shared.clone(),
                    inbox: inbox.clone(),
                    trial: trial(),
                    waiting: Vec::with_capacity(RATE),
                    captured: feed.input.lock().unwrap().total,
                    times: Times::default(),
                }));
                if std::env::var_os("MUTE_BIG").is_some() {
                    // Time for a computer that is late: 40 ms instead of 10.
                    let range = get::<[f64; 2]>(t.both, BUFFER_RANGE, None).unwrap_or([0.0, 0.0]);
                    let want = ((rate * 0.04) as u32).next_multiple_of(256).clamp(range[0] as u32, (range[1] as u32).max(range[0] as u32));
                    let status = AudioObjectSetPropertyData(t.both, &at(BUFFER, b"glob"), 0, null(), 4, (&want as *const u32).cast());
                    println!("BUFFER range {range:?}, asked for {want}, status {status}");
                }
                println!("BUFFER of {:?} samples", get::<u32>(t.both, BUFFER, None));
                check("use the output device", AudioDeviceCreateIOProcID(t.both, turn, t.io.cast(), &mut t.proc))?;
                if own > 0 {
                    // Leaves the microphone of a headset alone: opening it would also
                    // make Bluetooth headphones sound like a telephone.
                    let streams = own + 1;
                    let mut used = vec![0u32; 3 + streams];
                    (used.as_mut_ptr() as *mut *mut c_void).write_unaligned(t.proc);
                    used[2] = streams as u32;
                    used[2 + streams] = 1;
                    AudioObjectSetPropertyData(t.both, &at(STREAMS_USED, b"inpt"), 0, null(), 4 * used.len() as u32, used.as_ptr().cast());
                }
                check("start the output device", AudioDeviceStart(t.both, t.proc))
            })();
            objc_autoreleasePoolPop(pool);
            done?;
        }
        Ok(t)
    }

    /// Silences the original from now on.
    fn silence(&self) -> Res<()> {
        // SAFETY: the description is the one this tap was made from.
        unsafe {
            send!(self.description, "setMuteBehavior:", SILENCE_WHILE_TAPPED => isize; ());
            let d = &self.description as *const Id;
            check("silence the original", AudioObjectSetPropertyData(self.tap, &at(DESCRIPTION, b"glob"), 0, null(), size_of::<Id>() as u32, d.cast()))
        }
    }
}

impl Drop for Tap {
    fn drop(&mut self) {
        // SAFETY: only what was made is taken away, in the opposite order.
        unsafe {
            if !self.proc.is_null() {
                AudioDeviceStop(self.both, self.proc);
                AudioDeviceDestroyIOProcID(self.both, self.proc);
            }
            if self.both != 0 {
                AudioHardwareDestroyAggregateDevice(self.both);
            }
            if self.tap != 0 {
                if let Ok(f) = newer(c"AudioHardwareDestroyProcessTap") {
                    std::mem::transmute::<*mut c_void, DestroyTap>(f)(self.tap);
                }
            }
            if !self.description.is_null() {
                send!(self.description, "release"; ());
            }
            if !self.io.is_null() {
                // A last turn may still be running.
                std::thread::sleep(Duration::from_millis(100));
                drop(Box::from_raw(self.io));
            }
        }
    }
}

const ASK: &str = "Waiting for permission: answer the question of macOS. If there is none and something is playing, allow Mute Music under System Settings, Privacy & Security, Screen & System Audio Recording, and turn it on again.";

/// Tells the user if permission seems to be missing. macOS also makes a program
/// wait inside its functions while it shows the question.
fn ask(shared: &Shared) {
    let mut fine = Instant::now();
    while !shared.open.load(Relaxed) && !STOP.load(Relaxed) {
        if shared.turns.load(Relaxed) > 0 && !shared.missed.load(Relaxed) {
            fine = Instant::now();
        }
        if fine.elapsed() > Duration::from_secs(4) {
            return println!("{ASK}");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Keeps a tap on the current speakers until live mode ends.
fn keep(o: &Opts, feed: &Arc<Feed>, queue: &Arc<Mutex<Queue>>, inbox: &Arc<Inbox>, shared: &Arc<Shared>, ready: impl Fn()) -> Res<()> {
    let own = std::process::id() as i32;
    // SAFETY: the property is one u32, found by the number of a process.
    let me = unsafe { get::<u32>(SYSTEM, PROCESS_OF, Some(own)) }.filter(|&p| p != 0);
    // Without this it would hear itself.
    let me = me.ok_or("macOS does not know this program as one that plays sound")?;
    let mut tap: Option<Tap> = None;
    let (mut turns, mut moved, mut failures) = (0, Instant::now(), 0);
    while !STOP.load(Relaxed) {
        let now = speakers(o.output.as_deref());
        let same = |t: &Tap| now.as_ref().is_ok_and(|&s| s == t.speakers && sample_rate(s) == t.rate);
        let t = shared.turns.load(Relaxed);
        if t != turns {
            (turns, moved) = (t, Instant::now());
        }
        // Another device, another rate, or nothing moves any more, as after a sleep.
        if tap.as_ref().is_some_and(|t| !same(t)) || moved.elapsed() > Duration::from_secs(4) {
            tap = None;
            moved = Instant::now();
        }
        if tap.is_none() {
            match now.and_then(|s| Tap::new(s, me, feed, queue, inbox, shared)) {
                Ok(t) => (tap, moved, failures) = (Some(t), Instant::now(), 0),
                // A device that was just connected may need a moment.
                Err(e) if failures > 10 => return Err(e),
                Err(e) if turns == 0 && failures > 3 => return Err(e),
                Err(_) => failures += 1,
            }
        }
        if let Some(t) = tap.as_ref().filter(|_| !shared.open.load(Relaxed)) {
            if shared.heard.load(Acquire) && t.silence().is_ok() {
                shared.open.store(true, Release);
                ready();
            } else {
                // Newer systems refuse to silence others without permission.
                shared.missed.store(shared.heard.load(Acquire) || others_play(me), Relaxed);
            }
        }
        let pause = if shared.open.load(Relaxed) || tap.is_none() { 300 } else { 30 };
        std::thread::sleep(Duration::from_millis(pause));
    }
    Ok(())
}

fn trial() -> bool {
    std::env::var_os("MUTE_TRIAL").is_some()
}

pub fn run(o: &Opts) -> Res<()> {
    newer(c"AudioHardwareCreateProcessTap")?;
    // Two at a time would silence each other.
    let lock = std::fs::OpenOptions::new().create(true).append(true).open(std::env::temp_dir().join("mute-music-live"))?;
    // SAFETY: a lock on our own file, held until the program ends.
    if unsafe { flock(lock.as_raw_fd(), 2 | 4) } != 0 {
        return Err("live mode is already running".into());
    }
    let device = speakers(o.output.as_deref())?;
    let work = Work::prepare(o)?;
    stop_on_signals();
    stop_with_parent(o);
    println!("Sound goes to: {}", string(device, NAME).unwrap_or_default());
    println!("Listening. The music goes as soon as something plays. Press Ctrl+C to stop.");

    let feed = Arc::new(Feed::default());
    let queue = Arc::new(Mutex::new(Queue::default()));
    let shared = Arc::new(Shared::default());
    let inbox = Arc::new(Inbox::default());
    std::thread::spawn(report);
    let (o, f, q, s, b) = (o.clone(), feed.clone(), queue.clone(), shared.clone(), inbox.clone());
    let delay = work.saying("the picture of a video is not shifted");
    let tap = std::thread::spawn(move || {
        if let Err(e) = keep(&o, &f, &q, &b, &s, || println!("{delay}")) {
            f.end(e.to_string());
        }
    });
    std::thread::spawn(move || ask(&shared));
    let mut notes = Notes::new();
    let (trial, mut count) = (trial(), Queue::default());
    let done = work.run(&feed, false, |out, next| {
        if trial {
            inbox.steps.lock().unwrap().push((out, next));
            count.gaps += inbox.gaps.swap(0, Relaxed);
            notes.look(&mut count);
            return Ok(());
        }
        let captured = feed.input.lock().unwrap().total;
        let mut queue = queue.lock().unwrap();
        queue.send(out, next, captured);
        notes.look(&mut queue);
        Ok(())
    });
    STOP.store(true, Relaxed);
    // It may hang in a question that nobody answers. macOS removes the tap anyway
    // when the program ends.
    let end = Instant::now();
    while !tap.is_finished() && end.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(20));
    }
    done?;
    println!("\nStopped.");
    Ok(())
}
