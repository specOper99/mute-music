//! Live mode for Windows 10 (version 2004) and newer, with nothing to install.
//!
//!   any app -> turned down very far -> this program -> the speakers
//!
//! Windows gives a program what all others play, but only with the volume that
//! each has in the mixer, and there is no way to silence them. So the others are
//! turned down until nothing can be heard, by the volume of their channels, which
//! the mixer does not show. What is captured is made louder by as much; it is
//! exact enough that nothing is lost.
//!
//! Windows remembers volumes. So whatever happens, they have to be put back: at
//! the end, by a second process if this one is killed (`guard`), and when the app
//! starts, in case the computer went off (`repair`).

use super::sound::{Boost, Notes, Queue, Resampler, Speaker, DOWN};
use super::{stop_with_parent, Feed, Work, STOP};
use crate::{opts::Opts, Res};
use mute_music::stream::RATE;
use std::ffi::c_void;
use std::os::windows::process::CommandExt;
use std::process::{Command, Stdio};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Handle = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Guid(u32, u16, u16, [u8; 8]);

/// A GUID as it is usually written.
const fn guid(a: u32, b: u16, c: u16, d: u16, e: u64) -> Guid {
    let (d, e) = (d.to_be_bytes(), e.to_be_bytes());
    Guid(a, b, c, [d[0], d[1], e[2], e[3], e[4], e[5], e[6], e[7]])
}

const DEVICE_ENUMERATOR: Guid = guid(0xBCDE0395, 0xE52F, 0x467C, 0x8E3D, 0xC4579291692E);
const I_UNKNOWN: Guid = guid(0, 0, 0, 0xC000, 0x46);
const I_AGILE: Guid = guid(0x94EA2B94, 0xE9CC, 0x49E0, 0xC0FF, 0xEE64CA8F5B90);
const I_DEVICE_ENUMERATOR: Guid = guid(0xA95664D2, 0x9614, 0x4F35, 0xA746, 0xDE8DB63617E6);
const I_AUDIO_CLIENT: Guid = guid(0x1CB9AD4C, 0xDBFA, 0x4C32, 0xB178, 0xC2F568A703B2);
const I_RENDER: Guid = guid(0xF294ACFC, 0x3146, 0x4483, 0xA7BF, 0xADDCA7C260E2);
const I_CAPTURE: Guid = guid(0xC8ADBD64, 0xE71E, 0x48A0, 0xA4DE, 0x185C395CD317);
const I_SESSION_MANAGER: Guid = guid(0x77AA99A0, 0x1BD6, 0x484F, 0x8BC7, 0x2C654C9A9B6F);
const I_SESSION: Guid = guid(0xBFB7FF88, 0x7239, 0x4FC9, 0x8FA2, 0x07C950BE9C6D);
const I_CHANNEL_VOLUME: Guid = guid(0x1C158861, 0xB533, 0x4B30, 0xB1CF, 0xE853E51C59B8);
const I_SESSION_NOTIFICATION: Guid = guid(0x641DD20B, 0x4D41, 0x49CC, 0xABA3, 0x174B9477BB08);
const I_ACTIVATED: Guid = guid(0x41D949AB, 0x9862, 0x444A, 0x80F6, 0xC261334DA5EB);

#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(zero: *const c_void, how: u32) -> i32;
    fn CoCreateInstance(class: *const Guid, outer: *const c_void, context: u32, id: *const Guid, to: *mut Handle) -> i32;
    fn CoTaskMemFree(p: *mut c_void);
    fn PropVariantClear(v: *mut Variant) -> i32;
}

#[link(name = "mmdevapi")]
extern "system" {
    fn ActivateAudioInterfaceAsync(path: *const u16, id: *const Guid, with: *const Variant, done: *mut c_void, operation: *mut Handle) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateEventW(security: *const c_void, manual: i32, set: i32, name: *const u16) -> Handle;
    fn CreateMutexW(security: *const c_void, owned: i32, name: *const u16) -> Handle;
    fn SetEvent(event: Handle) -> i32;
    fn WaitForSingleObject(object: Handle, ms: u32) -> u32;
    fn CloseHandle(object: Handle) -> i32;
    fn OpenProcess(access: u32, inherit: i32, id: u32) -> Handle;
    fn GetLastError() -> u32;
    fn GetCurrentThread() -> Handle;
    fn SetThreadPriority(thread: Handle, priority: i32) -> i32;
    fn SetConsoleCtrlHandler(f: extern "system" fn(u32) -> i32, add: i32) -> i32;
}

#[link(name = "advapi32")]
extern "system" {
    fn RegOpenKeyExW(key: isize, name: *const u16, options: u32, access: u32, to: *mut isize) -> i32;
    #[rustfmt::skip]
    fn RegEnumKeyExW(key: isize, index: u32, name: *mut u16, len: *mut u32, zero: *const c_void, class: *mut u16, class_len: *mut u32, time: *mut c_void) -> i32;
    fn RegQueryValueExW(key: isize, name: *const u16, zero: *const c_void, kind: *mut u32, data: *mut u8, len: *mut u32) -> i32;
    fn RegSetValueExW(key: isize, name: *const u16, zero: u32, kind: u32, data: *const u8, len: u32) -> i32;
    fn RegCloseKey(key: isize) -> i32;
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn check(what: &str, status: i32) -> Res<()> {
    if status >= 0 { Ok(()) } else { Err(format!("Windows could not {what} (error {status:08x})").into()) }
}

/// An object of Windows, released when dropped. Its functions are called by their
/// place in its table.
struct Com(Handle);

// SAFETY: all objects used here may be used from every thread, since all threads
// of this program share one apartment.
unsafe impl Send for Com {}

/// `call!(object, 3, value => Type, ...)` calls the function at place 3.
macro_rules! call {
    ($to:expr, $place:literal $(, $v:expr => $t:ty)*) => {{
        let this: Handle = $to;
        let table = *(this as *const *const *const c_void);
        let f: unsafe extern "system" fn(Handle $(, $t)*) -> i32 = std::mem::transmute(*table.add($place));
        f(this $(, $v)*)
    }};
}

impl Drop for Com {
    fn drop(&mut self) {
        // SAFETY: the object is ours; 2 is Release.
        unsafe { call!(self.0, 2) };
    }
}

impl Com {
    /// Runs `f`, which stores an object where it is told.
    fn get(what: &str, f: impl FnOnce(*mut Handle) -> i32) -> Res<Com> {
        let mut p = null_mut();
        check(what, f(&mut p))?;
        if p.is_null() { Err(format!("Windows could not {what}").into()) } else { Ok(Com(p)) }
    }

    fn cast(&self, id: &Guid) -> Res<Com> {
        // SAFETY: 0 is QueryInterface.
        Com::get("use a part of the sound system", |p| unsafe { call!(self.0, 0, id => *const Guid, p => *mut Handle) })
    }
}

fn number(f: impl FnOnce(*mut u32) -> i32) -> u32 {
    let mut n = 0;
    if f(&mut n) >= 0 { n } else { 0 }
}

fn string(f: impl FnOnce(*mut *mut u16) -> i32) -> String {
    let mut p = null_mut();
    if f(&mut p) < 0 || p.is_null() {
        return String::new();
    }
    // SAFETY: Windows gives a text that ends with zero and is ours to free.
    unsafe {
        let len = (0..).take_while(|&i| *p.add(i) != 0).count();
        let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, len));
        CoTaskMemFree(p.cast());
        s
    }
}

// ------------------------------------------------------------------- devices

struct Devices(Com);

struct Device(Com);

impl Devices {
    fn open() -> Res<Devices> {
        // SAFETY: plain calls. Every thread that comes here joins the shared apartment.
        unsafe {
            CoInitializeEx(null(), 0);
            Com::get("open the sound system", |p| CoCreateInstance(&DEVICE_ENUMERATOR, null(), 23, &I_DEVICE_ENUMERATOR, p)).map(Devices)
        }
    }

    /// All that can play now.
    fn all(&self) -> Vec<Device> {
        // SAFETY: EnumAudioEndpoints(render, active), GetCount, Item.
        unsafe {
            let Ok(list) = Com::get("list the output devices", |p| call!(self.0.0, 3, 0 => u32, 1 => u32, p => *mut Handle)) else { return vec![] };
            let n = number(|n| call!(list.0, 3, n => *mut u32));
            (0..n).filter_map(|i| Com::get("open an output device", |p| call!(list.0, 4, i => u32, p => *mut Handle)).ok().map(Device)).collect()
        }
    }

    /// The device asked for, or what the user has chosen in Windows.
    fn speakers(&self, wanted: Option<&str>) -> Res<Device> {
        match wanted {
            Some(w) => self.all().into_iter().find(|d| d.name() == w || d.id() == w).ok_or(format!("there is no output device called '{w}'").into()),
            // SAFETY: GetDefaultAudioEndpoint(render, console).
            None => Com::get("find an output device", |p| unsafe { call!(self.0.0, 4, 0 => u32, 0 => u32, p => *mut Handle) }).map(Device),
        }
    }
}

/// PROPVARIANT, as far as used here.
#[repr(C)]
struct Variant {
    kind: u16,
    zero: [u16; 3],
    /// A length for bytes; else the value itself.
    a: usize,
    b: usize,
}

impl Device {
    fn id(&self) -> String {
        // SAFETY: GetId.
        string(|p| unsafe { call!(self.0.0, 5, p => *mut *mut u16) })
    }

    fn name(&self) -> String {
        #[repr(C)]
        struct Key(Guid, u32);
        let key = Key(guid(0xA45C254E, 0xDF1C, 0x4EFD, 0x8020, 0x67D146A850E0), 14);
        // SAFETY: OpenPropertyStore, GetValue; kind 31 is a text.
        unsafe {
            let Ok(store) = Com::get("read a name", |p| call!(self.0.0, 4, 0 => u32, p => *mut Handle)) else { return String::new() };
            let mut v = Variant { kind: 0, zero: [0; 3], a: 0, b: 0 };
            let status = call!(store.0, 5, &key => *const Key, &mut v => *mut Variant);
            let mut name = String::new();
            if status >= 0 && v.kind == 31 && v.a != 0 {
                let p = v.a as *const u16;
                let len = (0..).take_while(|&i| *p.add(i) != 0).count();
                name = String::from_utf16_lossy(std::slice::from_raw_parts(p, len));
            }
            PropVariantClear(&mut v);
            name
        }
    }

    fn activate(&self, id: &Guid) -> Res<Com> {
        // SAFETY: Activate, without parameters.
        Com::get("open an output device", |p| unsafe { call!(self.0.0, 3, id => *const Guid, 23 => u32, null() => *const c_void, p => *mut Handle) })
    }
}

// ------------------------------------------------- the volume of other programs

/// Whether these are volumes that this program has set.
fn ours(v: &[f32]) -> bool {
    v.iter().any(|&v| v > 0.0) && v.iter().all(|&v| v <= DOWN * 1.001)
}

fn put_back(v: f32) -> f32 {
    let v = v / DOWN;
    if (v - 1.0).abs() < 1e-3 { 1.0 } else { v }
}

/// Turns one program down, or back up if `down` is false.
fn turn(session: &Com, down: bool) -> Res<()> {
    // SAFETY: GetProcessId of the session; then the functions of the channel volumes,
    // with lists of the length that Windows gives.
    unsafe {
        let control = session.cast(&I_SESSION)?;
        if number(|n| call!(control.0, 14, n => *mut u32)) == std::process::id() {
            return Ok(());
        }
        let volume = session.cast(&I_CHANNEL_VOLUME)?;
        let n = number(|n| call!(volume.0, 3, n => *mut u32));
        let mut v = vec![0.0f32; n as usize];
        if n == 0 {
            return Ok(());
        }
        check("read the volume of a program", call!(volume.0, 7, n => u32, v.as_mut_ptr() => *mut f32))?;
        if v.iter().all(|&v| v == 0.0) || ours(&v) == down {
            return Ok(());
        }
        v.iter_mut().for_each(|v| *v = if down { *v * DOWN } else { put_back(*v) });
        check("turn down a program", call!(volume.0, 6, n => u32, v.as_ptr() => *const f32, null() => *const c_void))
    }
}

/// Turns down every program on this device, or back up.
fn turn_all(manager: &Com, down: bool) -> Res<()> {
    // SAFETY: GetSessionEnumerator, GetCount, GetSession.
    unsafe {
        let list = Com::get("list the programs that play", |p| call!(manager.0, 5, p => *mut Handle))?;
        let mut done = Ok(());
        for i in 0..number(|n| call!(list.0, 3, n => *mut u32)) {
            if let Ok(s) = Com::get("open a program", |p| call!(list.0, 4, i => u32, p => *mut Handle)) {
                done = done.and(turn(&s, down));
            }
        }
        done
    }
}

/// An object of our own that Windows calls: for a new program, or when the
/// capture is ready. It lives as long as somebody uses it.
#[repr(C)]
struct Told {
    table: *const Table,
    users: AtomicU32,
    id: Guid,
    /// Set when called, if there is one.
    event: Handle,
}

#[repr(C)]
struct Table {
    query: unsafe extern "system" fn(*mut Told, *const Guid, *mut Handle) -> i32,
    add: unsafe extern "system" fn(*mut Told) -> u32,
    release: unsafe extern "system" fn(*mut Told) -> u32,
    called: unsafe extern "system" fn(*mut Told, Handle) -> i32,
}

unsafe extern "system" fn told_query(this: *mut Told, id: *const Guid, to: *mut Handle) -> i32 {
    if [I_UNKNOWN, I_AGILE, (*this).id].contains(&*id) {
        told_add(this);
        *to = this.cast();
        return 0;
    }
    *to = null_mut();
    0x80004002u32 as i32
}

unsafe extern "system" fn told_add(this: *mut Told) -> u32 {
    (*this).users.fetch_add(1, Relaxed) + 1
}

unsafe extern "system" fn told_release(this: *mut Told) -> u32 {
    let left = (*this).users.fetch_sub(1, AcqRel) - 1;
    if left == 0 {
        drop(Box::from_raw(this));
    }
    left
}

unsafe extern "system" fn told_ready(this: *mut Told, _: Handle) -> i32 {
    SetEvent((*this).event);
    0
}

/// Whether other programs are to be turned down now.
static TURN_DOWN: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn told_session(_: *mut Told, session: Handle) -> i32 {
    if TURN_DOWN.load(Acquire) && !session.is_null() {
        // The object belongs to the caller; it is not released here.
        let session = std::mem::ManuallyDrop::new(Com(session));
        let _ = turn(&session, true);
    }
    0
}

static READY: Table = Table { query: told_query, add: told_add, release: told_release, called: told_ready };
static SESSION: Table = Table { query: told_query, add: told_add, release: told_release, called: told_session };

impl Told {
    fn object(table: &'static Table, id: Guid, event: Handle) -> Com {
        Com(Box::into_raw(Box::new(Told { table, users: AtomicU32::new(1), id, event })).cast())
    }
}

/// Keeps every other program turned down until live mode ends.
fn keep_down() -> Res<()> {
    let devices = Devices::open()?;
    // Per device: its id, the part of Windows that knows its programs, and our object.
    let mut known: Vec<(String, Com, Com)> = vec![];
    let mut failures = 0;
    while !STOP.load(Relaxed) {
        let now = devices.all();
        let ids: Vec<String> = now.iter().map(Device::id).collect();
        known.retain(|(id, ..)| ids.contains(id));
        for (d, id) in now.iter().zip(ids) {
            if known.iter().any(|k| k.0 == id) {
                continue;
            }
            let Ok(manager) = d.activate(&I_SESSION_MANAGER) else { continue };
            let told = Told::object(&SESSION, I_SESSION_NOTIFICATION, null_mut());
            // SAFETY: RegisterSessionNotification, with an object that stays.
            unsafe { call!(manager.0, 6, told.0 => Handle) };
            known.push((id, manager, told));
        }
        // Also right after each start: another program may change volumes, and
        // Windows does not tell of new ones before it was asked once.
        let mut done = Ok(());
        for (_, manager, _) in &known {
            done = done.and(turn_all(manager, true));
        }
        failures = if done.is_ok() { 0 } else { failures + 1 };
        // A program that ends at this moment also gives an error, but not for long.
        if failures > 20 {
            return done;
        }
        std::thread::sleep(Duration::from_millis(if failures > 0 { 100 } else { 500 }));
    }
    for (_, manager, told) in &known {
        // SAFETY: UnregisterSessionNotification.
        unsafe { call!(manager.0, 7, told.0 => Handle) };
    }
    Ok(())
}

const REMEMBERED: &str = r"Software\Microsoft\Internet Explorer\LowRegistry\Audio\PolicyConfig\PropertyStore";
const VOLUMES: &str = "{219ED5A0-9CBF-4F3A-B927-37C9E5C5F14F}";

/// Volumes as Windows stores them: a head of 24 bytes, then one number for each
/// channel. Returns what to store instead if this program turned them down.
fn remembered(b: &[u8]) -> Option<Vec<u8>> {
    let v: Vec<f32> = b.get(24..)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    (b.len().is_multiple_of(4) && ours(&v)).then(|| b[..24].iter().copied().chain(v.iter().flat_map(|&v| put_back(v).to_le_bytes())).collect())
}

/// Puts back the volumes of programs that are closed now.
fn repair_remembered() {
    // SAFETY: plain calls, with buffers of the length given.
    unsafe {
        let mut all = 0;
        const CURRENT_USER: isize = 0x80000001u32 as i32 as isize;
        if RegOpenKeyExW(CURRENT_USER, wide(REMEMBERED).as_ptr(), 0, 0x20019, &mut all) != 0 {
            return;
        }
        let value = wide("4");
        for i in 0.. {
            let mut name = [0u16; 256];
            let mut len = 256;
            if RegEnumKeyExW(all, i, name.as_mut_ptr(), &mut len, null(), null_mut(), null_mut(), null_mut()) != 0 {
                break;
            }
            let path = wide(&format!("{}\\{VOLUMES}", String::from_utf16_lossy(&name[..len as usize])));
            let mut one = 0;
            if RegOpenKeyExW(all, path.as_ptr(), 0, 0x2001f, &mut one) != 0 {
                continue;
            }
            let (mut kind, mut data, mut len) = (0, [0u8; 1024], 1024);
            if RegQueryValueExW(one, value.as_ptr(), null(), &mut kind, data.as_mut_ptr(), &mut len) == 0 {
                if let Some(b) = remembered(&data[..len as usize]) {
                    RegSetValueExW(one, value.as_ptr(), 0, kind, b.as_ptr(), b.len() as u32);
                }
            }
            RegCloseKey(one);
        }
        RegCloseKey(all);
    }
}

/// Puts back every volume that live mode has changed, unless it runs now.
pub fn repair() {
    if let Ok(_only) = Only::get() {
        put_all_back();
    }
}

fn put_all_back() {
    if let Ok(devices) = Devices::open() {
        for d in devices.all() {
            let _ = d.activate(&I_SESSION_MANAGER).and_then(|m| turn_all(&m, false));
        }
    }
    // Windows stores a volume a moment after it was changed.
    std::thread::sleep(Duration::from_millis(300));
    repair_remembered();
}

/// Held by the one live mode that may run.
struct Only(Handle);

// SAFETY: a handle may be used and closed by every thread.
unsafe impl Send for Only {}

impl Only {
    fn get() -> Res<Only> {
        // SAFETY: plain calls.
        unsafe {
            let h = CreateMutexW(null(), 0, wide("Local\\mute-music-live").as_ptr());
            // Already there: 183.
            if GetLastError() == 183 || h.is_null() {
                CloseHandle(h);
                return Err("live mode is already running".into());
            }
            Ok(Only(h))
        }
    }
}

impl Drop for Only {
    fn drop(&mut self) {
        // SAFETY: opened in `get`.
        unsafe { CloseHandle(self.0) };
    }
}

/// `mute-music live-guard ID` waits for that process and then puts volumes back.
pub fn guard(o: &Opts) -> Res<()> {
    let id = o.args.first().and_then(|a| a.parse().ok()).ok_or("live-guard needs the number of a process")?;
    // SAFETY: only waits for the process.
    unsafe {
        let h = OpenProcess(0x0010_0000, 0, id);
        if !h.is_null() {
            WaitForSingleObject(h, u32::MAX);
            CloseHandle(h);
        }
    }
    repair();
    Ok(())
}

// --------------------------------------------------------- capture and playback

/// WAVEFORMATEX.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Format {
    tag: u16,
    channels: u16,
    rate: u32,
    bytes: u32,
    block: u16,
    bits: u16,
    more: u16,
}

struct Stream {
    client: Com,
    event: Handle,
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: Stop; the event is ours.
        unsafe {
            call!(self.client.0, 11);
            CloseHandle(self.event);
        }
    }
}

const FLOATS: u32 = 0x0004_0000;
const LOOPBACK: u32 = 0x0002_0000;

impl Stream {
    fn start(client: Com, flags: u32, length: i64, format: *const Format, service: &Guid) -> Res<(Stream, Com)> {
        // SAFETY: Initialize, SetEventHandle, GetService, Start; the format is valid.
        unsafe {
            let s = Stream { client, event: CreateEventW(null(), 0, 0, null()) };
            let c = s.client.0;
            check("start the sound", call!(c, 3, 0 => u32, FLOATS | flags => u32, length => i64, 0 => i64, format => *const Format, null() => *const c_void))?;
            check("start the sound", call!(c, 13, s.event => Handle))?;
            let service = Com::get("start the sound", |p| call!(c, 14, service => *const Guid, p => *mut Handle))?;
            Ok((s, service))
        }
    }

    fn go(&self) -> Res<()> {
        // SAFETY: Start.
        check("start the sound", unsafe { call!(self.client.0, 10) })
    }

    /// Waits until there is something to do.
    fn wait(&self) {
        // SAFETY: the event lives as long as this.
        unsafe { WaitForSingleObject(self.event, 200) };
    }
}

/// What all programs but this one play.
fn open_capture(rate: u32) -> Res<(Stream, Com)> {
    /// AUDIOCLIENT_ACTIVATION_PARAMS: capture of processes, all but this one and
    /// those it started.
    #[repr(C)]
    struct Params(u32, u32, u32);
    let params = Params(1, std::process::id(), 1);
    let with = Variant { kind: 65, zero: [0; 3], a: size_of::<Params>(), b: &params as *const _ as usize };
    let old = |e| format!("{e}. Removing music from everything needs Windows 10 version 2004 or newer");
    // SAFETY: the parameters live until the operation has ended; GetActivateResult.
    let client = unsafe {
        let event = CreateEventW(null(), 0, 0, null());
        let told = Told::object(&READY, I_ACTIVATED, event);
        let path = wide("VAD\\Process_Loopback");
        let operation = Com::get("listen to other programs", |p| ActivateAudioInterfaceAsync(path.as_ptr(), &I_AUDIO_CLIENT, &with, told.0, p)).map_err(old)?;
        if WaitForSingleObject(event, 10_000) != 0 {
            // The event stays open: it may still be set.
            return Err("Windows did not answer when asked for the sound of other programs".into());
        }
        let mut status = 0;
        let client = Com::get("listen to other programs", |p| call!(operation.0, 3, &mut status => *mut i32, p => *mut Handle));
        CloseHandle(event);
        check("listen to other programs", status).map_err(old)?;
        client?.cast(&I_AUDIO_CLIENT)?
    };
    let format = Format { tag: 3, channels: 2, rate, bytes: rate * 8, block: 8, bits: 32, more: 0 };
    // Other rates than that of the device are converted by Windows.
    let (s, c) = Stream::start(client, LOOPBACK | 0x8000_0000 | 0x0800_0000, 2_000_000, &format, &I_CAPTURE)?;
    s.go()?;
    Ok((s, c))
}

const CAPTURE_RATE: u32 = 48000;

/// Passes on what the others play until live mode ends.
fn capture(feed: &Feed) -> Res<()> {
    // SAFETY: only this thread is meant.
    unsafe { SetThreadPriority(GetCurrentThread(), 15) };
    let (mut boost, mut down) = (Boost::default(), Resampler::new(CAPTURE_RATE as f64, RATE as f64));
    let (mut piece, mut loud) = (vec![], vec![]);
    let mut failures = 0;
    let mut open = Some(open_capture(CAPTURE_RATE)?);
    while !STOP.load(Relaxed) {
        let Some((stream, from)) = &open else {
            // Starts again after the sound system of Windows did.
            std::thread::sleep(Duration::from_millis(500));
            match open_capture(CAPTURE_RATE) {
                Ok(o) => open = Some(o),
                Err(e) if failures > 60 => return Err(e),
                Err(_) => failures += 1,
            }
            continue;
        };
        stream.wait();
        loop {
            let (mut data, mut n, mut flags) = (null_mut::<[f32; 2]>(), 0u32, 0u32);
            // SAFETY: GetBuffer, ReleaseBuffer; the data has n samples of two channels.
            let status = unsafe {
                let status = call!(from.0, 3, &mut data => *mut *mut [f32; 2], &mut n => *mut u32, &mut flags => *mut u32, null_mut() => *mut u64, null_mut() => *mut u64);
                if status == 0 && n > 0 {
                    piece.clear();
                    // Marked as silent: 2.
                    if flags & 2 != 0 { piece.resize(n as usize, [0.0; 2]) } else { piece.extend_from_slice(std::slice::from_raw_parts(data, n as usize)) }
                    call!(from.0, 4, n => u32);
                }
                status
            };
            if status < 0 {
                open = None;
                break;
            }
            if n == 0 {
                failures = 0;
                break;
            }
            loud.clear();
            boost.run(&piece, &mut loud);
            feed.push(|to| down.run(&loud, 0.0, to));
        }
    }
    Ok(())
}

struct Playing {
    stream: Stream,
    to: Com,
    device: String,
    speaker: Speaker,
    channels: usize,
    size: u32,
}

fn open_speakers(d: &Device) -> Res<Playing> {
    let client = d.activate(&I_AUDIO_CLIENT)?;
    // SAFETY: GetMixFormat gives a format that is ours to free; GetBufferSize.
    unsafe {
        let mut f: *mut Format = null_mut();
        check("read the format of the output device", call!(client.0, 8, &mut f => *mut *mut Format))?;
        let format = *f;
        let started = Stream::start(client, 0, 600_000, f, &I_RENDER);
        CoTaskMemFree(f.cast());
        let (stream, to) = started?;
        if format.bits != 32 {
            return Err("the output device has a format that is not supported".into());
        }
        let size = number(|n| call!(stream.client.0, 4, n => *mut u32));
        let p = Playing { stream, to, device: d.id(), speaker: Speaker::new(format.rate as f64, true), channels: format.channels as usize, size };
        // Starts full of silence.
        let mut data: *mut f32 = null_mut();
        check("play", call!(p.to.0, 3, size => u32, &mut data => *mut *mut f32))?;
        check("play", call!(p.to.0, 4, size => u32, 2 => u32))?;
        p.stream.go()?;
        Ok(p)
    }
}

/// Plays the queue on the speakers until live mode ends.
fn play(wanted: Option<&str>, feed: &Feed, queue: &Mutex<Queue>, ready: impl Fn()) -> Res<()> {
    // SAFETY: only this thread is meant.
    unsafe { SetThreadPriority(GetCurrentThread(), 15) };
    let devices = Devices::open()?;
    let mut open = Some(open_speakers(&devices.speakers(wanted)?)?);
    ready();
    let mut looked = Instant::now();
    while !STOP.load(Relaxed) {
        if looked.elapsed() > Duration::from_millis(700) {
            looked = Instant::now();
            // Follows the user to other speakers.
            if let Ok(d) = devices.speakers(wanted) {
                if open.as_ref().is_none_or(|p| p.device != d.id()) {
                    open = open_speakers(&d).ok();
                }
            }
        }
        let Some(p) = &mut open else {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        p.stream.wait();
        // SAFETY: GetCurrentPadding, GetBuffer, ReleaseBuffer; the buffer has room for
        // n samples of all channels.
        let status = unsafe {
            let mut full = 0u32;
            let mut status = call!(p.stream.client.0, 6, &mut full => *mut u32);
            let n = p.size.saturating_sub(full);
            if status >= 0 && n > 0 {
                let mut data: *mut f32 = null_mut();
                status = call!(p.to.0, 3, n => u32, &mut data => *mut *mut f32);
                if status >= 0 {
                    let c = p.channels;
                    let all = std::slice::from_raw_parts_mut(data, n as usize * c);
                    all.fill(0.0);
                    let captured = feed.input.lock().unwrap().total;
                    p.speaker.play(&mut queue.lock().unwrap(), captured, n as usize, |i, x| match c {
                        1 => all[i] = (x[0] + x[1]) / 2.0,
                        _ => all[i * c..i * c + 2].copy_from_slice(&x),
                    });
                    status = call!(p.to.0, 4, n => u32, 0 => u32);
                }
            }
            status
        };
        if status < 0 {
            open = None;
        }
    }
    Ok(())
}

/// Set when everything is as it was before.
static ENDED: AtomicBool = AtomicBool::new(false);

extern "system" fn on_console(_: u32) -> i32 {
    STOP.store(true, Relaxed);
    // If the window is being closed, Windows ends the program after this.
    for _ in 0..45 {
        if ENDED.load(Relaxed) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    1
}

pub fn run(o: &Opts) -> Res<()> {
    // The app or a guard may just be putting volumes back.
    let start = Instant::now();
    let only = loop {
        match Only::get() {
            Err(_) if start.elapsed() < Duration::from_secs(3) => std::thread::sleep(Duration::from_millis(100)),
            other => break other?,
        }
    };
    // In case the computer went off while the others were turned down.
    put_all_back();
    let device = Devices::open()?.speakers(o.output.as_deref())?.name();
    let work = Work::prepare(o)?;
    // SAFETY: the handler only uses atomics.
    unsafe { SetConsoleCtrlHandler(on_console, 1) };
    stop_with_parent(o);
    Command::new(std::env::current_exe()?)
        .args(["live-guard", &std::process::id().to_string()])
        .creation_flags(0x0800_0000)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;

    println!("Sound goes to: {device}");
    let feed = Arc::new(Feed::default());
    let queue = Arc::new(Mutex::new(Queue::default()));
    let mut threads = vec![];
    type Job = Box<dyn FnOnce(&Feed) -> Res<()> + Send>;
    let mut start = |f: Job| {
        let feed = feed.clone();
        threads.push(std::thread::spawn(move || {
            if let Err(e) = f(&feed) {
                feed.end(e.to_string());
            }
        }));
    };
    start(Box::new(capture));
    let (q, wanted, delay) = (queue.clone(), o.output.clone(), work.saying("the picture of a video is not shifted"));
    start(Box::new(move |feed| {
        play(wanted.as_deref(), feed, &q, || {
            // Only now is there something to hear instead.
            TURN_DOWN.store(true, Release);
            println!("{delay}\nPress Ctrl+C to stop.");
        })
    }));
    start(Box::new(|_| {
        while !TURN_DOWN.load(Acquire) {
            if STOP.load(Relaxed) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        keep_down()
    }));
    let mut notes = Notes::new();
    let done = work.run(&feed, false, |out, next| {
        let captured = feed.input.lock().unwrap().total;
        let mut queue = queue.lock().unwrap();
        queue.send(out, next, captured);
        notes.look(&mut queue);
        Ok(())
    });
    STOP.store(true, Relaxed);
    TURN_DOWN.store(false, Release);
    for t in threads {
        let _ = t.join();
    }
    put_all_back();
    drop(only);
    ENDED.store(true, Relaxed);
    done?;
    println!("\nStopped.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembered_volumes_are_put_back() {
        let store = |v: &[f32]| [vec![4, 32], vec![0; 22], v.iter().flat_map(|v| v.to_le_bytes()).collect()].concat();
        assert_eq!(remembered(&store(&[DOWN, DOWN])), Some(store(&[1.0, 1.0])));
        assert_eq!(remembered(&store(&[1.0, 1.0])), None);
        assert_eq!(remembered(&store(&[0.0, 0.0])), None, "silent before us");
        assert_eq!(remembered(&store(&[0.5, 0.5])), None);
        assert_eq!(remembered(&[4, 32]), None);
        let b = remembered(&store(&[DOWN, DOWN * 0.5])).unwrap();
        assert!((f32::from_le_bytes([b[28], b[29], b[30], b[31]]) - 0.5).abs() < 1e-4);
    }
}
