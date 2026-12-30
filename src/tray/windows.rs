//! The icon on Windows, through the system's own functions.

use super::{act, follow, icon, look, Item, Kind, QUIT};
use crate::app::App;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

type Handle = *mut c_void;

#[repr(C)]
struct WindowClass {
    style: u32,
    procedure: extern "system" fn(Handle, u32, usize, isize) -> isize,
    class_extra: i32,
    window_extra: i32,
    instance: Handle,
    icon: Handle,
    cursor: Handle,
    background: Handle,
    menu_name: *const u16,
    class_name: *const u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Point {
    x: i32,
    y: i32,
}

#[repr(C)]
struct Msg {
    window: Handle,
    message: u32,
    w: usize,
    l: isize,
    time: u32,
    at: Point,
    private: u32,
}

/// NOTIFYICONDATAW.
#[repr(C)]
struct IconData {
    size: u32,
    window: Handle,
    id: u32,
    flags: u32,
    message: u32,
    icon: Handle,
    tip: [u16; 128],
    state: u32,
    state_mask: u32,
    info: [u16; 256],
    version: u32,
    info_title: [u16; 64],
    info_flags: u32,
    guid: [u32; 4],
    balloon: Handle,
}

#[link(name = "user32")]
extern "system" {
    fn RegisterClassW(class: *const WindowClass) -> u16;
    fn RegisterWindowMessageW(name: *const u16) -> u32;
    #[rustfmt::skip]
    fn CreateWindowExW(ex: u32, class: *const u16, name: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: Handle, menu: Handle, instance: Handle, param: *const c_void) -> Handle;
    fn DefWindowProcW(window: Handle, message: u32, w: usize, l: isize) -> isize;
    fn GetMessageW(msg: *mut Msg, window: Handle, from: u32, to: u32) -> i32;
    fn DispatchMessageW(msg: *const Msg) -> isize;
    fn PostMessageW(window: Handle, message: u32, w: usize, l: isize) -> i32;
    fn CreateIcon(instance: Handle, w: i32, h: i32, planes: u8, bits: u8, and: *const u8, xor: *const u8) -> Handle;
    fn DestroyIcon(icon: Handle) -> i32;
    fn CreatePopupMenu() -> Handle;
    fn AppendMenuW(menu: Handle, flags: u32, id: usize, text: *const u16) -> i32;
    fn CheckMenuRadioItem(menu: Handle, first: u32, last: u32, chosen: u32, by: u32) -> i32;
    fn DestroyMenu(menu: Handle) -> i32;
    fn GetCursorPos(at: *mut Point) -> i32;
    fn SetForegroundWindow(window: Handle) -> i32;
    fn TrackPopupMenu(menu: Handle, flags: u32, x: i32, y: i32, zero: i32, window: Handle, area: *const c_void) -> i32;
}

#[link(name = "shell32")]
extern "system" {
    fn Shell_NotifyIconW(what: u32, data: *const IconData) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleW(name: *const u16) -> Handle;
}

const CLICKED: u32 = 0x8001;
const CHANGED: u32 = 0x8002;
const LEFT_UP: isize = 0x202;
const RIGHT_UP: isize = 0x205;
const MIDDLE_UP: isize = 0x208;
const ADD: u32 = 0;
const MODIFY: u32 = 1;
const DELETE: u32 = 2;

static APP: OnceLock<Arc<App>> = OnceLock::new();
/// The message Windows sends when the taskbar was started anew.
static TASKBAR: AtomicU32 = AtomicU32::new(0);

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn put(window: Handle, what: u32) -> bool {
    let Some(app) = APP.get() else { return false };
    let look = look(app);
    const SIZE: usize = 32;
    let picture = icon(SIZE, look.mark);
    let color: Vec<u8> = picture.iter().flat_map(|&[r, g, b, a]| [b, g, r, a]).collect();
    // One bit per dot, set where nothing is to be drawn.
    let clear: Vec<u8> = picture.chunks(8).map(|c| c.iter().fold(0, |m, p| m << 1 | (p[3] == 0) as u8)).collect();
    let mut tip = [0; 128];
    tip.iter_mut().zip(format!("Mute Music\n{}", look.tip()).encode_utf16().take(127)).for_each(|(t, c)| *t = c);
    // SAFETY: the pictures have the size given, and the structure is the one
    // Windows expects; both live until the calls return.
    unsafe {
        let icon = CreateIcon(null_mut(), SIZE as i32, SIZE as i32, 1, 32, clear.as_ptr(), color.as_ptr());
        let data = IconData {
            size: std::mem::size_of::<IconData>() as u32,
            window,
            id: 1,
            flags: 1 | 2 | 4,
            message: CLICKED,
            icon,
            tip,
            state: 0,
            state_mask: 0,
            info: [0; 256],
            version: 0,
            info_title: [0; 64],
            info_flags: 0,
            guid: [0; 4],
            balloon: null_mut(),
        };
        let done = Shell_NotifyIconW(what, &data) != 0;
        DestroyIcon(icon);
        done
    }
}

/// Makes a menu that Windows can show. Those inside it end with it.
///
/// # Safety
/// The result must be given to `DestroyMenu`.
unsafe fn make(items: &[Item]) -> Handle {
    let m = CreatePopupMenu();
    for i in items {
        // A single "&" would mark a key.
        let label = wide(&i.label.replace('&', "&&"));
        let grey = if i.usable { 0 } else { 1 };
        match &i.kind {
            Kind::Line => AppendMenuW(m, 0x800, 0, null()),
            Kind::Sub(inside) => AppendMenuW(m, 0x10 | grey, make(inside) as usize, label.as_ptr()),
            Kind::Check(true) => AppendMenuW(m, 8 | grey, i.id as usize, label.as_ptr()),
            _ => AppendMenuW(m, grey, i.id as usize, label.as_ptr()),
        };
        if i.kind == Kind::Pick(true) {
            // Shows a dot instead of a tick.
            CheckMenuRadioItem(m, i.id, i.id, i.id, 0);
        }
    }
    m
}

fn menu(window: Handle, app: &App) {
    let items = look(app).menu;
    let mut at = Point { x: 0, y: 0 };
    // SAFETY: plain calls; Windows copies the texts.
    let chosen = unsafe {
        let m = make(&items);
        GetCursorPos(&mut at);
        // Without this the menu would stay open after a click elsewhere.
        SetForegroundWindow(window);
        let right_to_left = if app.arabic() { 0x4000 } else { 0 };
        let chosen = TrackPopupMenu(m, 0x100 | 0x80 | right_to_left, at.x, at.y, 0, window, null());
        PostMessageW(window, 0, 0, 0);
        DestroyMenu(m);
        chosen as u32
    };
    if chosen == QUIT {
        put(window, DELETE);
    }
    act(app, chosen);
}

extern "system" fn procedure(window: Handle, message: u32, w: usize, l: isize) -> isize {
    match (APP.get(), message) {
        (Some(app), CLICKED) => match l & 0xffff {
            LEFT_UP => app.show(),
            RIGHT_UP => menu(window, app),
            MIDDLE_UP => app.toggle(),
            _ => {}
        },
        (_, CHANGED) => _ = put(window, MODIFY),
        (_, m) if m != 0 && m == TASKBAR.load(Relaxed) => _ = put(window, ADD),
        // SAFETY: passes on what Windows gave.
        _ => return unsafe { DefWindowProcW(window, message, w, l) },
    }
    0
}

pub fn run(app: Arc<App>) {
    let _ = APP.set(app.clone());
    let name = wide("mute-music");
    // SAFETY: the class name lives until the end of the function, which returns
    // only if there is no window.
    unsafe {
        TASKBAR.store(RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()), Relaxed);
        let instance = GetModuleHandleW(null());
        let class = WindowClass {
            style: 0,
            procedure,
            class_extra: 0,
            window_extra: 0,
            instance,
            icon: null_mut(),
            cursor: null_mut(),
            background: null_mut(),
            menu_name: null(),
            class_name: name.as_ptr(),
        };
        RegisterClassW(&class);
        // Never shown; it only receives the clicks on the icon.
        let window = CreateWindowExW(0, name.as_ptr(), name.as_ptr(), 0, 0, 0, 0, 0, null_mut(), null_mut(), instance, null());
        if window.is_null() || !put(window, ADD) {
            eprintln!("No icon in the taskbar: Windows did not accept it.");
        }
        if window.is_null() {
            return;
        }
        let to = window as usize;
        std::thread::spawn(move || {
            follow(&app, |_, _| {
                PostMessageW(to as Handle, CHANGED, 0, 0);
                true
            })
        });
        let mut m = std::mem::zeroed();
        while GetMessageW(&mut m, null_mut(), 0, 0) > 0 {
            DispatchMessageW(&m);
        }
    }
}
