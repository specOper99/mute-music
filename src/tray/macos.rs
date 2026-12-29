//! The icon in the menu bar of a Mac, through the system's own Objective-C
//! functions. Must run on the main thread.

use super::{icon, status, words};
use crate::app::{App, LIVE};
use crate::objc::*;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

#[link(name = "AppKit", kind = "framework")]
extern "C" {}

static APP: OnceLock<Arc<App>> = OnceLock::new();
static ITEM: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
static TARGET: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

extern "C" fn open(_: Id, _: Id, _: Id) {
    APP.get().inspect(|a| a.show());
}

extern "C" fn toggle(_: Id, _: Id, _: Id) {
    APP.get().inspect(|a| a.toggle());
}

extern "C" fn quit(_: Id, _: Id, _: Id) {
    if let Some(a) = APP.get() {
        a.quit()
    }
}

#[repr(C)]
struct Size {
    w: f64,
    h: f64,
}

/// The icon as an NSImage, with twice the dots for sharp screens.
unsafe fn picture(on: bool) -> Id {
    const DOTS: usize = 36;
    let rep = send!(class("NSBitmapImageRep"), "alloc"; Id);
    let rep = send!(rep, "initWithBitmapDataPlanes:pixelsWide:pixelsHigh:bitsPerSample:samplesPerPixel:hasAlpha:isPlanar:colorSpaceName:bytesPerRow:bitsPerPixel:",
        null_mut() => *mut *mut u8, DOTS as isize => isize, DOTS as isize => isize, 8 => isize, 4 => isize, 1 => i8, 0 => i8,
        text("NSDeviceRGBColorSpace") => Id, 4 * DOTS as isize => isize, 32 => isize; Id);
    if rep.is_null() {
        return rep;
    }
    let dots = send!(rep, "bitmapData"; *mut u8);
    for (i, [r, g, b, a]) in icon(DOTS, on).into_iter().enumerate() {
        // Colours already weakened by the opacity, as the system expects.
        let k = |c: u8| (c as u16 * a as u16 / 255) as u8;
        dots.add(4 * i).cast::<[u8; 4]>().write([k(r), k(g), k(b), a]);
    }
    let image = send!(class("NSImage"), "alloc"; Id);
    let image = send!(image, "initWithSize:", Size { w: 18.0, h: 18.0 } => Size; Id);
    send!(image, "addRepresentation:", rep => Id; ());
    send!(rep, "release"; ());
    image
}

/// Draws the icon and its menu as things are now.
extern "C" fn refresh(_: Id, _: Id, _: Id) {
    let Some(app) = APP.get() else { return };
    let (item, target) = (ITEM.load(Relaxed), TARGET.load(Relaxed));
    let on = app.is_on();
    // SAFETY: runs on the main thread, with objects made in `run` that stay.
    unsafe {
        let button = send!(item, "button"; Id);
        let image = picture(on || !LIVE);
        send!(button, "setImage:", image => Id; ());
        send!(image, "release"; ());
        send!(button, "setToolTip:", text(status(app.arabic(), on)) => Id; ());
        let menu = send!(class("NSMenu"), "new"; Id);
        let [a, b, c] = words(app.arabic());
        for (label, action) in [(a, "open:"), (b, "toggle:"), ("", ""), (c, "quit:")] {
            if action == "toggle:" && !LIVE {
                continue;
            }
            if action.is_empty() {
                send!(menu, "addItem:", send!(class("NSMenuItem"), "separatorItem"; Id) => Id; ());
                continue;
            }
            let line = send!(menu, "addItemWithTitle:action:keyEquivalent:", text(label) => Id, sel(action) => Id, text("") => Id; Id);
            send!(line, "setTarget:", target => Id; ());
            if action == "toggle:" {
                send!(line, "setState:", app.now().0.on as isize => isize; ());
            }
        }
        send!(item, "setMenu:", menu => Id; ());
        send!(menu, "release"; ());
    }
}

pub fn run(app: Arc<App>) {
    let _ = APP.set(app.clone());
    // SAFETY: called on the main thread; every message has the types its
    // documentation gives, and the objects kept in statics are never released.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let ns = send!(class("NSApplication"), "sharedApplication"; Id);
        // In the menu bar only, not in the Dock.
        send!(ns, "setActivationPolicy:", 1 => isize; i8);
        let c = objc_allocateClassPair(class("NSObject"), c"MuteMusicMenu".as_ptr(), 0);
        for (name, f) in [("open:", open as extern "C" fn(Id, Id, Id)), ("toggle:", toggle), ("quit:", quit), ("refresh:", refresh)] {
            class_addMethod(c, sel(name), f as *const c_void, c"v@:@".as_ptr());
        }
        objc_registerClassPair(c);
        let target = send!(c, "new"; Id);
        TARGET.store(target, Relaxed);
        let bar = send!(class("NSStatusBar"), "systemStatusBar"; Id);
        let item = send!(bar, "statusItemWithLength:", -1.0 => f64; Id);
        if item.is_null() {
            eprintln!("No icon in the menu bar: macOS did not accept it.");
            return;
        }
        ITEM.store(send!(item, "retain"; Id), Relaxed);
        refresh(null_mut(), null_mut(), null_mut());
        objc_autoreleasePoolPop(pool);
        let to = target as usize;
        std::thread::spawn(move || {
            let mut version = 0;
            loop {
                version = app.wait(version);
                // The icon may only be touched on the main thread.
                let pool = objc_autoreleasePoolPush();
                send!(to as Id, "performSelectorOnMainThread:withObject:waitUntilDone:", sel("refresh:") => Id, null_mut() => Id, 0 => i8; ());
                objc_autoreleasePoolPop(pool);
            }
        });
        send!(ns, "run"; ());
    }
}
