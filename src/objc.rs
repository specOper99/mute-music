//! The few Objective-C functions with which macOS is asked for things that have
//! no other door.

use std::ffi::{c_char, c_void, CString};

pub type Id = *mut c_void;

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Id;
    pub fn objc_allocateClassPair(parent: Id, name: *const c_char, extra: usize) -> Id;
    pub fn objc_registerClassPair(class: Id);
    pub fn class_addMethod(class: Id, name: Id, code: *const c_void, types: *const c_char) -> i8;
    pub fn objc_autoreleasePoolPush() -> *mut c_void;
    pub fn objc_autoreleasePoolPop(pool: *mut c_void);
    pub fn objc_msgSend();
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {}

/// Sends a message: `send!(object, "name:", value => Type; Result)`.
macro_rules! send {
    ($to:expr, $name:literal $(, $v:expr => $t:ty)* ; $r:ty) => {{
        let f: extern "C" fn(Id, Id $(, $t)*) -> $r = std::mem::transmute(objc_msgSend as *const c_void);
        f($to, sel($name) $(, $v)*)
    }};
}
pub(crate) use send;

pub unsafe fn sel(name: &str) -> Id {
    sel_registerName(CString::new(name).unwrap().as_ptr())
}

/// Null if this macOS does not have the class.
pub unsafe fn class(name: &str) -> Id {
    objc_getClass(CString::new(name).unwrap().as_ptr())
}

pub unsafe fn text(s: &str) -> Id {
    let c = CString::new(s).unwrap();
    send!(class("NSString"), "stringWithUTF8String:", c.as_ptr() => *const c_char; Id)
}
