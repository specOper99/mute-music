//! Removes music from audio while keeping speech and sound effects.
#![allow(clippy::chunks_exact_to_as_chunks, clippy::too_many_arguments)]

pub mod fft;
#[cfg_attr(target_os = "macos", path = "metal.rs")]
pub mod gpu;
pub mod kernels;
pub mod net;
#[cfg(target_os = "macos")]
#[allow(dead_code)]
mod objc;
pub mod pool;
pub mod singing;
pub mod stream;
pub mod strong;
pub mod voice;
mod weights;
