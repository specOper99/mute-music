//! Removes music from audio while keeping speech and sound effects.
#![allow(clippy::chunks_exact_to_as_chunks, clippy::too_many_arguments)]

pub mod fft;
pub mod gpu;
pub mod kernels;
pub mod net;
pub mod pool;
pub mod singing;
pub mod stream;
pub mod strong;
pub mod voice;
mod weights;
