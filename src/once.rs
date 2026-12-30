//! Makes sure that something runs only once. The system gives the lock back
//! however the program ends, so nothing is left behind that could block a start.

use std::fs::{File, OpenOptions, TryLockError};
use std::path::Path;

/// Held for as long as this lives. Empty if this place knows no locks.
pub struct Lock(#[allow(dead_code)] Option<File>);

/// None if another process has it.
pub fn lock(at: &Path) -> Option<Lock> {
    // Windows only locks files that are open for more than appending.
    let Ok(f) = OpenOptions::new().create(true).read(true).append(true).open(at) else { return Some(Lock(None)) };
    match f.try_lock() {
        Ok(()) => Some(Lock(Some(f))),
        Err(TryLockError::WouldBlock) => None,
        Err(TryLockError::Error(_)) => Some(Lock(None)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_gets_it_until_it_is_given_back() {
        let at = std::env::temp_dir().join(format!("mute-music-test-{}", std::process::id()));
        let first = lock(&at);
        assert!(first.is_some() && lock(&at).is_none());
        drop(first);
        assert!(lock(&at).is_some());
        let _ = std::fs::remove_file(at);
    }
}
