//! A tiny persistent thread pool with one operation: run `f(0..n)` in parallel.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

type Job = *const (dyn Fn(usize) + Sync);

struct State {
    epoch: u64,
    job: Option<(Job, usize)>,
    busy: usize,
    stop: bool,
}
// SAFETY: the raw job pointer is only used while `Pool::run` keeps the closure alive.
unsafe impl Send for State {}

struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
    next: AtomicUsize,
    /// The same as `epoch` and `busy` of the state, to look at without locking.
    epoch: AtomicU64,
    busy: AtomicUsize,
}

/// How long a thread stays awake for what comes next. Cleaning a moment of sound
/// takes some hundred jobs right after each other, and waking up takes about as
/// long as a small job.
const AWAKE: Duration = Duration::from_micros(200);

/// Waits a moment for `ready`, without sleeping.
fn soon(ready: impl Fn() -> bool) {
    let start = Instant::now();
    while !ready() && start.elapsed() < AWAKE {
        (0..32).for_each(|_| std::hint::spin_loop());
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    /// Serialises callers, so one pool can be shared between threads.
    turn: Mutex<()>,
}

impl Pool {
    /// `threads` counts the calling thread, so 1 means no extra threads.
    pub fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            state: Mutex::new(State { epoch: 0, job: None, busy: 0, stop: false }),
            start: Condvar::new(),
            done: Condvar::new(),
            next: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            busy: AtomicUsize::new(0),
        });
        let workers = (1..threads.max(1))
            .map(|_| {
                let s = shared.clone();
                std::thread::spawn(move || worker(&s))
            })
            .collect();
        Pool { shared, workers, turn: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() || n < 2 {
            return (0..n).for_each(f);
        }
        let _turn = self.turn.lock().unwrap();
        let s = &*self.shared;
        // SAFETY: only the lifetime is erased; this function does not return
        // before every worker has finished with the closure.
        let job: Job = unsafe { std::mem::transmute(f as *const (dyn Fn(usize) + Sync)) };
        {
            let mut st = s.state.lock().unwrap();
            s.next.store(0, Relaxed);
            st.epoch += 1;
            st.job = Some((job, n));
            st.busy = self.workers.len();
            s.busy.store(st.busy, Relaxed);
            s.epoch.store(st.epoch, Release);
        }
        s.start.notify_all();
        loop {
            let i = s.next.fetch_add(1, Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
        soon(|| s.busy.load(Acquire) == 0);
        let mut st = s.state.lock().unwrap();
        while st.busy > 0 {
            st = s.done.wait(st).unwrap();
        }
        st.job = None;
    }
}

fn worker(s: &Shared) {
    let mut seen = 0;
    loop {
        soon(|| s.epoch.load(Acquire) != seen);
        let (job, n) = {
            let mut st = s.state.lock().unwrap();
            loop {
                if st.stop {
                    return;
                }
                if st.epoch != seen {
                    if let Some(j) = st.job {
                        seen = st.epoch;
                        break j;
                    }
                }
                st = s.start.wait(st).unwrap();
            }
        };
        loop {
            let i = s.next.fetch_add(1, Relaxed);
            if i >= n {
                break;
            }
            // SAFETY: `Pool::run` keeps the closure alive until `busy` is 0.
            unsafe { (*job)(i) };
        }
        let mut st = s.state.lock().unwrap();
        st.busy -= 1;
        s.busy.store(st.busy, Release);
        if st.busy == 0 {
            s.done.notify_one();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().stop = true;
        self.shared.start.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// A buffer that parallel tasks write to in non-overlapping pieces.
pub struct Shards<'a, T>(*mut T, usize, std::marker::PhantomData<&'a mut [T]>);
// SAFETY: see `piece`; callers promise that pieces do not overlap.
unsafe impl<T: Send> Sync for Shards<'_, T> {}

impl<'a, T> Shards<'a, T> {
    pub fn new(x: &'a mut [T]) -> Self {
        Shards(x.as_mut_ptr(), x.len(), std::marker::PhantomData)
    }

    /// # Safety
    /// Pieces in use at the same time must not overlap.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn piece(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start + len <= self.1);
        std::slice::from_raw_parts_mut(self.0.add(start), len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_index_once() {
        let pool = Pool::new(4);
        for n in [0, 1, 2, 3, 100, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..50 {
                pool.run(n, &|i| {
                    hits[i].fetch_add(1, Relaxed);
                });
            }
            assert!(hits.iter().all(|h| h.load(Relaxed) == 50));
        }
    }
}
