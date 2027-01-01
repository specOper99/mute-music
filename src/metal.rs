//! Runs small compute programs on a Mac's graphics chip through Metal, which every
//! Mac has. It offers the rest of the program the same as `gpu.rs`, which does this
//! through Vulkan on the other systems. The programs are in `src/shaders/all.metal`.

use crate::objc::{objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_msgSend, sel, send, text, Id};
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_void, CStr};
use std::ptr::null_mut;
use std::time::{Duration, Instant};

type R = Result<(), String>;

#[link(name = "Metal", kind = "framework")]
extern "C" {
    /// The caller owns what it gives.
    fn MTLCreateSystemDefaultDevice() -> Id;
}

// Programs without windows need it to get a chip at all.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

/// `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size([usize; 3]);

/// `NSRange`: start and length.
#[repr(C)]
#[derive(Clone, Copy)]
struct Range([usize; 2]);

/// Where the sizes of a job go; its memory has the places before it.
const SIZES: usize = 8;
/// After this many jobs the chip gets what there is. So it starts early, and macOS
/// does not take a long piece of work for one that hangs.
const PART: usize = 64;

/// Runs code that may leave things behind for macOS to free.
fn tidy<T>(work: impl FnOnce() -> T) -> T {
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let r = work();
        objc_autoreleasePoolPop(pool);
        r
    }
}

unsafe fn free(thing: Id) {
    send!(thing, "release"; ())
}

unsafe fn words(s: Id) -> String {
    let c = if s.is_null() { std::ptr::null() } else { send!(s, "UTF8String"; *const c_char) };
    if c.is_null() { "no reason given".into() } else { CStr::from_ptr(c).to_string_lossy().into_owned() }
}

/// What an `NSError` says.
unsafe fn reason(e: Id) -> String {
    words(if e.is_null() { e } else { send!(e, "localizedDescription"; Id) })
}

/// Memory for the chip.
pub struct Buffer {
    handle: Id,
    /// Stands for its place, as an address would; `Recorder` finds the memory again.
    pub at: u64,
    /// Where this program finds it, if it can.
    here: *mut c_void,
    pub size: usize,
}

/// A program for the chip, and how many threads run together in one group of it.
#[derive(Clone, Copy)]
pub struct Program(Id, usize);

enum Step {
    Run { program: Program, memory: Vec<(Id, usize)>, sizes: Vec<u32>, groups: Size },
    Then,
    Copy { from: Id, to: Id, size: usize },
    Clear { memory: Id, size: usize },
}

/// A list of work for the chip that can run many times.
pub struct Tape(Vec<Step>);

pub struct Gpu {
    device: Id,
    queue: Id,
    library: Id,
    /// Address, size and handle of all memory.
    memory: RefCell<Vec<(u64, usize, Id)>>,
    next: Cell<u64>,
    programs: RefCell<Vec<Id>>,
    /// The work that was started and whose end nobody has seen yet.
    running: Vec<Id>,
    pub name: String,
    /// Whether the chip has instructions for matrices; they add up in full precision.
    pub matrix: Option<bool>,
}

// The cells are never used from two threads at once: `Gpu` is not `Sync`.
unsafe impl Send for Gpu {}
unsafe impl Send for Buffer {}
unsafe impl Send for Tape {}
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        tidy(|| unsafe { Self::open() })
    }

    unsafe fn open() -> Result<Gpu, String> {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            return Err("no graphics chip with Metal found".into());
        }
        // From here on `Gpu` frees everything.
        let mut g = Gpu {
            device,
            queue: send!(device, "newCommandQueue"; Id),
            library: null_mut(),
            memory: RefCell::default(),
            next: Cell::new(1 << 16),
            programs: RefCell::default(),
            running: vec![],
            name: words(send!(device, "name"; Id)),
            matrix: None,
        };
        if g.queue.is_null() {
            return Err(format!("{}: it takes no work", g.name));
        }
        let mut e: Id = null_mut();
        let source = text(include_str!("shaders/all.metal"));
        g.library = send!(device, "newLibraryWithSource:options:error:", source => Id, null_mut() => Id, &mut e => *mut Id; Id);
        if g.library.is_null() {
            return Err(format!("{}: macOS cannot prepare the programs: {}", g.name, reason(e)));
        }
        // `MTLGPUFamilyApple7`, the M1, was the first with matrices of 8 x 8.
        if send!(device, "supportsFamily:", 1007 => isize; i8) != 0 && g.multiplies_well() == Ok(true) {
            g.matrix = Some(true);
        }
        Ok(g)
    }

    /// Whether the chip's own matrices give the right answer, here and now.
    fn multiplies_well(&mut self) -> Result<bool, String> {
        let p = self.program(b"matmul32", true)?;
        let (rows, cols, inner) = (77, 80, 48);
        let half = |v: usize| [0, 0x3c00, 0x4000][v];
        let (x, y) = (|i: usize| i * 7 % 3, |i: usize| i * 5 % 11 % 3);
        let a = self.load(&(0..80 * inner).map(|i| half(x(i))).collect::<Vec<_>>())?;
        let b = self.load(&(0..inner * cols).map(|i| half(y(i))).collect::<Vec<_>>())?;
        let c = self.buffer(2 * rows * cols, true)?;
        let sizes = [rows, cols, inner, inner, cols, cols, 0, 0, 0].map(|v| v as u32);
        let tape = self.record(|r| r.run(p, &[a.at, b.at, c.at], &sizes, [2, 2, 1]))?;
        self.run(&tape)?;
        let good = c.half().iter().enumerate().all(|(i, &h)| {
            let sum: usize = (0..inner).map(|k| x(i / cols * inner + k) * y(k * cols + i % cols)).sum();
            let v = if h == 0 { 0.0 } else { (1.0 + (h & 1023) as f32 / 1024.0) * 2f32.powi((h >> 10) as i32 - 15) };
            v == sum as f32
        });
        [a, b, c].into_iter().for_each(|b| self.drop_buffer(b));
        self.drop_program(p);
        Ok(good)
    }

    /// Memory of `size` bytes, on the chip or, with `here`, where both can use it.
    pub fn buffer(&self, size: usize, here: bool) -> Result<Buffer, String> {
        let size = size.max(16);
        // `MTLResourceStorageModeShared` or `Private`.
        let mode = if here { 0 } else { 2 << 4 };
        unsafe {
            let handle = send!(self.device, "newBufferWithLength:options:", size => usize, mode => usize; Id);
            if handle.is_null() {
                return Err("the graphics chip has too little memory".into());
            }
            let at = self.next.get();
            self.next.set((at + size as u64).next_multiple_of(1 << 16) + (1 << 16));
            self.memory.borrow_mut().push((at, size, handle));
            let here = if here { send!(handle, "contents"; *mut c_void) } else { null_mut() };
            Ok(Buffer { handle, at, here, size })
        }
    }

    pub fn drop_buffer(&self, b: Buffer) {
        self.memory.borrow_mut().retain(|m| m.2 != b.handle);
        unsafe { free(b.handle) }
    }

    /// The program with this name. With `whole`, its groups are four of those that
    /// the chip runs together.
    pub fn program(&self, name: &[u8], whole: bool) -> Result<Program, String> {
        let name = std::str::from_utf8(name).unwrap();
        let threads = if whole { 128 } else { 64 };
        tidy(|| unsafe {
            let f = send!(self.library, "newFunctionWithName:", text(&format!("{name}_")) => Id; Id);
            if f.is_null() {
                return Err(format!("the program {name} is missing"));
            }
            let mut e: Id = null_mut();
            let p = send!(self.device, "newComputePipelineStateWithFunction:error:", f => Id, &mut e => *mut Id; Id);
            free(f);
            if p.is_null() {
                return Err(format!("the graphics chip cannot run the program {name}: {}", reason(e)));
            }
            self.programs.borrow_mut().push(p);
            let most = send!(p, "maxTotalThreadsPerThreadgroup"; usize);
            if most < threads || whole && send!(p, "threadExecutionWidth"; usize) != 32 {
                return Err(format!("the graphics chip runs too few threads together for {name}"));
            }
            Ok(Program(p, threads))
        })
    }

    /// Records work once, to `run` it as often as needed.
    pub fn record(&mut self, work: impl FnOnce(&Recorder)) -> Result<Tape, String> {
        let r = Recorder { gpu: self, steps: RefCell::default() };
        work(&r);
        Ok(Tape(r.steps.into_inner()))
    }

    /// Runs recorded work and waits for its end, but no longer than 20 s.
    pub fn run(&mut self, tape: &Tape) -> R {
        self.begin(tape)?;
        if self.finished(Duration::from_secs(20))? {
            return Ok(());
        }
        Err("the graphics chip does not answer".into())
    }

    /// Whether work was started whose end nobody has seen yet.
    pub fn running(&self) -> bool {
        !self.running.is_empty()
    }

    /// Starts recorded work. Only one piece of work may be running.
    pub fn begin(&mut self, tape: &Tape) -> R {
        assert!(!self.running());
        tidy(|| unsafe {
            // What is written down for the chip, and the jobs in it so far.
            let (mut list, mut jobs, mut count): (Id, Id, usize) = (null_mut(), null_mut(), 0);
            for step in &tape.0 {
                if list.is_null() {
                    list = send!(self.queue, "commandBuffer"; Id);
                    if list.is_null() {
                        return Err("the graphics chip takes no work".into());
                    }
                    self.running.push(send!(list, "retain"; Id));
                }
                match step {
                    Step::Run { program, memory, sizes, groups } => {
                        if jobs.is_null() {
                            // `MTLDispatchTypeConcurrent`: in any order, except for `Then`.
                            jobs = send!(list, "computeCommandEncoderWithDispatchType:", 1 => usize; Id);
                        }
                        send!(jobs, "setComputePipelineState:", program.0 => Id; ());
                        for (i, &(handle, offset)) in memory.iter().enumerate() {
                            send!(jobs, "setBuffer:offset:atIndex:", handle => Id, offset => usize, i => usize; ());
                        }
                        send!(jobs, "setBytes:length:atIndex:", sizes.as_ptr() => *const u32, 4 * sizes.len() => usize, SIZES => usize; ());
                        send!(jobs, "dispatchThreadgroups:threadsPerThreadgroup:", *groups => Size, Size([program.1, 1, 1]) => Size; ());
                        count += 1;
                    }
                    Step::Then if !jobs.is_null() && count >= PART => {
                        // What is in different lists waits for each other by itself.
                        send!(jobs, "endEncoding"; ());
                        send!(list, "commit"; ());
                        (list, jobs, count) = (null_mut(), null_mut(), 0);
                    }
                    // `MTLBarrierScopeBuffers`.
                    Step::Then if !jobs.is_null() => send!(jobs, "memoryBarrierWithScope:", 1 => usize; ()),
                    Step::Then => {}
                    Step::Copy { .. } | Step::Clear { .. } => {
                        if !jobs.is_null() {
                            send!(jobs, "endEncoding"; ());
                            jobs = null_mut();
                        }
                        let copies = send!(list, "blitCommandEncoder"; Id);
                        match step {
                            Step::Copy { from, to, size } => send!(copies, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", *from => Id, 0 => usize, *to => Id, 0 => usize, *size => usize; ()),
                            Step::Clear { memory, size } => send!(copies, "fillBuffer:range:value:", *memory => Id, Range([0, *size]) => Range, 0 => u8; ()),
                            _ => {}
                        }
                        send!(copies, "endEncoding"; ());
                    }
                }
            }
            if !jobs.is_null() {
                send!(jobs, "endEncoding"; ());
            }
            if !list.is_null() {
                send!(list, "commit"; ());
            }
            Ok(())
        })
    }

    /// Whether the work that was started has ended, waiting up to `most` for it.
    pub fn finished(&mut self, most: Duration) -> Result<bool, String> {
        let start = Instant::now();
        // `MTLCommandBufferStatusCompleted` is 4, `Error` is 5.
        let status = |list: Id| unsafe { send!(list, "status"; usize) };
        while self.running.iter().any(|&l| status(l) < 4) {
            let left = most.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Ok(false);
            }
            std::thread::sleep(left.min(Duration::from_micros(300)));
        }
        let bad = self.running.iter().find(|&&l| status(l) != 4);
        let r = bad.map_or(Ok(true), |&l| tidy(|| unsafe { Err(format!("the graphics chip failed: {}", reason(send!(l, "error"; Id)))) }));
        self.running.drain(..).for_each(|l| unsafe { free(l) });
        r
    }

    pub fn drop_tape(&mut self, _: Tape) {}

    pub fn drop_program(&self, p: Program) {
        self.programs.borrow_mut().retain(|&q| q != p.0);
        unsafe { free(p.0) }
    }

    /// A buffer on the chip with these numbers in it.
    pub fn load(&mut self, data: &[u16]) -> Result<Buffer, String> {
        let mut from = self.buffer(2 * data.len(), true)?;
        from.half_mut()[..data.len()].copy_from_slice(data);
        let to = self.buffer(2 * data.len(), false)?;
        let tape = self.record(|r| r.copy(&from, &to))?;
        self.run(&tape)?;
        self.drop_buffer(from);
        Ok(to)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // macOS keeps what the chip still uses until it is done.
        let memory = self.memory.borrow();
        let programs = self.programs.borrow();
        let all = self.running.iter().chain(programs.iter()).copied().chain(memory.iter().map(|m| m.2));
        all.chain([self.library, self.queue, self.device]).filter(|t| !t.is_null()).for_each(|t| unsafe { free(t) });
    }
}

impl Buffer {
    pub fn half(&self) -> &[u16] {
        assert!(!self.here.is_null(), "this memory is on the chip");
        unsafe { std::slice::from_raw_parts(self.here as *const u16, self.size / 2) }
    }

    pub fn half_mut(&mut self) -> &mut [u16] {
        assert!(!self.here.is_null(), "this memory is on the chip");
        unsafe { std::slice::from_raw_parts_mut(self.here as *mut u16, self.size / 2) }
    }
}

/// Collects work for a tape.
pub struct Recorder<'a> {
    gpu: &'a Gpu,
    steps: RefCell<Vec<Step>>,
}

impl Recorder<'_> {
    /// Runs `groups` of a program, which gets `at` (addresses) and `sizes`.
    pub fn run(&self, program: Program, at: &[u64], sizes: &[u32], groups: [usize; 3]) {
        assert!(at.len() <= SIZES);
        let all = self.gpu.memory.borrow();
        let find = |&at: &u64| {
            let &(start, _, handle) = all.iter().find(|m| (m.0..m.0 + m.1 as u64).contains(&at)).expect("an address of the chip's memory");
            (handle, (at - start) as usize)
        };
        self.steps.borrow_mut().push(Step::Run { program, memory: at.iter().map(find).collect(), sizes: sizes.to_vec(), groups: Size(groups) });
    }

    /// What follows sees the results of what came before.
    pub fn then(&self) {
        self.steps.borrow_mut().push(Step::Then);
    }

    /// Fills memory with zeros.
    pub fn clear(&self, b: &Buffer) {
        self.steps.borrow_mut().push(Step::Clear { memory: b.handle, size: b.size });
    }

    pub fn copy(&self, from: &Buffer, to: &Buffer) {
        self.steps.borrow_mut().push(Step::Copy { from: from.handle, to: to.handle, size: from.size.min(to.size) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Why the fast program is used or not, and how fast both are.
    #[test]
    fn families() {
        let mut g = Gpu::new().unwrap();
        for f in [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 2001, 2002, 3001, 3002, 3003, 5001, 5002] {
            print!("{f}:{} ", unsafe { send!(g.device, "supportsFamily:", f => isize; i8) });
        }
        println!("\nfast program: {:?}", g.multiplies_well());
        let (m, n, k) = (19200usize, 1536usize, 384usize);
        let data: Vec<u16> = (0..m * k).map(|i| [0, 0x3c00, 0x4000][i * 7 % 3]).collect();
        let (a, b) = (g.load(&data).unwrap(), g.load(&data[..n * k]).unwrap());
        let c = g.buffer(2 * m * n, false).unwrap();
        let small: Vec<u16> = (0..96 * 64).map(|i| [0, 0x3c00, 0x4000][i * 7 % 3]).collect();
        let other: Vec<u16> = (0..96 * 112).map(|i| [0, 0x3c00, 0x4000][i * 5 % 11 % 3]).collect();
        let (x, y, z) = (g.load(&small).unwrap(), g.load(&other).unwrap(), g.buffer(2 * 80 * 112, true).unwrap());
        for (name, whole, rows, cols) in [("matmul", false, 32, 32), ("matmul32", true, 64, 64), ("d_half", true, 64, 64), ("d_half42", true, 64, 32), ("d_half24", true, 32, 64), ("p_half", true, 32, 32), ("p_float", true, 32, 32)] {
            let p = match g.program(name.as_bytes(), whole) { Ok(p) => p, Err(e) => { println!("{name}: {e}"); continue } };
            // 77 x 64 x 112, the same sum here.
            let sizes = [77, 112, 64, 64, 112, 112, 0, 0, 0];
            let tape = g.record(|r| r.run(p, &[x.at, y.at, z.at], &sizes, [112usize.div_ceil(cols), 77usize.div_ceil(rows), 1])).unwrap();
            g.run(&tape).unwrap();
            let bad = (0..77 * 112).filter(|i| {
                let sum: usize = (0..64).map(|q| ((i / 112 * 64 + q) * 7 % 3) * ((q * 112 + i % 112) * 5 % 11 % 3)).sum();
                let h = z.half()[*i];
                let v = if h == 0 { 0.0 } else { (1.0 + (h & 1023) as f32 / 1024.0) * 2f32.powi((h >> 10) as i32 - 15) };
                v != sum as f32
            }).count();
            let (m, n, k) = if std::env::var_os("SMALL").is_some() { (1920, 768, 384) } else { (m, n, k) };
            let sizes = [m, n, k, k, n, n, 0, 0, 0].map(|v| v as u32);
            let tape = g.record(|r| (0..4).for_each(|_| { r.run(p, &[a.at, b.at, c.at], &sizes, [n.div_ceil(cols), m.div_ceil(rows), 1]); r.then() })).unwrap();
            let times: Vec<String> = (0..4).map(|_| { let t = Instant::now(); g.run(&tape).unwrap(); format!("{:.1}", t.elapsed().as_secs_f64() * 250.0) }).collect();
            println!("{name}: {bad} wrong, ms {}", times.join(" "));
        }
    }
}
