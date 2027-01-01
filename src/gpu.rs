//! Runs small compute programs on a graphics chip through Vulkan. It talks to the
//! driver directly and loads it only when asked to, so the rest of the program
//! does not need one. The programs are in `src/shaders`.

use std::ffi::{c_char, c_void, CStr};
use std::ptr::{null, null_mut};
use std::time::Duration;

type Ptr = *const c_void;
type R = Result<(), String>;

macro_rules! structs {
    ($($name:ident { $($field:ident: $t:ty),* $(,)? })*) => {
        $(#[repr(C)] #[derive(Clone, Copy)] struct $name { $($field: $t),* })*
    };
}

structs! {
    AppInfo { kind: u32, next: Ptr, name: Ptr, version: u32, engine: Ptr, engine_version: u32, api: u32 }
    InstanceInfo { kind: u32, next: Ptr, flags: u32, app: *const AppInfo, layers: u32, layer_names: Ptr, extensions: u32, extension_names: Ptr }
    QueueInfo { kind: u32, next: Ptr, flags: u32, family: u32, count: u32, priorities: *const f32 }
    DeviceInfo { kind: u32, next: Ptr, flags: u32, queues: u32, queue_infos: *const QueueInfo, layers: u32, layer_names: Ptr, extensions: u32, extension_names: *const *const c_char, features: Ptr }
    Submit { kind: u32, next: Ptr, waits: u32, wait: Ptr, wait_stages: Ptr, commands: u32, command: *const usize, signals: u32, signal: Ptr }
    AllocateInfo { kind: u32, next: *const AllocateFlags, size: u64, memory_type: u32 }
    AllocateFlags { kind: u32, next: Ptr, flags: u32, devices: u32 }
    FenceInfo { kind: u32, next: Ptr, flags: u32 }
    BufferInfo { kind: u32, next: Ptr, flags: u32, size: u64, usage: u32, sharing: u32, families: u32, family: Ptr }
    AddressInfo { kind: u32, next: Ptr, buffer: u64 }
    ModuleInfo { kind: u32, next: Ptr, flags: u32, size: usize, code: *const u32 }
    SubgroupInfo { kind: u32, next: Ptr, size: u32 }
    StageInfo { kind: u32, next: *const SubgroupInfo, flags: u32, stage: u32, module: u64, name: *const c_char, special: *const Special }
    Special { entries: u32, entry: *const Entry, size: usize, data: Ptr }
    Entry { id: u32, offset: u32, size: usize }
    Subgroups { kind: u32, next: Ptr, size: u32, stages: u32, can: u32, quad: u32 }
    Properties2 { kind: u32, next: *mut Subgroups, room: [u64; 256] }
    PipelineInfo { kind: u32, next: Ptr, flags: u32, stage: StageInfo, layout: u64, base: u64, base_index: i32 }
    PushRange { stages: u32, offset: u32, size: u32 }
    LayoutInfo { kind: u32, next: Ptr, flags: u32, sets: u32, set: Ptr, ranges: u32, range: *const PushRange }
    PoolInfo { kind: u32, next: Ptr, flags: u32, family: u32 }
    CommandsInfo { kind: u32, next: Ptr, pool: u64, level: u32, count: u32 }
    BeginInfo { kind: u32, next: Ptr, flags: u32, inherit: Ptr }
    Barrier { kind: u32, next: Ptr, from: u32, to: u32 }
    Copy2 { from: u64, to: u64, size: u64 }
    Requirements { size: u64, align: u64, types: u32 }
    Features { kind: u32, next: *mut c_void, on: [u32; 55] }
    Features11 { kind: u32, next: *mut c_void, on: [u32; 12] }
    Features12 { kind: u32, next: *mut c_void, on: [u32; 47] }
    Features13 { kind: u32, next: *mut c_void, on: [u32; 15] }
    MatrixFeatures { kind: u32, next: *mut c_void, on: [u32; 2] }
    MatrixKind { kind: u32, next: *mut c_void, m: u32, n: u32, k: u32, a: u32, b: u32, c: u32, sum: u32, saturating: u32, scope: u32 }
    Family { flags: u32, count: u32, rest: [u32; 4] }
    MemoryType { flags: u32, heap: u32 }
    Heap { size: u64, flags: u32 }
    Memory { types: u32, kinds: [MemoryType; 32], heaps: u32, heap: [Heap; 16] }
    Extension { name: [c_char; 256], version: u32 }
}

/// Room for `VkPhysicalDeviceProperties`; only its start is read.
#[repr(C, align(8))]
struct Properties {
    head: [u32; 5],
    name: [c_char; 256],
    rest: [u8; 1024],
}

macro_rules! calls {
    ($($name:ident = $vk:literal ($($t:ty),*) $(-> $r:ty)?;)*) => {
        struct Calls { $($name: unsafe extern "system" fn($($t),*) $(-> $r)?),* }
        impl Calls {
            /// # Safety
            /// `find` must return the Vulkan functions of these names.
            unsafe fn load(find: impl Fn(&CStr) -> Ptr) -> Result<Calls, String> {
                Ok(Calls { $($name: {
                    let p = find(CStr::from_bytes_with_nul_unchecked(concat!($vk, "\0").as_bytes()));
                    if p.is_null() { return Err(concat!("the driver has no ", $vk).into()); }
                    std::mem::transmute::<Ptr, unsafe extern "system" fn($($t),*) $(-> $r)?>(p)
                }),* })
            }
        }
    };
}

type Out<T> = *mut T;
calls! {
    list_chips = "vkEnumeratePhysicalDevices"(usize, Out<u32>, Out<usize>) -> i32;
    properties = "vkGetPhysicalDeviceProperties"(usize, Out<Properties>);
    properties2 = "vkGetPhysicalDeviceProperties2"(usize, Out<Properties2>);
    families = "vkGetPhysicalDeviceQueueFamilyProperties"(usize, Out<u32>, Out<Family>);
    memory = "vkGetPhysicalDeviceMemoryProperties"(usize, Out<Memory>);
    features = "vkGetPhysicalDeviceFeatures2"(usize, Out<Features>);
    extensions = "vkEnumerateDeviceExtensionProperties"(usize, Ptr, Out<u32>, Out<Extension>) -> i32;
    create_device = "vkCreateDevice"(usize, *const DeviceInfo, Ptr, Out<usize>) -> i32;
    destroy_device = "vkDestroyDevice"(usize, Ptr);
    destroy_instance = "vkDestroyInstance"(usize, Ptr);
    idle = "vkDeviceWaitIdle"(usize) -> i32;
    queue = "vkGetDeviceQueue"(usize, u32, u32, Out<usize>);
    create_buffer = "vkCreateBuffer"(usize, *const BufferInfo, Ptr, Out<u64>) -> i32;
    destroy_buffer = "vkDestroyBuffer"(usize, u64, Ptr);
    requirements = "vkGetBufferMemoryRequirements"(usize, u64, Out<Requirements>);
    allocate = "vkAllocateMemory"(usize, *const AllocateInfo, Ptr, Out<u64>) -> i32;
    free = "vkFreeMemory"(usize, u64, Ptr);
    bind = "vkBindBufferMemory"(usize, u64, u64, u64) -> i32;
    map = "vkMapMemory"(usize, u64, u64, u64, u32, Out<*mut c_void>) -> i32;
    address = "vkGetBufferDeviceAddress"(usize, *const AddressInfo) -> u64;
    create_module = "vkCreateShaderModule"(usize, *const ModuleInfo, Ptr, Out<u64>) -> i32;
    destroy_module = "vkDestroyShaderModule"(usize, u64, Ptr);
    create_layout = "vkCreatePipelineLayout"(usize, *const LayoutInfo, Ptr, Out<u64>) -> i32;
    destroy_layout = "vkDestroyPipelineLayout"(usize, u64, Ptr);
    create_pipeline = "vkCreateComputePipelines"(usize, u64, u32, *const PipelineInfo, Ptr, Out<u64>) -> i32;
    destroy_pipeline = "vkDestroyPipeline"(usize, u64, Ptr);
    create_pool = "vkCreateCommandPool"(usize, *const PoolInfo, Ptr, Out<u64>) -> i32;
    destroy_pool = "vkDestroyCommandPool"(usize, u64, Ptr);
    commands = "vkAllocateCommandBuffers"(usize, *const CommandsInfo, Out<usize>) -> i32;
    free_commands = "vkFreeCommandBuffers"(usize, u64, u32, *const usize);
    begin = "vkBeginCommandBuffer"(usize, *const BeginInfo) -> i32;
    end = "vkEndCommandBuffer"(usize) -> i32;
    use_pipeline = "vkCmdBindPipeline"(usize, u32, u64);
    push = "vkCmdPushConstants"(usize, u64, u32, u32, u32, Ptr);
    dispatch = "vkCmdDispatch"(usize, u32, u32, u32);
    barrier = "vkCmdPipelineBarrier"(usize, u32, u32, u32, u32, *const Barrier, u32, Ptr, u32, Ptr);
    copy = "vkCmdCopyBuffer"(usize, u64, u64, u32, *const Copy2);
    fill = "vkCmdFillBuffer"(usize, u64, u64, u64, u32);
    submit = "vkQueueSubmit"(usize, u32, *const Submit, u64) -> i32;
    create_fence = "vkCreateFence"(usize, *const FenceInfo, Ptr, Out<u64>) -> i32;
    destroy_fence = "vkDestroyFence"(usize, u64, Ptr);
    wait = "vkWaitForFences"(usize, u32, *const u64, u32, u64) -> i32;
    reset = "vkResetFences"(usize, u32, *const u64) -> i32;
}

#[cfg(unix)]
pub(crate) unsafe fn driver() -> Option<Ptr> {
    extern "C" {
        fn dlopen(name: *const c_char, how: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    let lib = [c"libvulkan.so.1", c"libvulkan.so"].into_iter().map(|n| dlopen(n.as_ptr(), 2)).find(|l| !l.is_null())?;
    let p = dlsym(lib, c"vkGetInstanceProcAddr".as_ptr());
    (!p.is_null()).then_some(p as Ptr)
}

#[cfg(windows)]
pub(crate) unsafe fn driver() -> Option<Ptr> {
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    let lib = LoadLibraryA(c"vulkan-1.dll".as_ptr());
    if lib.is_null() {
        return None;
    }
    let p = GetProcAddress(lib, c"vkGetInstanceProcAddr".as_ptr());
    (!p.is_null()).then_some(p as Ptr)
}

#[cfg(not(any(unix, windows)))]
pub(crate) unsafe fn driver() -> Option<Ptr> {
    None
}

fn ok(code: i32, what: &str) -> R {
    match code {
        0 => Ok(()),
        -1 | -2 => Err(format!("the graphics chip has too little memory ({what})")),
        c => Err(format!("the graphics chip failed ({what}, code {c})")),
    }
}

/// Memory on the chip.
pub struct Buffer {
    handle: u64,
    memory: u64,
    /// Where the programs find it.
    pub at: u64,
    /// Where this program finds it, if it can.
    here: *mut c_void,
    pub size: usize,
}

/// A program for the chip.
#[derive(Clone, Copy)]
pub struct Program(u64);

/// A list of work for the chip that can run many times.
pub struct Tape(usize);

pub struct Gpu {
    vk: Calls,
    instance: usize,
    device: usize,
    queue: usize,
    pool: u64,
    layout: u64,
    fence: u64,
    running: bool,
    kinds: Vec<MemoryType>,
    pub name: String,
    /// Whether the chip has instructions for matrices of 16 x 16 half-precision
    /// numbers, and whether they can add up in full precision.
    pub matrix: Option<bool>,
    /// Whether programs can ask for the size of the groups that run together, and
    /// their usual size.
    choose_group: bool,
    group: u32,
}

// The queue and the pool are only used through `&mut self`.
unsafe impl Send for Gpu {}
unsafe impl Send for Buffer {}
unsafe impl Send for Tape {}

/// Bytes that every job can pass to its program.
pub const PUSH: usize = 96;

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        unsafe { Self::open() }
    }

    unsafe fn open() -> Result<Gpu, String> {
        type Find = unsafe extern "system" fn(usize, *const c_char) -> Ptr;
        let find = std::mem::transmute::<Ptr, Find>(driver().ok_or("no Vulkan driver found")?);
        let create = find(0, c"vkCreateInstance".as_ptr());
        if create.is_null() {
            return Err("no Vulkan driver found".into());
        }
        let create = std::mem::transmute::<Ptr, unsafe extern "system" fn(*const InstanceInfo, Ptr, Out<usize>) -> i32>(create);
        let app = AppInfo { kind: 0, next: null(), name: null(), version: 0, engine: null(), engine_version: 0, api: 1 << 22 | 3 << 12 };
        let info = InstanceInfo { kind: 1, next: null(), flags: 0, app: &app, layers: 0, layer_names: null(), extensions: 0, extension_names: null() };
        let mut instance = 0;
        ok(create(&info, null(), &mut instance), "start").map_err(|_| "no graphics chip with Vulkan found")?;
        let vk = Calls::load(|n| find(instance, n.as_ptr()))?;

        let mut n = 0;
        ok((vk.list_chips)(instance, &mut n, null_mut()), "list")?;
        let mut chips = vec![0; n as usize];
        (vk.list_chips)(instance, &mut n, chips.as_mut_ptr());
        // Best first: a separate card, then one in the processor. No emulation.
        let mut found = vec![];
        for chip in chips {
            let mut p: Properties = std::mem::zeroed();
            (vk.properties)(chip, &mut p);
            let rank = match p.head[4] {
                2 => 0,
                1 => 1,
                3 => 2,
                // One that the processor plays, for tests only.
                4 if cfg!(test) => 3,
                _ => continue,
            };
            if p.head[0] >= 1 << 22 | 3 << 12 {
                found.push((rank, chip, CStr::from_ptr(p.name.as_ptr()).to_string_lossy().into_owned()));
            }
        }
        found.sort_by_key(|f| f.0);
        let mut why = "no graphics chip with Vulkan 1.3 found".to_string();
        for (_, chip, name) in found {
            match Self::start(&vk, chip) {
                Ok((device, family, matrix, choose_group, group)) => {
                    let mut m: Memory = std::mem::zeroed();
                    (vk.memory)(chip, &mut m);
                    let mut g = Gpu { vk, instance, device, queue: 0, pool: 0, layout: 0, fence: 0, running: false, kinds: m.kinds[..m.types as usize].to_vec(), name, matrix, choose_group, group };
                    if g.matrix.is_some() {
                        g.matrix = matrices(&find, instance, chip);
                    }
                    (g.vk.queue)(device, family, 0, &mut g.queue);
                    let info = PoolInfo { kind: 39, next: null(), flags: 0, family };
                    ok((g.vk.create_pool)(device, &info, null(), &mut g.pool), "commands")?;
                    let range = PushRange { stages: 32, offset: 0, size: PUSH as u32 };
                    let info = LayoutInfo { kind: 30, next: null(), flags: 0, sets: 0, set: null(), ranges: 1, range: &range };
                    ok((g.vk.create_layout)(device, &info, null(), &mut g.layout), "layout")?;
                    let info = FenceInfo { kind: 8, next: null(), flags: 0 };
                    ok((g.vk.create_fence)(device, &info, null(), &mut g.fence), "fence")?;
                    return Ok(g);
                }
                Err(e) => why = format!("{name}: {e}"),
            }
        }
        (vk.destroy_instance)(instance, null());
        Err(why)
    }

    /// Starts one chip: the device, its queue family, matrices, group sizes.
    unsafe fn start(vk: &Calls, chip: usize) -> Result<(usize, u32, Option<bool>, bool, u32), String> {
        let mut n = 0;
        (vk.families)(chip, &mut n, null_mut());
        let mut families: Vec<Family> = vec![std::mem::zeroed(); n as usize];
        (vk.families)(chip, &mut n, families.as_mut_ptr());
        // A queue for computing only does not hold up the screen.
        let family = (0..families.len()).filter(|&i| families[i].flags & 2 != 0).min_by_key(|&i| families[i].flags & 1).ok_or("it cannot compute")?;
        ok((vk.extensions)(chip, null(), &mut n, null_mut()), "extensions")?;
        let mut names: Vec<Extension> = vec![std::mem::zeroed(); n as usize];
        (vk.extensions)(chip, null(), &mut n, names.as_mut_ptr());
        let special = c"VK_KHR_cooperative_matrix";
        let mut matrix = names.iter().any(|e| CStr::from_ptr(e.name.as_ptr()) == special);

        let mut fm = MatrixFeatures { kind: 1_000_506_000, next: null_mut(), on: [0; 2] };
        let mut f13 = Features13 { kind: 53, next: if matrix { &mut fm as *mut _ as *mut c_void } else { null_mut() }, on: [0; 15] };
        let mut f12 = Features12 { kind: 51, next: &mut f13 as *mut _ as *mut c_void, on: [0; 47] };
        let mut f11 = Features11 { kind: 49, next: &mut f12 as *mut _ as *mut c_void, on: [0; 12] };
        let mut f = Features { kind: 1_000_059_000, next: &mut f11 as *mut _ as *mut c_void, on: [0; 55] };
        (vk.features)(chip, &mut f);
        // 16-bit storage, 16-bit arithmetic, addresses.
        let mut groups = Subgroups { kind: 1_000_094_000, ..std::mem::zeroed() };
        (vk.properties2)(chip, &mut Properties2 { kind: 1_000_059_001, next: &mut groups, room: [0; 256] });
        if f11.on[0] == 0 || f12.on[7] == 0 || f12.on[38] == 0 || groups.can & 4 == 0 {
            return Err("it lacks 16-bit numbers, addresses or sums over groups".into());
        }
        matrix &= fm.on[0] != 0 && f12.on[41] != 0;
        let choose_group = f13.on[7] != 0;
        // Ask only for what is needed.
        let bits = |on: &[usize]| std::array::from_fn(|i| on.contains(&i) as u32);
        let fm = MatrixFeatures { kind: 1_000_506_000, next: null_mut(), on: [1, 0] };
        let next = if matrix { &fm as *const _ as *mut c_void } else { null_mut() };
        let f13 = Features13 { kind: 53, next, on: if choose_group { std::array::from_fn(|i| (i == 7) as u32) } else { [0; 15] } };
        let f12 = Features12 { kind: 51, next: &f13 as *const _ as *mut c_void, on: bits(if matrix { &[7, 38, 41] } else { &[7, 38] }) };
        let f11 = Features11 { kind: 49, next: &f12 as *const _ as *mut c_void, on: std::array::from_fn(|i| (i == 0) as u32) };
        let f = Features { kind: 1_000_059_000, next: &f11 as *const _ as *mut c_void, on: [0; 55] };
        let one = 1.0;
        let queue = QueueInfo { kind: 2, next: null(), flags: 0, family: family as u32, count: 1, priorities: &one };
        let extension = special.as_ptr();
        let next = &f as *const _ as Ptr;
        let info = DeviceInfo { kind: 3, next, flags: 0, queues: 1, queue_infos: &queue, layers: 0, layer_names: null(), extensions: matrix as u32, extension_names: &extension, features: null() };
        let mut device = 0;
        ok((vk.create_device)(chip, &info, null(), &mut device), "open")?;
        Ok((device, family as u32, matrix.then_some(false), choose_group, groups.size))
    }

    /// Memory of `size` bytes, on the chip or, with `here`, where both can use it.
    pub fn buffer(&self, size: usize, here: bool) -> Result<Buffer, String> {
        let vk = &self.vk;
        // Storage, copies in both directions, addresses.
        let info = BufferInfo { kind: 12, next: null(), flags: 0, size: size.max(16) as u64, usage: 0x2_0023, sharing: 0, families: 0, family: null() };
        let mut b = Buffer { handle: 0, memory: 0, at: 0, here: null_mut(), size };
        unsafe {
            ok((vk.create_buffer)(self.device, &info, null(), &mut b.handle), "buffer")?;
            let mut need: Requirements = std::mem::zeroed();
            (vk.requirements)(self.device, b.handle, &mut need);
            // On the chip; or visible here, best with a cache for reading.
            let wishes: &[u32] = if here { &[2 | 4 | 8, 2 | 4] } else { &[1, 0] };
            let fits = |w: u32| (0..self.kinds.len()).find(|&i| need.types >> i & 1 != 0 && self.kinds[i].flags & w == w && self.kinds[i].flags & 0xc0 == 0);
            let kind = wishes.iter().find_map(|&w| fits(w)).ok_or("the graphics chip has no fitting memory")?;
            let flags = AllocateFlags { kind: 1_000_060_000, next: null(), flags: 2, devices: 0 };
            let info = AllocateInfo { kind: 5, next: &flags, size: need.size, memory_type: kind as u32 };
            if let Err(e) = ok((vk.allocate)(self.device, &info, null(), &mut b.memory), "memory") {
                (vk.destroy_buffer)(self.device, b.handle, null());
                return Err(e);
            }
            ok((vk.bind)(self.device, b.handle, b.memory, 0), "bind")?;
            b.at = (vk.address)(self.device, &AddressInfo { kind: 1_000_244_001, next: null(), buffer: b.handle });
            if here {
                ok((vk.map)(self.device, b.memory, 0, u64::MAX, 0, &mut b.here), "map")?;
            }
        }
        Ok(b)
    }

    pub fn drop_buffer(&self, b: Buffer) {
        unsafe {
            (self.vk.destroy_buffer)(self.device, b.handle, null());
            (self.vk.free)(self.device, b.memory, null());
        }
    }

    /// A program from the bytes of its SPIR-V file. With `whole`, its groups are as
    /// large as the ones that the chip runs together.
    pub fn program(&self, code: &[u8], whole: bool) -> Result<Program, String> {
        let code: Vec<u32> = code.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let info = ModuleInfo { kind: 16, next: null(), flags: 0, size: 4 * code.len(), code: code.as_ptr() };
        let (mut module, mut p) = (0, 0);
        unsafe {
            ok((self.vk.create_module)(self.device, &info, null(), &mut module), "program")?;
            let size = SubgroupInfo { kind: 1_000_225_001, next: null(), size: self.group };
            let entry = Entry { id: 0, offset: 0, size: 4 };
            let special = Special { entries: 1, entry: &entry, size: 4, data: &self.group as *const u32 as Ptr };
            let next = if whole && self.choose_group { &size as *const _ } else { null() };
            let stage = StageInfo { kind: 18, next, flags: 0, stage: 32, module, name: c"main".as_ptr(), special: if whole { &special } else { null() } };
            let info = PipelineInfo { kind: 29, next: null(), flags: 0, stage, layout: self.layout, base: 0, base_index: -1 };
            let e = ok((self.vk.create_pipeline)(self.device, 0, 1, &info, null(), &mut p), "program");
            (self.vk.destroy_module)(self.device, module, null());
            e?;
        }
        Ok(Program(p))
    }

    /// Records work once, to `run` it as often as needed.
    pub fn record(&mut self, work: impl FnOnce(&Recorder)) -> Result<Tape, String> {
        let info = CommandsInfo { kind: 40, next: null(), pool: self.pool, level: 0, count: 1 };
        let mut c = 0;
        unsafe {
            ok((self.vk.commands)(self.device, &info, &mut c), "commands")?;
            ok((self.vk.begin)(c, &BeginInfo { kind: 42, next: null(), flags: 0, inherit: null() }), "commands")?;
            work(&Recorder { gpu: self, c });
            ok((self.vk.end)(c), "commands")?;
        }
        Ok(Tape(c))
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
        self.running
    }

    /// Starts recorded work. Only one piece of work may be running.
    pub fn begin(&mut self, tape: &Tape) -> R {
        assert!(!self.running);
        let info = Submit { kind: 4, next: null(), waits: 0, wait: null(), wait_stages: null(), commands: 1, command: &tape.0, signals: 0, signal: null() };
        unsafe {
            ok((self.vk.submit)(self.queue, 1, &info, self.fence), "submit")?;
        }
        self.running = true;
        Ok(())
    }

    /// Whether the work that was started has ended, waiting up to `most` for it.
    pub fn finished(&mut self, most: Duration) -> Result<bool, String> {
        unsafe {
            let code = (self.vk.wait)(self.device, 1, &self.fence, 1, most.as_nanos() as u64);
            if code == 2 {
                return Ok(false);
            }
            ok(code, "wait")?;
            ok((self.vk.reset)(self.device, 1, &self.fence), "wait")?;
        }
        self.running = false;
        Ok(true)
    }

    pub fn drop_tape(&mut self, tape: Tape) {
        unsafe { (self.vk.free_commands)(self.device, self.pool, 1, &tape.0) }
    }

    pub fn drop_program(&self, p: Program) {
        unsafe { (self.vk.destroy_pipeline)(self.device, p.0, null()) }
    }

    /// A buffer on the chip with these numbers in it.
    pub fn load(&mut self, data: &[u16]) -> Result<Buffer, String> {
        let mut from = self.buffer(2 * data.len(), true)?;
        from.half_mut()[..data.len()].copy_from_slice(data);
        let to = self.buffer(2 * data.len(), false)?;
        let tape = self.record(|r| r.copy(&from, &to))?;
        self.run(&tape)?;
        self.drop_tape(tape);
        self.drop_buffer(from);
        Ok(to)
    }
}

/// Whether 16 x 16 matrices of 16-bit numbers work, and with 32-bit sums.
unsafe fn matrices(find: &unsafe extern "system" fn(usize, *const c_char) -> Ptr, instance: usize, chip: usize) -> Option<bool> {
    let p = find(instance, c"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR".as_ptr());
    if p.is_null() {
        return None;
    }
    let list = std::mem::transmute::<Ptr, unsafe extern "system" fn(usize, Out<u32>, Out<MatrixKind>) -> i32>(p);
    let mut n = 0;
    list(chip, &mut n, null_mut());
    let mut kinds: Vec<MatrixKind> = vec![MatrixKind { kind: 1_000_506_001, ..std::mem::zeroed() }; n as usize];
    list(chip, &mut n, kinds.as_mut_ptr());
    let has = |sum| kinds.iter().any(|k| (k.m, k.n, k.k, k.a, k.b, k.c, k.sum, k.saturating, k.scope) == (16, 16, 16, 0, 0, sum, sum, 0, 3));
    has(1).then_some(true).or(has(0).then_some(false))
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // The driver frees what is left with the device.
        unsafe {
            (self.vk.idle)(self.device);
            (self.vk.destroy_fence)(self.device, self.fence, null());
            (self.vk.destroy_layout)(self.device, self.layout, null());
            (self.vk.destroy_pool)(self.device, self.pool, null());
            (self.vk.destroy_device)(self.device, null());
            (self.vk.destroy_instance)(self.instance, null());
        }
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
    c: usize,
}

impl Recorder<'_> {
    /// Runs `groups` of a program, which gets `at` (addresses) and `sizes`.
    pub fn run(&self, p: Program, at: &[u64], sizes: &[u32], groups: [usize; 3]) {
        let mut job = [0u8; PUSH];
        let bytes = at.iter().flat_map(|a| a.to_le_bytes()).chain(sizes.iter().flat_map(|s| s.to_le_bytes()));
        assert!(8 * at.len() + 4 * sizes.len() <= PUSH && groups.iter().all(|&g| g <= 65_535));
        job.iter_mut().zip(bytes).for_each(|(j, b)| *j = b);
        let vk = &self.gpu.vk;
        unsafe {
            (vk.use_pipeline)(self.c, 1, p.0);
            (vk.push)(self.c, self.gpu.layout, 32, 0, PUSH as u32, job.as_ptr() as Ptr);
            (vk.dispatch)(self.c, groups[0] as u32, groups[1] as u32, groups[2] as u32);
        }
    }

    /// What follows sees the results of what came before.
    pub fn then(&self) {
        // Compute and copies, and at the end reading here.
        let b = Barrier { kind: 46, next: null(), from: 0x1040, to: 0x1000 | 0x60 | 0x800 | 0x2000 };
        unsafe { (self.gpu.vk.barrier)(self.c, 0x1800, 0x1800 | 0x4000, 0, 1, &b, 0, null(), 0, null()) }
    }

    /// Fills memory with zeros; what is in new memory is not known.
    pub fn clear(&self, b: &Buffer) {
        self.then();
        unsafe { (self.gpu.vk.fill)(self.c, b.handle, 0, u64::MAX, 0) };
        self.then();
    }

    pub fn copy(&self, from: &Buffer, to: &Buffer) {
        let part = Copy2 { from: 0, to: 0, size: from.size.min(to.size) as u64 };
        self.then();
        unsafe { (self.gpu.vk.copy)(self.c, from.handle, to.handle, 1, &part) };
        self.then();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies() {
        let Ok(mut g) = Gpu::new() else {
            eprintln!("no graphics chip: not tested");
            return;
        };
        println!("{} matrices {:?}", g.name, g.matrix);
        let big = std::env::var("GPU_SPEED").is_ok();
        let (m, n, k) = if big { (19200usize, 1536usize, 384usize) } else { (797, 304, 64) };
        let half = |v: f32| -> u16 { if v == 1.0 { 0x3c00 } else if v == 2.0 { 0x4000 } else { 0 } };
        let a: Vec<u16> = (0..m * k).map(|i| half((i * 7 % 3) as f32)).collect();
        let b: Vec<u16> = (0..k * n).map(|i| half((i * 5 % 11 % 3) as f32)).collect();
        let (ga, gb) = (g.load(&a).unwrap(), g.load(&b).unwrap());
        let (gc, back) = (g.buffer(2 * m * n, false).unwrap(), g.buffer(2 * m * n, true).unwrap());
        let mut all = vec![("plain", g.program(include_bytes!("shaders/matmul.spv"), false).unwrap(), 32)];
        if g.matrix.is_some() {
            all.push(("matrix16", g.program(include_bytes!("shaders/matmul16.spv"), true).unwrap(), 64));
        }
        if g.matrix == Some(true) {
            all.push(("matrix32", g.program(include_bytes!("shaders/matmul32.spv"), true).unwrap(), 64));
        }
        let one = |i: usize, j: usize| (0..k).map(|q| ((i * k + q) * 7 % 3 * ((q * n + j) * 5 % 11 % 3)) as f32).sum::<f32>();
        for (name, p, tile) in all {
            let sizes = [m, n, k, k, n, n, 0, 0, 0].map(|v| v as u32);
            let tape = g.record(|r| (0..8).for_each(|_| { r.run(p, &[ga.at, gb.at, gc.at], &sizes, [n.div_ceil(tile), m.div_ceil(tile), 1]); r.then() })).unwrap();
            g.run(&tape).unwrap();
            let t = std::time::Instant::now();
            g.run(&tape).unwrap();
            let s = t.elapsed().as_secs_f64() / 8.0;
            let read = g.record(|r| r.copy(&gc, &back)).unwrap();
            g.run(&read).unwrap();
            for (i, j) in [(0, 0), (1, 5), (31, 32), (100, n - 1), (m - 1, n - 1), (777, 200)] {
                let h = back.half()[i * n + j];
                let v = f32::from(h & 1023).mul_add(1.0 / 1024.0, 1.0) * 2f32.powi((h >> 10) as i32 - 15);
                assert!((v - one(i, j)).abs() <= 1.0, "{name} {i},{j}: {v}, not {}", one(i, j));
            }
            println!("{name}: {:.1} ms, {:.1} T/s", s * 1e3, 2.0 * (m * n * k) as f64 / s / 1e12);
        }
    }
}
