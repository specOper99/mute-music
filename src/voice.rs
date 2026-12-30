//! The first network: finds every voice, spoken, shouted or sung.
//!
//! There are two sizes, "Kim Vocal 2" and "UVR-MDX-NET 2", both known from
//! Ultimate Vocal Remover: layers of small filters over a picture of the sound
//! (time by frequency), first shrinking the picture, then growing it back.

use crate::fft::{Cpx, LongFft};
use crate::kernels::{matmul, mix, mix_end, pack, pack_mix, MIX, square_stride, square_weights, squares_in, squares_out, NR};
use crate::pool::{Pool, Shards};
use crate::stream::Frame;
use crate::weights::Weights;
use std::cell::RefCell;

/// The networks to choose from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    /// A quarter of the work, a little more music left.
    Small,
    /// For [`crate::stream::Remover`]: the small one, checked like the full one.
    Middle,
    Full,
}

/// Left and right, real and imaginary.
const PARTS: usize = 4;
const LEVELS: usize = 5;
/// The first so many sizes of the picture are filtered in squares.
const SQUARES: usize = 5;
/// Most frequencies that one core works on at a time.
const PART: usize = 32;
/// A frame of the spectrum is transformed as a few pieces of this length.
const SHORT: usize = 512;
pub const HOP: usize = 1024;
/// A network remembers only if it moves on by a multiple of this (93 ms). For other
/// steps it would have to keep far more of its largest pictures.
pub const EVEN: usize = 4 * HOP;
/// The number of frames must be a multiple of this.
pub const GRAIN: usize = 1 << LEVELS;

thread_local! {
    static SCRATCH: RefCell<[Vec<f32>; 2]> = const { RefCell::new([vec![], vec![]]) };
    static WAVE: RefCell<[Vec<Cpx>; 2]> = const { RefCell::new([vec![], vec![]]) };
}

fn sized(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

/// A filter as a matrix from all the inputs it covers to its outputs.
struct Filter {
    m: usize,
    n: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Filter {
    /// Square filters of `size`; inputs are ordered by frequency, time, channel.
    fn conv(w: &mut Weights, layer: usize, size: usize) -> Filter {
        let (shape, v) = w.take(&format!("{layer}.w"));
        let (o, c) = (shape[0], shape[1]);
        assert_eq!(shape[2..], [size, size]);
        let (m, mut p) = (c * size * size, vec![]);
        pack(m, o, &mut p, |r, col| {
            let (df, dt, i) = (r / (size * c), r / c % size, r % c);
            v[((col * c + i) * size + dt) * size + df]
        });
        Filter { m, n: o, w: p, bias: w.take(&format!("{layer}.b")).1 }
    }

    /// Growing filter: every input makes 2 x 2 outputs, ordered by time first.
    fn grow(w: &mut Weights, layer: usize) -> Filter {
        let (shape, v) = w.take(&format!("{layer}.w"));
        let (c, o) = (shape[0], shape[1]);
        let mut p = vec![];
        pack(c, 4 * o, &mut p, |r, col| v[(r * o + col % o) * 4 + col / o]);
        Filter { m: c, n: 4 * o, w: p, bias: w.take(&format!("{layer}.b")).1 }
    }

    /// `relu(x * w + bias)` for `rows` inputs that start `stride` apart.
    fn run(&self, x: &[f32], stride: usize, rows: usize, relu: bool, out: &mut [f32]) {
        // Blocks small enough to stay in the fast cache.
        for (i, out) in out[..rows * self.n].chunks_mut(96 * self.n).enumerate() {
            let rows = out.len() / self.n;
            matmul(&x[i * 96 * stride..], stride, rows, self.m, &self.w, self.n, out, self.n);
            for row in out.chunks_exact_mut(self.bias.len()) {
                for (v, b) in row.iter_mut().zip(&self.bias) {
                    *v += b;
                    if relu {
                        *v = v.max(0.0);
                    }
                }
            }
        }
    }
}

/// A 3 x 3 filter from `c` channels to as many, done in squares of 4 x 4 outputs.
struct Squares {
    c: usize,
    /// One matrix for each of the 36 parts.
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Squares {
    fn load(w: &mut Weights, layer: usize) -> Squares {
        let (shape, v) = w.take(&format!("{layer}.w"));
        let c = shape[0];
        assert_eq!(shape, [c, c, 3, 3]);
        assert!(c.is_multiple_of(NR));
        let mut all = vec![0.0; 36 * c * c];
        for (i, filter) in v.chunks_exact(9).enumerate() {
            let (col, r) = (i / c, i % c);
            let at = (col / NR * c + r) * NR + col % NR;
            let parts = square_weights(std::array::from_fn(|t| std::array::from_fn(|f| filter[t * 3 + f])));
            for (k, v) in parts.as_flattened().iter().enumerate() {
                all[k * c * c + at] = *v;
            }
        }
        Squares { c, w: all, bias: w.take(&format!("{layer}.b")).1 }
    }

    /// `y = relu(filter(x))` for `frames x bins x c`, only for the frames from
    /// `from` on; `bins` is a multiple of 4.
    fn run(&self, pool: &Pool, frames: usize, from: usize, x: &[f32], y: &mut [f32]) {
        let c = self.c;
        let row = x.len() / frames;
        let all = row / c / 4;
        // As many squares at a time as fit in the cache of one core.
        let most = (2400 / c / 12).max(1) * 12;
        let parts = all.div_ceil(most);
        let y = Shards::new(y);
        pool.run((frames - from).div_ceil(4) * parts, &|task| {
            let (t, first) = (from + task / parts * 4, task % parts * most);
            let tiles = most.min(all - first);
            let gap = square_stride(tiles, c);
            SCRATCH.with_borrow_mut(|[a, b]| {
                let (work, a) = sized(a, (4 * tiles + 2) * 6 * c + 36 * gap).split_at_mut((4 * tiles + 2) * 6 * c);
                let b = sized(b, 36 * gap);
                squares_in(&six(x, frames, t), first, tiles, c, work, a);
                for i in 0..36 {
                    matmul(&a[i * gap..], c, tiles, c, &self.w[i * c * c..][..c * c], c, &mut b[i * gap..], c);
                }
                // SAFETY: every task writes its own frames and bins.
                let mut out: [&mut [f32]; 4] = std::array::from_fn(|d| match t + d {
                    n if n < frames => unsafe { y.piece(n * row + first * 4 * c, tiles * 4 * c) },
                    _ => &mut [],
                });
                squares_out(b, tiles, c, &self.bias, &mut out[..4.min(frames - t)]);
            })
        });
    }
}

/// The six frames around the four from `t` on; there is nothing beyond the edges.
fn six(x: &[f32], frames: usize, t: usize) -> [&[f32]; 6] {
    let row = x.len() / frames;
    std::array::from_fn(|d| match (t + d).checked_sub(1).filter(|&n| n < frames) {
        Some(n) => &x[n * row..][..row],
        None => &[],
    })
}

/// Most inputs or outputs of a [`Mix`] that one core works on at a time. That
/// much of the matrix fits in its cache, where it serves several frames.
const STRETCH: usize = 32 * MIX;

/// Mixes all frequencies of each channel, then scales the channel.
struct Mix {
    m: usize,
    n: usize,
    /// One matrix for each stretch of inputs.
    w: Vec<Vec<f32>>,
    k: Vec<f32>,
    b: Vec<f32>,
}

impl Mix {
    fn load(w: &mut Weights, layer: usize) -> Mix {
        let (shape, v) = w.take(&format!("{layer}.w"));
        let (m, n) = (shape[0], shape[1]);
        let part = |from: usize| pack_mix(STRETCH.min(m - from), n, |r, c| v[(from + r) * n + c]);
        Mix { m, n, w: (0..m).step_by(STRETCH).map(part).collect(), k: w.take(&format!("{layer}.k")).1, b: w.take(&format!("{layer}.b")).1 }
    }
}

/// `x = y + b(a(y))` for `frames x bins x channels`, only for the frames from
/// `from` on; `z` is work space.
///
/// The matrices are far larger than a core's own memory, so a core doesn't take
/// one frame through all of a matrix, but several frames through a part of it.
fn mix_both([a, b]: &[Mix; 2], pool: &Pool, frames: usize, from: usize, y: &[f32], x: &mut [f32], z: &mut Vec<f32>) {
    let (c, row, few) = (a.k.len(), y.len() / frames, frames - from);
    let (size, parts) = (a.n * c, a.w.len());
    assert!(b.w.len() == 1 && row == a.m * c && row == b.n * c);
    // Enough tasks to keep every core busy to the end.
    let group = |parts: usize| (few * parts).div_ceil(3 * pool.threads()).min(few);
    let (hidden, sums) = sized(z, few * size * (1 + if parts > 1 { parts } else { 0 })).split_at_mut(few * size);
    let (g, all) = (group(parts), Shards::new(&mut *hidden));
    let sum = Shards::new(&mut *sums);
    pool.run(few.div_ceil(g) * parts, &|task| {
        let (first, p) = (task / parts * g, task % parts);
        for t in first..few.min(first + g) {
            let x = &y[(from + t) * row + p * STRETCH * c..];
            let m = STRETCH.min(a.m - p * STRETCH);
            // SAFETY: every task writes its own frames and part.
            unsafe {
                if parts > 1 {
                    mix(x, c, m, &a.w[p], a.n, &[], &[], &[], sum.piece((t * parts + p) * size, size));
                } else {
                    mix(x, c, m, &a.w[p], a.n, &a.k, &a.b, &[], all.piece(t * size, size));
                }
            }
        }
    });
    if parts > 1 {
        pool.run(few, &|t| {
            let sums: [&[f32]; 16] = std::array::from_fn(|p| if p < parts { &sums[(t * parts + p) * size..][..size] } else { &[] });
            // SAFETY: every task writes its own frame.
            mix_end(&sums[..parts], &a.k, &a.b, unsafe { all.piece(t * size, size) });
        });
    }
    let (hidden, x) = (&*hidden, Shards::new(x));
    let parts = b.n.div_ceil(STRETCH);
    let g = group(parts);
    pool.run(few.div_ceil(g) * parts, &|task| {
        let (first, p) = (task / parts * g, task % parts * STRETCH);
        let n = STRETCH.min(b.n - p);
        for t in first..few.min(first + g) {
            let at = (from + t) * row + p * c;
            // SAFETY: every task writes its own frames and part.
            let out = unsafe { x.piece(at, n * c) };
            mix(&hidden[t * size..], c, b.m, &b.w[0][p * b.m..], n, &b.k, &b.b, &y[at..], out);
        }
    });
}

/// A 3 x 3 filter. Squares are up to four times faster, but need four times the
/// memory, so the smallest picture, with the most channels, does
/// without.
enum Conv {
    Squares(Squares),
    Plain(Filter),
}

impl Conv {
    fn load(w: &mut Weights, layer: usize, level: usize) -> Conv {
        if level < SQUARES {
            Conv::Squares(Squares::load(w, layer))
        } else {
            Conv::Plain(Filter::conv(w, layer, 3))
        }
    }

    fn channels(&self) -> usize {
        match self {
            Conv::Squares(s) => s.c,
            Conv::Plain(f) => f.n,
        }
    }

    /// `y = relu(filter(x))` for `frames x bins x channels`, only for the frames
    /// from `from` on.
    fn run(&self, pool: &Pool, frames: usize, from: usize, x: &[f32], y: &mut [f32]) {
        let f = match self {
            Conv::Squares(s) => return s.run(pool, frames, from, x, y),
            Conv::Plain(f) => f,
        };
        let (c, row) = (f.n, x.len() / frames);
        let bins = row / c;
        let parts = bins.div_ceil(PART);
        let y = Shards::new(y);
        pool.run((frames - from) * parts, &|task| {
            let (t, first) = (from + task / parts, task % parts * PART);
            let n = PART.min(bins - first);
            SCRATCH.with_borrow_mut(|[s, _]| {
                // Three frames side by side, so that every 3 x 3 square is one
                // piece of memory. There is nothing beyond the edges.
                let s = sized(s, (n + 2) * 3 * c);
                for (i, o) in s.chunks_exact_mut(c).enumerate() {
                    let (bin, frame) = ((first + i / 3).wrapping_sub(1), (t + i % 3).wrapping_sub(1));
                    if bin < bins && frame < frames {
                        o.copy_from_slice(&x[frame * row + bin * c..][..c]);
                    } else {
                        o.fill(0.0);
                    }
                }
                // SAFETY: every task writes its own frame and bins.
                f.run(s, 3 * c, n, true, unsafe { y.piece(t * row + first * c, n * c) });
            })
        });
    }
}

/// How many frames to each side a [`Block`] looks: one for each filter.
const NEAR: usize = 3;

/// Three 3 x 3 filters and a mix over all frequencies, which is added.
struct Block {
    conv: [Conv; 3],
    mix: [Mix; 2],
}

impl Block {
    fn load(w: &mut Weights, at: &mut usize, level: usize) -> Block {
        let i = *at;
        *at += 5;
        Block {
            conv: std::array::from_fn(|k| Conv::load(w, i + k, level)),
            mix: std::array::from_fn(|k| Mix::load(w, i + 3 + k)),
        }
    }

    /// Runs in place on `x`, which holds `frames x bins x channels`; `y`, of at
    /// least that size, and `z` are work space. Only the frames from `from` on are right
    /// afterwards; for them, `x` must be right from [`NEAR`] frames earlier on.
    fn run(&self, pool: &Pool, frames: usize, from: usize, x: &mut [f32], y: &mut [f32], z: &mut Vec<f32>) {
        let y = &mut y[..x.len()];
        self.conv[0].run(pool, frames, from.saturating_sub(2), x, y);
        self.conv[1].run(pool, frames, from.saturating_sub(1), y, x);
        self.conv[2].run(pool, frames, from, x, y);
        mix_both(&self.mix, pool, frames, from, y, x, z);
    }
}

pub struct Voice {
    /// Frequencies the network sees.
    bins: usize,
    /// Samples per frame of its spectrum.
    long: usize,
    /// Makes up for voices coming out slightly too quiet.
    gain: f32,
    /// Treats what lies above its frequencies like the ones just below.
    highs: bool,
    first: Filter,
    down: Vec<(Block, Filter)>,
    middle: Block,
    up: Vec<(Filter, Block)>,
    last: Filter,
    fft: LongFft,
    hann: Vec<f32>,
}

#[derive(Default)]
pub struct Work {
    /// The picture at each size, from the largest to the smallest.
    x: [Vec<f32>; LEVELS + 1],
    y: Vec<f32>,
    z: Vec<f32>,
    spec: Vec<f32>,
    /// What the network does not see: the frequencies above.
    above: Vec<Cpx>,
    /// Loudness of each frame just below them, before and after.
    edge: Vec<f32>,
}

/// The last frames of the picture at one size.
#[derive(Default)]
struct Picture {
    /// Frame `t` is at `t`, going round.
    frames: Vec<f32>,
    /// Which frames are here, and how many fit.
    from: isize,
    to: isize,
    room: isize,
    /// The end of the sound they were made from, or of the part of it that is
    /// still the same.
    heard: isize,
}

/// What a network found out about the sound so far. If it is asked again a moment
/// later, most of that sound is still the same.
///
/// Smaller pictures have longer frames, and a step can be shorter than those. So
/// there is one picture for each way the frames can fall on the sound. As nothing
/// is forgotten, a network knows of sound that is long out of its sight.
#[derive(Default)]
pub struct Memory {
    sound: Vec<Frame>,
    /// Where that sound begins, in frames of the largest picture.
    at: isize,
    /// The pictures on the way down, by size; the last ones are what goes into the
    /// middle.
    down: [Vec<Picture>; LEVELS + 1],
}

/// How many frames near the end of what was heard are worked out again, at each size,
/// because they did not know what follows. They hear up to [`NEAR`] frames of it,
/// but the outer ones matter so little that the scores stay the same.
const LATE: isize = 1;

/// Where to start working at each size, in frames from the start of the sound.
/// What a network remembers can be older than that, hence the signs.
#[derive(Default)]
struct Todo {
    /// The oldest frames there are.
    oldest: [isize; LEVELS + 1],
    /// On the way down: the first frame to look at, and the first to work out.
    begin: [isize; LEVELS + 1],
    fresh: [isize; LEVELS + 1],
    /// On the way up: the first frame that is needed.
    need: [isize; LEVELS + 1],
    /// The first frame of the work space.
    first: [isize; LEVELS + 1],
}

impl Memory {
    /// Moves on to `x`, which begins `later` samples after the last sound.
    fn follow(&mut self, x: &[Frame], later: usize) {
        if later.is_multiple_of(EVEN) && later < x.len() && self.sound.len() == x.len() {
            let same = later + self.sound[later..].iter().zip(x).take_while(|(a, b)| a == b).count();
            let same = self.at * HOP as isize + same as isize;
            self.at += (later / HOP) as isize;
            self.down.iter_mut().flatten().for_each(|p| p.heard = p.heard.min(same));
        } else {
            self.forget();
        }
        self.sound.clear();
        self.sound.extend_from_slice(x);
    }

    fn forget(&mut self) {
        // Far from zero, so that older frames have numbers too.
        self.at = 1 << 20;
        for (i, all) in self.down.iter_mut().enumerate() {
            all.resize_with(1 << i, Picture::default);
            all.iter_mut().for_each(|p| (p.from, p.to) = (0, 0));
        }
    }

    /// The picture at size `i` that fits the sound, and the number of the frame
    /// with which the sound begins.
    fn picture(&mut self, i: usize) -> (&mut Picture, isize) {
        (&mut self.down[i][self.at as usize % (1 << i)], self.at >> i)
    }

    /// `need` is the first frame of the result that is needed.
    fn plan(&mut self, frames: isize, need: isize, long: usize) -> Todo {
        let mut t = Todo::default();
        let start = self.at * HOP as isize;
        for i in 0..=LEVELS {
            // The first frame that the picture before is enough for.
            let least = if i == 0 { 0 } else { (t.oldest[i - 1] + 1) >> 1 };
            let (p, first) = self.picture(i);
            let mut known = (p.heard - start - long as isize / 2).div_euclid(HOP as isize) - LATE;
            for size in 1..=i {
                known = (known >> 1) - if size < LEVELS { LATE } else { 0 };
            }
            // Older ones will make room for new ones.
            let from = (p.from - first).max((frames >> i) - p.room);
            if p.to > p.from && known > from && known >= least {
                let near = if i < LEVELS { NEAR as isize } else { 0 };
                (t.oldest[i], t.fresh[i], t.begin[i]) = (from, known, (known - near).max(least).max(from));
            } else if i > 0 && 1 << i <= EVEN / HOP && t.fresh[0] > 0 {
                // Too long ago: the larger pictures go on, but not far enough back.
                self.forget();
                return self.plan(frames, need, long);
            } else {
                (t.oldest[i], t.fresh[i], t.begin[i]) = (least, least, least);
                // Enough for what comes, and for the pictures that are still missing.
                let more = [16, 12, 8, 8, 8, 6][i];
                let room = if i < 2 { ((frames - need) >> i) + more } else { (frames >> i) + more };
                (p.from, p.to) = (0, 0);
                if p.room < room {
                    (p.room, p.frames) = (room, vec![]);
                }
            }
        }
        t.need[0] = need;
        for i in 0..=LEVELS {
            if i > 0 {
                t.need[i] = (t.need[i - 1] - NEAR as isize) >> 1;
            }
            if t.need[i] < t.oldest[i] {
                if 1 << i <= EVEN / HOP && t.fresh[0] > 0 {
                    // This step is much longer than those before.
                    self.forget();
                    return self.plan(frames, need, long);
                }
                t.need[i] = t.oldest[i];
            }
            let next = if i < LEVELS { 2 * t.begin[i + 1] } else { isize::MAX };
            t.first[i] = t.begin[i].min(t.need[i] - NEAR as isize).min(next).max(t.oldest[i]);
        }
        t
    }

    /// Brings the frames before `fresh` into `x`, whose first frame is `first` and
    /// which ends with the sound, and remembers the others.
    fn swap(&mut self, pool: &Pool, i: usize, [first, fresh, end]: [isize; 3], row: usize, x: &mut [f32]) {
        let heard = self.at * HOP as isize + self.sound.len() as isize;
        let (p, begin) = self.picture(i);
        let room = p.room;
        p.frames.resize(room as usize * row, 0.0);
        p.from = if p.to == p.from { begin + fresh } else { p.from }.max(begin + end - room);
        (p.to, p.heard) = (begin + end, heard);
        let (known, now) = (Shards::new(&mut p.frames), Shards::new(x));
        pool.run((end - first) as usize, &|n| {
            let t = first + n as isize;
            if t >= fresh && t < end - room {
                return;
            }
            // SAFETY: every task has its own frame: those that are read are among the
            // last ones, too, so no two share a place.
            let (known, now) = unsafe { (known.piece((begin + t).rem_euclid(room) as usize * row, row), now.piece(n * row, row)) };
            if t < fresh { now.copy_from_slice(known) } else { known.copy_from_slice(now) }
        });
    }
}

impl Voice {
    pub fn new(size: Size) -> Voice {
        match size {
            Size::Small | Size::Middle => Self::load(include_bytes!("../model/voice-small.bin"), 2048, 12 * SHORT, 1.028, false),
            Size::Full => Self::load(include_bytes!("../model/voice.bin"), 3072, 15 * SHORT, 1.009, false),
        }
    }

    /// The network that keeps every sound but music, made from the small one.
    pub fn sounds() -> Voice {
        Self::load(include_bytes!("../model/sounds.bin"), 2048, 12 * SHORT, 1.0, true)
    }

    fn load(weights: &[u8], bins: usize, long: usize, gain: f32, highs: bool) -> Voice {
        let mut w = Weights::parse(weights);
        let w = &mut w;
        let first = Filter::conv(w, 0, 1);
        let mut i = 1;
        let mut down = vec![];
        for level in 0..LEVELS {
            let block = Block::load(w, &mut i, level);
            down.push((block, Filter::conv(w, i, 2)));
            i += 1;
        }
        let middle = Block::load(w, &mut i, LEVELS);
        let mut up = vec![];
        for level in (0..LEVELS).rev() {
            let grow = Filter::grow(w, i);
            i += 1;
            up.push((grow, Block::load(w, &mut i, level)));
        }
        let angle = |i: usize| 2.0 * std::f64::consts::PI * i as f64 / long as f64;
        Voice {
            bins,
            long,
            gain,
            highs,
            first,
            down,
            middle,
            up,
            last: Filter::conv(w, i, 1),
            fft: LongFft::new(SHORT, long / SHORT / 3),
            hann: (0..long).map(|i| (0.5 - 0.5 * angle(i).cos()) as f32).collect(),
        }
    }

    /// Runs the network in place on `spec`: `frames x bins x PARTS`.
    fn net(&self, pool: &Pool, w: &mut Work, frames: usize, todo: &Todo, memory: &mut Memory) {
        assert!(frames.is_multiple_of(GRAIN));
        let Work { x, y, z, spec, .. } = w;
        let near = NEAR as isize;
        let (mut end, mut bins) = (frames as isize, self.bins);
        // The largest picture that a block works on.
        let c = self.first.n;
        let from = todo.begin[0];
        let to = Shards::new(sized(&mut x[0], (end - todo.first[0]) as usize * bins * c));
        pool.run((end - from) as usize, &|n| {
            let t = from as usize + n;
            // SAFETY: every task writes its own frame.
            let to = unsafe { to.piece((from - todo.first[0]) as usize * bins * c + n * bins * c, bins * c) };
            self.first.run(&spec[t * bins * PARTS..][..bins * PARTS], PARTS, bins, true, to);
        });
        for (i, (block, f)) in self.down.iter().enumerate() {
            let c = f.m / 4;
            let row = bins * c;
            let [from, to] = &mut x[i..i + 2] else { unreachable!() };
            let (first, begin, fresh) = (todo.first[i], todo.begin[i], todo.fresh[i]);
            let from = &mut from[..(end - first) as usize * row];
            let rows = (end - begin) as usize;
            block.run(pool, rows, (fresh - begin) as usize, &mut from[(begin - first) as usize * row..], sized(y, rows * row), z);
            memory.swap(pool, i, [first, fresh, end], row, from);
            (end, bins) = (end / 2, bins / 2);
            let next = todo.first[i + 1];
            let to = Shards::new(sized(to, (end - next) as usize * bins * f.n));
            let (begin, parts) = (todo.begin[i + 1], bins.div_ceil(PART));
            pool.run((end - begin) as usize * parts, &|task| {
                let (t, b) = (begin + (task / parts) as isize, task % parts * PART);
                let n = PART.min(bins - b);
                SCRATCH.with_borrow_mut(|s| {
                    // Two frames side by side make every 2 x 2 square one piece.
                    let s = sized(&mut s[0], 4 * n * c);
                    for d in 0..2 {
                        let row = &from[((2 * t + d as isize - first) as usize * bins + b) * 2 * c..][..2 * n * c];
                        for (b, v) in row.chunks_exact(c).enumerate() {
                            s[(2 * b + d) * c..][..c].copy_from_slice(v);
                        }
                    }
                    // SAFETY: every task writes its own frame and bins.
                    f.run(s, f.m, n, true, unsafe { to.piece(((t - next) as usize * bins + b) * f.n, n * f.n) });
                })
            });
        }
        // What the blocks on the way up get: from the first frame that they look at.
        let start = |i: usize| (todo.need[i] - near).max(todo.oldest[i]);
        let row = bins * self.middle.conv[0].channels();
        let first = todo.first[LEVELS];
        let deep = &mut x[LEVELS][..(end - first) as usize * row];
        memory.swap(pool, LEVELS, [first, todo.fresh[LEVELS], end], row, deep);
        let (from, need) = (start(LEVELS), todo.need[LEVELS]);
        let rows = (end - from) as usize;
        self.middle.run(pool, rows, (need - from) as usize, &mut deep[(from - first) as usize * row..], sized(y, rows * row), z);
        for (i, (f, block)) in self.up.iter().enumerate() {
            let c = f.n / 4;
            let level = LEVELS - 1 - i;
            let [to, from] = &mut x[level..level + 2] else { unreachable!() };
            let (first, need, before) = (todo.first[level], todo.need[level + 1], todo.first[level + 1]);
            let all = Shards::new(&mut to[..(2 * end - first) as usize * 2 * bins * c]);
            let parts = bins.div_ceil(PART);
            pool.run((end - need) as usize * parts, &|task| {
                let (t, b) = (need + (task / parts) as isize, task % parts * PART);
                let n = PART.min(bins - b);
                SCRATCH.with_borrow_mut(|s| {
                    let s = sized(&mut s[0], n * f.n);
                    f.run(&from[((t - before) as usize * bins + b) * f.m..][..n * f.m], f.m, n, true, s);
                    // The oldest frame can be half of a pair. It gets what the next one gets.
                    let from = if t == need { start(level).min(2 * t) } else { 2 * t };
                    for at in from.max(first)..2 * t + 2 {
                        let d = (at - 2 * t).max(0) as usize;
                        // SAFETY: every task changes its own frames and bins.
                        let o = unsafe { all.piece(((at - first) as usize * bins + b) * 2 * c, 2 * n * c) };
                        for (o, v) in o.chunks_exact_mut(2 * c).zip(s.chunks_exact(4 * c)) {
                            o.iter_mut().zip(&v[2 * d * c..]).for_each(|(o, v)| *o *= v);
                        }
                    }
                })
            });
            (end, bins) = (2 * end, 2 * bins);
            let (row, from) = (bins * c, start(level));
            let rows = (end - from) as usize;
            let to = &mut to[(from - first) as usize * row..][..rows * row];
            block.run(pool, rows, (todo.need[level] - from) as usize, to, sized(y, rows * row), z);
        }
        let (row, first, need) = (bins * self.last.m, todo.first[0], todo.need[0]);
        let (from, to) = (&x[0], Shards::new(&mut spec[..]));
        pool.run((end - need) as usize, &|n| {
            let t = need + n as isize;
            // SAFETY: every task writes its own frame.
            let to = unsafe { to.piece(t as usize * bins * PARTS, bins * PARTS) };
            self.last.run(&from[(t - first) as usize * row..][..row], self.last.m, bins, false, to);
        });
    }

    /// Returns only the voices in `x`, whose length must be `HOP` times one
    /// less than a multiple of [`GRAIN`]. Only the samples from `from` on are
    /// right. With a `memory` and the number of samples since it was last used,
    /// what is known already is not worked out again.
    pub fn extract(&self, pool: &Pool, w: &mut Work, memory: Option<(&mut Memory, usize)>, x: &[Frame], from: usize, out: &mut Vec<Frame>) {
        let frames = x.len() / HOP + 1;
        assert!(x.len().is_multiple_of(HOP) && x.len() > self.long);
        let need = from.saturating_sub(self.long / 2) / HOP;
        let mut new = Memory::default();
        let (memory, later) = memory.unwrap_or((&mut new, usize::MAX));
        memory.follow(x, later);
        let todo = memory.plan(frames as isize, need as isize, self.long);
        let heard = need.min(todo.begin[0] as usize);
        let row = self.bins * PARTS;
        w.spec.resize(frames * row, 0.0);
        let top = if self.highs { self.long / 2 - self.bins } else { 0 };
        w.above.resize(frames * top * 2, Cpx::default());
        w.edge.resize(frames, 0.0);
        let (spec, above, edge) = (Shards::new(&mut w.spec), Shards::new(&mut w.above), Shards::new(&mut w.edge));
        let at = |f: usize, i: usize| (f * HOP + i) as isize - (self.long / 2) as isize;
        pool.run(frames - heard, &|f| WAVE.with_borrow_mut(|[z, work]| {
            let f = heard + f;
            // Left goes in the real part and right in the imaginary part.
            z.clear();
            z.extend((0..self.long).map(|i| {
                let p = at(f, i).unsigned_abs();
                let s = x[if p < x.len() { p } else { 2 * (x.len() - 1) - p }];
                Cpx { re: s[0] * self.hann[i], im: s[1] * self.hann[i] }
            }));
            self.fft.forward(z, work);
            // SAFETY: every task writes its own frame.
            let s = unsafe { spec.piece(f * row, row) };
            for (k, s) in s.chunks_exact_mut(PARTS).enumerate() {
                let (a, b) = (z[k], z[(self.long - k) % self.long]);
                s[0] = 0.5 * (a.re + b.re);
                s[1] = 0.5 * (a.im - b.im);
                s[2] = 0.5 * (a.im + b.im);
                s[3] = 0.5 * (b.re - a.re);
            }
            if top > 0 {
                // SAFETY: as above.
                let (o, e) = unsafe { (above.piece(f * top * 2, top * 2), edge.piece(f, 1)) };
                o[..top].copy_from_slice(&z[self.bins..][..top]);
                o[top..].copy_from_slice(&z[self.long - self.bins - top + 1..][..top]);
                e[0] = near_top(s);
            }
        }));
        self.net(pool, w, frames, &todo, memory);

        // Back to sound; the frames overlap, so they are added in order.
        let mut waves = std::mem::take(&mut w.y);
        waves.resize(frames * self.long * 2, 0.0);
        let to = Shards::new(&mut waves);
        pool.run(frames - need, &|f| WAVE.with_borrow_mut(|[z, work]| {
            let f = need + f;
            z.clear();
            z.resize(self.long, Cpx::default());
            for (k, s) in w.spec[f * row..][..row].chunks_exact(PARTS).enumerate() {
                // Conjugated, because a forward transform then works as inverse.
                let (l, r) = (Cpx { re: s[0], im: s[1] }, Cpx { re: s[2], im: s[3] });
                z[k] = Cpx { re: l.re - r.im, im: -(l.im + r.re) };
                if k > 0 {
                    z[self.long - k] = Cpx { re: l.re + r.im, im: l.im - r.re };
                }
            }
            if top > 0 {
                let g = (near_top(&w.spec[f * row..][..row]) / w.edge[f].max(1e-12)).sqrt().min(1.0);
                let (lo, hi) = w.above[f * top * 2..][..top * 2].split_at(top);
                let quieter = |v: &Cpx| Cpx { re: v.re * g, im: -v.im * g };
                z[self.bins..][..top].iter_mut().zip(lo).for_each(|(z, v)| *z = quieter(v));
                z[self.long - self.bins - top + 1..][..top].iter_mut().zip(hi).for_each(|(z, v)| *z = quieter(v));
            }
            self.fft.forward(z, work);
            // SAFETY: every task writes its own frame.
            let o = unsafe { to.piece(f * self.long * 2, self.long * 2) };
            for ((o, z), h) in o.chunks_exact_mut(2).zip(&*z).zip(&self.hann) {
                (o[0], o[1]) = (z.re * h / self.long as f32, -z.im * h / self.long as f32);
            }
        }));
        out.clear();
        out.resize(x.len(), [0.0; 2]);
        let to = Shards::new(out);
        // The first sample that any of the frames reaches.
        let first = (need * HOP).saturating_sub(self.long / 2) / HOP;
        pool.run(x.len() / HOP - first, &|hop| {
            let hop = first + hop;
            // SAFETY: every task writes its own samples.
            let o = unsafe { to.piece(hop * HOP, HOP) };
            let mut weight = [0.0; HOP];
            for f in need..frames {
                // Where these samples are in this frame.
                let from = (hop * HOP + self.long / 2) as isize - (f * HOP) as isize;
                let (skip, from) = ((-from).max(0) as usize, from.max(0) as usize);
                if skip >= HOP || from >= self.long {
                    continue;
                }
                let wave = waves[(f * self.long + from) * 2..][..(self.long - from) * 2].chunks_exact(2);
                for (((o, w), v), h) in o.iter_mut().zip(&mut weight).skip(skip).zip(wave).zip(&self.hann[from..]) {
                    *o = [o[0] + v[0], o[1] + v[1]];
                    *w += h * h;
                }
            }
            o.iter_mut().zip(&weight).for_each(|(o, w)| *o = o.map(|v| v * self.gain / w.max(1e-6)));
        });
        w.y = waves;
    }
}

/// Energy in the highest fifth of what a network sees of one frame.
fn near_top(spec: &[f32]) -> f32 {
    spec[spec.len() / 5 * 4..].iter().map(|v| v * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(v: Voice, level: f32, want: &[u8]) {
        let frames = 32;
        let bins = v.bins;
        let mut w = Work { spec: vec![0.0; frames * bins * PARTS], ..Work::default() };
        for i in 0..w.spec.len() {
            let (p, f, t) = (i / (bins * frames), i / frames % bins, i % frames);
            let v = (i * 7919 % 10007) as f32 / 10007.0 - 0.5;
            w.spec[(t * bins + f) * PARTS + p] = v * level / (1.0 + f as f32 / 32.0);
        }
        let mut m = Memory::default();
        m.follow(&vec![[0.0; 2]; (frames - 1) * HOP], usize::MAX);
        let todo = m.plan(frames as isize, 0, v.long);
        v.net(&Pool::new(4), &mut w, frames, &todo, &mut m);
        let want = want.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let (mut err, mut peak, mut n) = (0f32, 0f32, 0);
        for (i, want) in want.enumerate() {
            let (p, f, t) = (i / (bins.div_ceil(13) * frames), i / frames % bins.div_ceil(13) * 13, i % frames);
            err = err.max((w.spec[(t * bins + f) * PARTS + p] - want).abs());
            peak = peak.max(want.abs());
            n += 1;
        }
        assert!(n == PARTS * frames * bins.div_ceil(13) && peak > 0.1 && err < 1e-4 * peak, "error {err} of {peak}");
    }

    #[test]
    fn full_matches_reference() {
        matches(Voice::new(Size::Full), 20.0, include_bytes!("../tests/data/voice.bin"));
    }

    #[test]
    fn small_matches_reference() {
        matches(Voice::new(Size::Small), 20.0, include_bytes!("../tests/data/voice-small.bin"));
    }

    #[test]
    fn sounds_matches_reference() {
        matches(Voice::sounds(), 1.0, include_bytes!("../tests/data/sounds.bin"));
    }

    fn sound(n: usize) -> Vec<Frame> {
        (0..n).map(|i| [(i as f32 * 0.05).sin() * 0.3 + (i * 7919 % 10007) as f32 / 1e5, (i as f32 * 0.021).sin() * 0.2]).collect()
    }

    #[test]
    fn leaving_out_what_nobody_hears_changes_nothing() {
        let (pool, n) = (Pool::new(4), 63 * HOP);
        for v in [Voice::new(Size::Small), Voice::sounds()] {
            let (x, mut a, mut b) = (sound(n), vec![], vec![]);
            v.extract(&pool, &mut Work::default(), None, &x, 0, &mut a);
            v.extract(&pool, &mut Work::default(), None, &x, 40 * HOP + 7, &mut b);
            let err = a.iter().zip(&b).skip(40 * HOP + 7).flat_map(|(a, b)| [a[0] - b[0], a[1] - b[1]]).fold(0f32, |m, v| m.max(v.abs()));
            assert!(err < 1e-5, "{err}");
        }
    }

    /// Speech-like: bursts of tones that glide.
    fn talk(n: usize) -> Vec<Frame> {
        let mut turn = 0.0f32;
        let mut s = |i: usize| {
            let t = i as f32 / 44100.0;
            turn += (150.0 + 40.0 * (t * 9.0).sin()) * std::f32::consts::TAU / 44100.0;
            let loud = (t * 14.0).sin().max(0.0) * 0.1;
            (1..12).map(|k| (turn * k as f32).sin() / k as f32).sum::<f32>() * loud
        };
        (0..n).map(|i| [s(i) + (i as f32 * 0.03).sin() * 0.05; 2]).collect()
    }

    /// Any steps, look-ahead and changes of sound that was already heard.
    #[test]
    fn plans_fit_together() {
        let mut s = 7u32;
        let mut any = |n: usize| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as usize % n
        };
        for _ in 0..3000 {
            let frames = [64, 96, 160][any(3)];
            let ahead = any(frames / 2);
            let mut m = Memory::default();
            m.forget();
            for _ in 0..12 {
                let step = 4 * (1 + any(((frames - ahead) / 4).saturating_sub(6).max(1)));
                m.at += step as isize;
                let need = frames.saturating_sub(ahead + step + 6);
                let t = m.plan(frames as isize, need as isize, 6144);
                let heard = (m.at + frames as isize - 1) * HOP as isize;
                for i in 0..=LEVELS {
                    let end = (frames >> i) as isize;
                    let all = [t.oldest[i], t.first[i], t.begin[i], t.fresh[i], end - 1];
                    assert!(all.is_sorted(), "{step} of {frames}, size {i}: {all:?}");
                    assert!(t.first[i] <= t.need[i] && t.need[i] < end, "{step} of {frames}, {ahead} ahead, size {i}: {:?} {:?} {:?}", t.need, t.first, t.oldest);
                    let (p, first) = m.picture(i);
                    p.from = if p.to == p.from { first + t.fresh[i] } else { p.from }.max(first + end - p.room);
                    (p.to, p.heard) = (first + end, heard);
                }
            }
        }
    }

    #[test]
    fn short_steps_forget_nothing() {
        let (pool, n, v) = (Pool::new(4), 63 * HOP, Voice::new(Size::Small));
        let x = talk(n + 320 * HOP);
        let (mut m, mut later, mut best) = (Memory::default(), usize::MAX, [0.0f32; 3]);
        let (mut w, mut y) = (Work::default(), vec![]);
        for at in (0..=320 * HOP).step_by(4 * HOP) {
            v.extract(&pool, &mut w, Some((&mut m, later)), &x[at..][..n], 54 * HOP, &mut y);
            later = 4 * HOP;
        }
        let (mut all, mut few) = (vec![], vec![]);
        v.extract(&pool, &mut Work::default(), None, &x[320 * HOP - 320 * HOP..], 374 * HOP, &mut all);
        v.extract(&pool, &mut Work::default(), None, &x[320 * HOP..], 54 * HOP, &mut few);
        for i in 54 * HOP..n {
            let want = all[320 * HOP + i][0];
            let d = [y[i][0] - want, few[i][0] - want, want];
            best = std::array::from_fn(|k| best[k] + d[k] * d[k]);
        }
        println!("{best:?}");
        assert!(best[0] < 0.1 * best[1]);
    }

    #[test]
    fn remembering_is_as_good_as_starting_again() {
        let (pool, n, v) = (Pool::new(4), 63 * HOP, Voice::new(Size::Small));
        let x = talk(n + 300 * HOP);
        // Steps that fit more or fewer sizes, or none; and a jump.
        for steps in [[16; 5], [20; 5], [4; 5], [9; 5], [4, 12, 8, 16, 4], [16, 16, 70, 16, 16], [4, 24, 4, 36, 4], [48, 4, 60, 4, 4]] {
            let (mut w, mut m, mut at, mut later) = (Work::default(), Memory::default(), 64 * HOP, usize::MAX);
            let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
            let (mut remembered, mut again, mut all) = (0.0, 0.0, 0.0);
            for s in steps {
                v.extract(&pool, &mut w, Some((&mut m, later)), &x[at..][..n], 38 * HOP, &mut a);
                v.extract(&pool, &mut Work::default(), None, &x[at..][..n], 38 * HOP, &mut b);
                // Hears twice as much of what came before.
                v.extract(&pool, &mut Work::default(), None, &x[at - 64 * HOP..][..n + 64 * HOP], 102 * HOP, &mut c);
                for ((a, b), c) in a.iter().zip(&b).zip(&c[64 * HOP..]).skip(38 * HOP) {
                    remembered += (a[0] - c[0]).powi(2);
                    again += (b[0] - c[0]).powi(2);
                    all += c[0].powi(2);
                }
                (at, later) = (at + s * HOP, s * HOP);
            }
            println!("{steps:?}: remembered {:.1} dB, again {:.1} dB", 10.0 * (remembered / all).log10(), 10.0 * (again / all).log10());
            assert!(remembered < 1.2 * again + 1e-6 * all, "{steps:?}: {remembered} {again} of {all}");
        }
    }
}
