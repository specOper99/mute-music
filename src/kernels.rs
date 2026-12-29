//! The few numeric loops the network spends its time in.
//!
//! Every loop is written once in plain Rust and compiled several times for
//! different instruction sets; the best one the CPU offers is used at run time.

use crate::fft::Cpx;

/// Width of a packed weight panel.
pub const NR: usize = 16;

#[inline(always)]
fn fma<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Defines `pub fn $name(args)` that dispatches to per-CPU builds of `$body`.
macro_rules! multiversion {
    ($(#[$m:meta])* $name:ident = $body:ident ( $($a:ident : $t:ty),* )) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx2,fma")]
                unsafe fn v4($($a: $t),*) { $body::<true, 6>($($a),*) }
                #[target_feature(enable = "avx2,fma")]
                unsafe fn v3($($a: $t),*) { $body::<true, 6>($($a),*) }
                // SAFETY: the required CPU features were detected.
                match cpu_level() {
                    2 => return unsafe { v4($($a),*) },
                    1 => return unsafe { v3($($a),*) },
                    _ => $body::<false, 4>($($a),*),
                }
            }
            #[cfg(target_arch = "aarch64")]
            $body::<true, 6>($($a),*);
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            $body::<false, 4>($($a),*);
        }
    };
}

#[cfg(target_arch = "x86_64")]
fn cpu_level() -> u8 {
    use std::sync::OnceLock;
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let v3 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let v4 = v3
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq");
        let max = std::env::var("MUTE_MUSIC_CPU").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        (v3 as u8 + v4 as u8).min(max)
    })
}

/// Defines `pub fn $name(args)` that runs `$body` with the widest [`Lane`].
macro_rules! by_lane {
    ($(#[$m:meta])* $name:ident = $body:ident ( $($a:ident : $t:ty),* )) => {
        $(#[$m])*
        pub fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f")]
                unsafe fn v4($($a: $t),*) { $body::<x86::Avx512>($($a),*) }
                #[target_feature(enable = "avx2,fma")]
                unsafe fn v3($($a: $t),*) { $body::<x86::Avx2>($($a),*) }
                // SAFETY: the required CPU features were detected.
                match cpu_level() {
                    2 => return unsafe { v4($($a),*) },
                    1 => return unsafe { v3($($a),*) },
                    _ => {}
                }
            }
            #[cfg(target_arch = "aarch64")]
            $body::<arm::Neon>($($a),*);
            #[cfg(not(target_arch = "aarch64"))]
            $body::<[f32; NR]>($($a),*)
        }
    };
}

/// Packs an `m x n` matrix given by `get(row, col)` into column panels.
pub fn pack(m: usize, n: usize, out: &mut Vec<f32>, get: impl Fn(usize, usize) -> f32) {
    out.clear();
    out.resize(m * n.div_ceil(NR) * NR, 0.0);
    for (p, panel) in out.chunks_exact_mut((m * NR).max(1)).enumerate() {
        let w = NR.min(n - p * NR);
        for (r, row) in panel.chunks_exact_mut(NR).enumerate() {
            for (c, v) in row[..w].iter_mut().enumerate() {
                *v = get(r, p * NR + c);
            }
        }
    }
}

#[inline(always)]
fn micro<const F: bool, const R: usize>(
    a: &[f32], sa: usize, m: usize, panel: &[f32], w: usize, out: &mut [f32], so: usize,
) {
    assert!(a.len() >= (R - 1) * sa + m && panel.len() >= m * NR);
    let mut acc = [[0f32; NR]; R];
    for (i, b) in panel.chunks_exact(NR).take(m).enumerate() {
        let b: &[f32; NR] = b.try_into().unwrap();
        for (r, acc) in acc.iter_mut().enumerate() {
            // SAFETY: r < R and i < m, checked against the length above.
            let x = unsafe { *a.get_unchecked(r * sa + i) };
            for c in 0..NR {
                acc[c] = fma::<F>(x, b[c], acc[c]);
            }
        }
    }
    for (r, acc) in acc.iter().enumerate() {
        out[r * so..r * so + w].copy_from_slice(&acc[..w]);
    }
}

/// The same loop written with 512-bit instructions, which compilers avoid.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn micro512<const R: usize>(
    a: &[f32], sa: usize, m: usize, panel: &[f32], w: usize, out: &mut [f32], so: usize,
) {
    use std::arch::x86_64::*;
    assert!(a.len() >= (R - 1) * sa + m && panel.len() >= m * NR);
    let mut acc = [_mm512_setzero_ps(); R];
    for i in 0..m {
        // SAFETY: the indices are within the lengths checked above.
        unsafe {
            let b = _mm512_loadu_ps(panel.as_ptr().add(i * NR));
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = _mm512_fmadd_ps(_mm512_set1_ps(*a.get_unchecked(r * sa + i)), b, *acc);
            }
        }
    }
    for (r, acc) in acc.iter().enumerate() {
        let mut t = [0f32; NR];
        // SAFETY: `t` holds exactly one 512-bit vector.
        unsafe { _mm512_storeu_ps(t.as_mut_ptr(), *acc) };
        out[r * so..r * so + w].copy_from_slice(&t[..w]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn matmul512(a: &[f32], sa: usize, rows: usize, m: usize, b: &[f32], n: usize, out: &mut [f32], so: usize) {
    for p in 0..n.div_ceil(NR) {
        let panel = &b[p * m * NR..(p + 1) * m * NR];
        let w = NR.min(n - p * NR);
        let mut r = 0;
        while r < rows {
            let (a, o) = (&a[r * sa..], &mut out[r * so + p * NR..]);
            r += match rows - r {
                12.. => { micro512::<12>(a, sa, m, panel, w, o, so); 12 }
                8.. => { micro512::<8>(a, sa, m, panel, w, o, so); 8 }
                4.. => { micro512::<4>(a, sa, m, panel, w, o, so); 4 }
                _ => { micro512::<1>(a, sa, m, panel, w, o, so); 1 }
            };
        }
    }
}

#[inline(always)]
fn matmul_body<const F: bool, const MR: usize>(
    a: &[f32], sa: usize, rows: usize, m: usize, b: &[f32], n: usize, out: &mut [f32], so: usize,
) {
    for p in 0..n.div_ceil(NR) {
        let panel = &b[p * m * NR..(p + 1) * m * NR];
        let w = NR.min(n - p * NR);
        let mut r = 0;
        while r + MR <= rows {
            micro::<F, MR>(&a[r * sa..], sa, m, panel, w, &mut out[r * so + p * NR..], so);
            r += MR;
        }
        while r + 4 <= rows {
            micro::<F, 4>(&a[r * sa..], sa, m, panel, w, &mut out[r * so + p * NR..], so);
            r += 4;
        }
        while r < rows {
            micro::<F, 1>(&a[r * sa..], sa, m, panel, w, &mut out[r * so + p * NR..], so);
            r += 1;
        }
    }
}
multiversion!(matmul_auto = matmul_body(a: &[f32], sa: usize, rows: usize, m: usize, b: &[f32], n: usize, out: &mut [f32], so: usize)
);

/// `out[rows x n] = a[rows x m] * b`, with `b` made by [`pack`].
#[allow(clippy::too_many_arguments)]
pub fn matmul(a: &[f32], sa: usize, rows: usize, m: usize, b: &[f32], n: usize, out: &mut [f32], so: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_level() == 2 {
        // SAFETY: AVX-512 was detected.
        return unsafe { matmul512(a, sa, rows, m, b, n, out, so) };
    }
    matmul_auto(a, sa, rows, m, b, n, out, so)
}

/// Rows of the packed matrix that [`mix`] works on at a time.
pub const MIX: usize = 12;
/// Longest piece of a sum that [`mix`] does in one go, to stay in the fast cache.
const MIX_PART: usize = 512;

/// Packs an `m x n` matrix given by `get(row, col)` for [`mix`].
pub fn pack_mix(m: usize, n: usize, get: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mut out = vec![0.0; m * n.next_multiple_of(MIX)];
    for (g, group) in out.chunks_exact_mut((m * MIX).max(1)).enumerate() {
        for (r, row) in group.chunks_exact_mut(MIX).enumerate() {
            for (i, v) in row.iter_mut().enumerate().take(n - g * MIX) {
                *v = get(r, g * MIX + i);
            }
        }
    }
    out
}


#[inline(always)]
fn mix_body<L: Lane>(
    x: &[f32], c: usize, m: usize, w: &[f32], n: usize, k: &[f32], b: &[f32], plus: &[f32], out: &mut [f32],
) {
    const R: usize = MIX / 2;
    assert!(c.is_multiple_of(NR) && (plus.is_empty() || plus.len() >= n * c));
    assert!(x.len() >= m * c && out.len() >= n * c && w.len() >= m * n.next_multiple_of(MIX));
    assert!(k.is_empty() || k.len() >= c && b.len() >= c);
    for from in (0..m).step_by(MIX_PART) {
        let (len, last) = ((m - from).min(MIX_PART), from + MIX_PART >= m && !k.is_empty());
        for row in (0..n).step_by(R) {
            let rows = R.min(n - row);
            for p in (0..c).step_by(NR) {
                // SAFETY: every index is within the lengths checked above.
                unsafe {
                    let mut acc = [L::all(0.0); R];
                    if from > 0 {
                        for (r, acc) in acc.iter_mut().enumerate().take(rows) {
                            *acc = L::load(out.as_ptr().add((row + r) * c + p));
                        }
                    }
                    let mut w = w.as_ptr().add((row / MIX * m + from) * MIX + row % MIX);
                    let mut x = x.as_ptr().add(from * c + p);
                    for _ in 0..len {
                        let v = L::load(x);
                        for (r, acc) in acc.iter_mut().enumerate() {
                            *acc = v.times_plus(L::all(*w.add(r)), *acc);
                        }
                        w = w.wrapping_add(MIX);
                        x = x.wrapping_add(c);
                    }
                    for (r, acc) in acc.iter().enumerate().take(rows) {
                        let at = (row + r) * c + p;
                        let mut v = *acc;
                        if last {
                            v = v.times_plus(L::load(k.as_ptr().add(p)), L::load(b.as_ptr().add(p))).positive();
                            if !plus.is_empty() {
                                v = v.plus(L::load(plus.as_ptr().add(at)));
                            }
                        }
                        v.store(out.as_mut_ptr().add(at));
                    }
                }
            }
        }
    }
}
by_lane!(mix_lanes = mix_body(x: &[f32], c: usize, m: usize, w: &[f32], n: usize, k: &[f32], b: &[f32], plus: &[f32], out: &mut [f32]));

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
fn mix512(x: &[f32], c: usize, m: usize, w: &[f32], n: usize, k: &[f32], b: &[f32], plus: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    assert!(c.is_multiple_of(NR) && (plus.is_empty() || plus.len() >= n * c));
    assert!(x.len() >= m * c && out.len() >= n * c && w.len() >= m * n.next_multiple_of(MIX));
    assert!(k.is_empty() || k.len() >= c && b.len() >= c);
    let zero = _mm512_setzero_ps();
    for from in (0..m).step_by(MIX_PART) {
        let (len, last) = ((m - from).min(MIX_PART), from + MIX_PART >= m && !k.is_empty());
        for row in (0..n).step_by(MIX) {
            let rows = MIX.min(n - row);
            for p in (0..c).step_by(NR) {
                // SAFETY: every index is within the lengths checked above.
                unsafe {
                    let mut acc = [zero; MIX];
                    if from > 0 {
                        for (r, acc) in acc.iter_mut().enumerate().take(rows) {
                            *acc = _mm512_loadu_ps(out.as_ptr().add((row + r) * c + p));
                        }
                    }
                    let mut w = w.as_ptr().add(row * m + from * MIX);
                    let mut x = x.as_ptr().add(from * c + p);
                    for _ in 0..len {
                        let v = _mm512_loadu_ps(x);
                        for (r, acc) in acc.iter_mut().enumerate() {
                            *acc = _mm512_fmadd_ps(_mm512_set1_ps(*w.add(r)), v, *acc);
                        }
                        w = w.add(MIX);
                        x = x.wrapping_add(c);
                    }
                    for (r, acc) in acc.iter().enumerate().take(rows) {
                        let o = out.as_mut_ptr().add((row + r) * c + p);
                        let mut v = *acc;
                        if last {
                            let (k, b) = (_mm512_loadu_ps(k.as_ptr().add(p)), _mm512_loadu_ps(b.as_ptr().add(p)));
                            v = _mm512_max_ps(_mm512_fmadd_ps(v, k, b), zero);
                            if !plus.is_empty() {
                                v = _mm512_add_ps(v, _mm512_loadu_ps(plus.as_ptr().add((row + r) * c + p)));
                            }
                        }
                        _mm512_storeu_ps(o, v);
                    }
                }
            }
        }
    }
}

/// `out[n x c] = relu((w' * x) * k + b) + plus` for `x[m x c]` and an `m x n` matrix
/// `w` made by [`pack_mix`]. `c` is a multiple of [`NR`]; `plus` may be empty.
/// Without `k`, it is only `out = w' * x`.
#[allow(clippy::too_many_arguments)]
pub fn mix(x: &[f32], c: usize, m: usize, w: &[f32], n: usize, k: &[f32], b: &[f32], plus: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if cpu_level() == 2 {
        // SAFETY: AVX-512 was detected.
        return unsafe { mix512(x, c, m, w, n, k, b, plus, out) };
    }
    mix_lanes(x, c, m, w, n, k, b, plus, out)
}

#[inline(always)]
fn mix_end_body<L: Lane>(parts: &[&[f32]], k: &[f32], b: &[f32], out: &mut [f32]) {
    let c = k.len();
    assert!(c.is_multiple_of(NR) && b.len() == c && out.len().is_multiple_of(c));
    assert!(parts.iter().all(|p| p.len() == out.len()));
    // SAFETY: every index is within the lengths checked above.
    unsafe {
        for i in (0..out.len()).step_by(NR) {
            let sum = parts.iter().fold(L::all(0.0), |s, p| s.plus(L::load(p.as_ptr().add(i))));
            let (k, b) = (L::load(k.as_ptr().add(i % c)), L::load(b.as_ptr().add(i % c)));
            sum.times_plus(k, b).positive().store(out.as_mut_ptr().add(i));
        }
    }
}
by_lane!(
    /// Ends a [`mix`] whose sum was done in parts: `out = relu(sum * k + b)`.
    mix_end = mix_end_body(parts: &[&[f32]], k: &[f32], b: &[f32], out: &mut [f32])
);

// Winograd's way to do 3 x 3 filters: squares of 6 x 6 inputs are changed so that
// 36 plain products give 4 x 4 outputs, where the direct way needs 144.

/// Distance between the 36 parts of `tiles` squares; the gap keeps them from
/// competing for the same places in the cache.
pub fn square_stride(tiles: usize, c: usize) -> usize {
    tiles * c + NR
}

/// What a 3 x 3 filter becomes for each of the 36 parts.
pub fn square_weights(w: [[f32; 3]; 3]) -> [[f32; 6]; 6] {
    let change = |[a, b, c]: [f64; 3]| {
        let (d, e) = ((a + c) / -6.0, b / 6.0);
        let (f, g) = (a / 24.0 + c / 6.0, b / 12.0);
        [a / 4.0, d - e, d + e, f + g, f - g, c]
    };
    let half = w.map(|row| change(row.map(f64::from)));
    let mut out = [[0.0; 6]; 6];
    for v in 0..6 {
        for (u, x) in change([half[0][v], half[1][v], half[2][v]]).into_iter().enumerate() {
            out[u][v] = x as f32;
        }
    }
    out
}

/// [`NR`] numbers at once. Compilers do not see through the steps below by
/// themselves, so they are spelled out for each instruction set.
trait Lane: Copy {
    /// # Safety
    /// `p` must be valid for [`NR`] numbers, and the CPU must know the instructions.
    unsafe fn load(p: *const f32) -> Self;
    /// # Safety
    /// As for `load`.
    unsafe fn store(self, p: *mut f32);
    fn all(v: f32) -> Self;
    fn plus(self, o: Self) -> Self;
    fn minus(self, o: Self) -> Self;
    /// `self * k + o`
    fn times_plus(self, k: Self, o: Self) -> Self;
    fn positive(self) -> Self;
}

impl Lane for [f32; NR] {
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { p.cast::<Self>().read_unaligned() }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { p.cast::<Self>().write_unaligned(self) }
    }
    #[inline(always)]
    fn all(v: f32) -> Self {
        [v; NR]
    }
    #[inline(always)]
    fn plus(mut self, o: Self) -> Self {
        (0..NR).for_each(|i| self[i] += o[i]);
        self
    }
    #[inline(always)]
    fn minus(mut self, o: Self) -> Self {
        (0..NR).for_each(|i| self[i] -= o[i]);
        self
    }
    #[inline(always)]
    fn times_plus(mut self, k: Self, o: Self) -> Self {
        (0..NR).for_each(|i| self[i] = self[i] * k[i] + o[i]);
        self
    }
    #[inline(always)]
    fn positive(mut self) -> Self {
        (0..NR).for_each(|i| self[i] = self[i].max(0.0));
        self
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Lane;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Avx512(__m512);
    #[derive(Clone, Copy)]
    pub struct Avx2(__m256, __m256);

    // SAFETY of both: only used in functions that run after the CPU was asked.
    impl Lane for Avx512 {
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { Avx512(_mm512_loadu_ps(p)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { _mm512_storeu_ps(p, self.0) }
        }
        #[inline(always)]
        fn all(v: f32) -> Self {
            unsafe { Avx512(_mm512_set1_ps(v)) }
        }
        #[inline(always)]
        fn plus(self, o: Self) -> Self {
            unsafe { Avx512(_mm512_add_ps(self.0, o.0)) }
        }
        #[inline(always)]
        fn minus(self, o: Self) -> Self {
            unsafe { Avx512(_mm512_sub_ps(self.0, o.0)) }
        }
        #[inline(always)]
        fn times_plus(self, k: Self, o: Self) -> Self {
            unsafe { Avx512(_mm512_fmadd_ps(self.0, k.0, o.0)) }
        }
        #[inline(always)]
        fn positive(self) -> Self {
            unsafe { Avx512(_mm512_max_ps(self.0, _mm512_setzero_ps())) }
        }
    }

    impl Lane for Avx2 {
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { Avx2(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe {
                _mm256_storeu_ps(p, self.0);
                _mm256_storeu_ps(p.add(8), self.1);
            }
        }
        #[inline(always)]
        fn all(v: f32) -> Self {
            unsafe { Avx2(_mm256_set1_ps(v), _mm256_set1_ps(v)) }
        }
        #[inline(always)]
        fn plus(self, o: Self) -> Self {
            unsafe { Avx2(_mm256_add_ps(self.0, o.0), _mm256_add_ps(self.1, o.1)) }
        }
        #[inline(always)]
        fn minus(self, o: Self) -> Self {
            unsafe { Avx2(_mm256_sub_ps(self.0, o.0), _mm256_sub_ps(self.1, o.1)) }
        }
        #[inline(always)]
        fn times_plus(self, k: Self, o: Self) -> Self {
            unsafe { Avx2(_mm256_fmadd_ps(self.0, k.0, o.0), _mm256_fmadd_ps(self.1, k.1, o.1)) }
        }
        #[inline(always)]
        fn positive(self) -> Self {
            unsafe {
                let zero = _mm256_setzero_ps();
                Avx2(_mm256_max_ps(self.0, zero), _mm256_max_ps(self.1, zero))
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::Lane;
    use std::arch::aarch64::*;

    /// Every 64-bit ARM processor has these instructions.
    #[derive(Clone, Copy)]
    pub struct Neon([float32x4_t; 4]);

    // SAFETY of the arithmetic: see above.
    impl Lane for Neon {
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { Neon([vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))]) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            let [a, b, c, d] = self.0;
            unsafe {
                vst1q_f32(p, a);
                vst1q_f32(p.add(4), b);
                vst1q_f32(p.add(8), c);
                vst1q_f32(p.add(12), d);
            }
        }
        #[inline(always)]
        fn all(v: f32) -> Self {
            unsafe { Neon([vdupq_n_f32(v); 4]) }
        }
        #[inline(always)]
        fn plus(self, o: Self) -> Self {
            let ([a, b, c, d], [e, f, g, h]) = (self.0, o.0);
            unsafe { Neon([vaddq_f32(a, e), vaddq_f32(b, f), vaddq_f32(c, g), vaddq_f32(d, h)]) }
        }
        #[inline(always)]
        fn minus(self, o: Self) -> Self {
            let ([a, b, c, d], [e, f, g, h]) = (self.0, o.0);
            unsafe { Neon([vsubq_f32(a, e), vsubq_f32(b, f), vsubq_f32(c, g), vsubq_f32(d, h)]) }
        }
        #[inline(always)]
        fn times_plus(self, k: Self, o: Self) -> Self {
            let ([a, b, c, d], [e, f, g, h], [i, j, k, l]) = (self.0, k.0, o.0);
            unsafe { Neon([vfmaq_f32(i, a, e), vfmaq_f32(j, b, f), vfmaq_f32(k, c, g), vfmaq_f32(l, d, h)]) }
        }
        #[inline(always)]
        fn positive(self) -> Self {
            let [a, b, c, d] = self.0;
            unsafe {
                let zero = vdupq_n_f32(0.0);
                Neon([vmaxq_f32(a, zero), vmaxq_f32(b, zero), vmaxq_f32(c, zero), vmaxq_f32(d, zero)])
            }
        }
    }
}

#[inline(always)]
fn change<L: Lane>(x: [L; 6]) -> [L; 6] {
    let (four, less_four, less_five) = (L::all(4.0), L::all(-4.0), L::all(-5.0));
    let (a, b) = (x[2].times_plus(less_four, x[4]), x[1].times_plus(less_four, x[3]));
    let (c, d) = (x[4].minus(x[2]), x[3].minus(x[1]));
    let d = d.plus(d);
    [
        x[0].times_plus(four, x[2].times_plus(less_five, x[4])),
        a.plus(b),
        a.minus(b),
        c.plus(d),
        c.minus(d),
        x[1].times_plus(four, x[3].times_plus(less_five, x[5])),
    ]
}

#[inline(always)]
fn change_back<L: Lane>(x: [L; 6]) -> [L; 4] {
    let (a, b, c, d) = (x[1].plus(x[2]), x[1].minus(x[2]), x[3].plus(x[4]), x[3].minus(x[4]));
    [
        x[0].plus(a).plus(c),
        d.times_plus(L::all(2.0), b),
        c.times_plus(L::all(4.0), a),
        d.times_plus(L::all(8.0), b).plus(x[5]),
    ]
}

#[inline(always)]
fn squares_in_body<L: Lane>(rows: &[&[f32]; 6], first: usize, tiles: usize, c: usize, t: &mut [f32], out: &mut [f32]) {
    let gap = square_stride(tiles, c);
    assert!(c.is_multiple_of(NR) && t.len() >= (4 * tiles + 2) * 6 * c && out.len() >= 36 * gap);
    let none = [0f32; NR];
    // SAFETY: every index is within the lengths checked above, or here for `rows`.
    unsafe {
        for i in 0..4 * tiles + 2 {
            let bin = (4 * first + i).wrapping_sub(1);
            let there = rows.map(|r| bin < r.len() / c);
            for p in (0..c).step_by(NR) {
                let mut x = [L::all(0.0); 6];
                for d in 0..6 {
                    x[d] = L::load(if there[d] { rows[d].as_ptr().add(bin * c + p) } else { none.as_ptr() });
                }
                for (u, v) in change(x).into_iter().enumerate() {
                    v.store(t.as_mut_ptr().add((i * 6 + u) * c + p));
                }
            }
        }
        for i in 0..tiles {
            for u in 0..6 {
                for p in (0..c).step_by(NR) {
                    let mut x = [L::all(0.0); 6];
                    for (k, x) in x.iter_mut().enumerate() {
                        *x = L::load(t.as_ptr().add(((4 * i + k) * 6 + u) * c + p));
                    }
                    for (v, x) in change(x).into_iter().enumerate() {
                        x.store(out.as_mut_ptr().add((u * 6 + v) * gap + i * c + p));
                    }
                }
            }
        }
    }
}
by_lane!(
    /// Changes `tiles` squares, from bin `4 * first` on, of six neighbouring frames
    /// (empty where there is none) into 36 parts of `tiles x c`. `t` is work space.
    squares_in = squares_in_body(rows: &[&[f32]; 6], first: usize, tiles: usize, c: usize, t: &mut [f32], out: &mut [f32])
);

#[inline(always)]
fn squares_out_body<L: Lane>(x: &[f32], tiles: usize, c: usize, bias: &[f32], out: &mut [&mut [f32]]) {
    let gap = square_stride(tiles, c);
    assert!(c.is_multiple_of(NR) && x.len() >= 36 * gap && bias.len() >= c);
    assert!(out.iter().all(|o| o.len() >= 4 * tiles * c));
    // SAFETY: every index is within the lengths checked above.
    unsafe {
        for i in 0..tiles {
            for p in (0..c).step_by(NR) {
                let mut half = [[L::all(0.0); 4]; 6];
                for (u, half) in half.iter_mut().enumerate() {
                    let mut y = [L::all(0.0); 6];
                    for (v, y) in y.iter_mut().enumerate() {
                        *y = L::load(x.as_ptr().add((u * 6 + v) * gap + i * c + p));
                    }
                    *half = change_back(y);
                }
                let bias = L::load(bias.as_ptr().add(p));
                for b in 0..4 {
                    let y = change_back([half[0][b], half[1][b], half[2][b], half[3][b], half[4][b], half[5][b]]);
                    for (o, y) in out.iter_mut().zip(y) {
                        y.plus(bias).positive().store(o.as_mut_ptr().add((4 * i + b) * c + p));
                    }
                }
            }
        }
    }
}
by_lane!(
    /// Turns 36 finished parts back into up to four frames: `relu(x + bias)`.
    squares_out = squares_out_body(x: &[f32], tiles: usize, c: usize, bias: &[f32], out: &mut [&mut [f32]])
);

#[inline(always)]
fn depthwise5_body<const F: bool, const MR: usize>(
    x: &[f32], c: usize, len: usize, stride: usize, w: &[f32], bias: &[f32], out: &mut [f32],
) {
    let zero = [0f32; 512];
    let row = |i: isize| -> &[f32] {
        if i < 0 || i as usize >= len { &zero[..c] } else { &x[i as usize * c..][..c] }
    };
    let (w0, w1, w2, w3, w4) = (&w[..c], &w[c..2 * c], &w[2 * c..3 * c], &w[3 * c..4 * c], &w[4 * c..5 * c]);
    let bias = &bias[..c];
    for (l, o) in out.chunks_exact_mut(c).enumerate().take(len.div_ceil(stride)) {
        let i = (l * stride) as isize;
        let (a, b, d, e, f) = (row(i - 2), row(i - 1), row(i), row(i + 1), row(i + 2));
        for j in 0..c {
            let s = fma::<F>(a[j], w0[j], bias[j]);
            let s = fma::<F>(b[j], w1[j], s);
            let s = fma::<F>(d[j], w2[j], s);
            let s = fma::<F>(e[j], w3[j], s);
            o[j] = fma::<F>(f[j], w4[j], s);
        }
    }
}
multiversion!(
    /// Per-channel 5-tap convolution along `len` rows of `c` channels.
    depthwise5 = depthwise5_body(x: &[f32], c: usize, len: usize, stride: usize, w: &[f32], bias: &[f32], out: &mut [f32])
);

#[inline(always)]
fn stats(x: &[f32]) -> (f32, f32) {
    let (mut s, mut q) = (0f64, 0f64);
    for block in x.chunks(256) {
        let (mut a, mut b) = ([0f32; 16], [0f32; 16]);
        let it = block.chunks_exact(16);
        for &v in it.remainder() {
            a[0] += v;
            b[0] += v * v;
        }
        for v in it {
            for i in 0..16 {
                a[i] += v[i];
                b[i] += v[i] * v[i];
            }
        }
        s += a.iter().sum::<f32>() as f64;
        q += b.iter().sum::<f32>() as f64;
    }
    let mean = s / x.len() as f64;
    (mean as f32, (q / x.len() as f64 - mean * mean).max(0.0) as f32)
}

#[inline(always)]
fn norm_body<const F: bool, const MR: usize>(x: &mut [f32], g: &[f32], b: &[f32], eps: f32) {
    let c = g.len();
    let (mean, var) = stats(x);
    let k = 1.0 / (var + eps).sqrt();
    let b = &b[..c];
    for row in x.chunks_exact_mut(c) {
        for j in 0..c {
            row[j] = fma::<F>((row[j] - mean) * k, g[j], b[j]);
        }
    }
}
multiversion!(
    /// Normalises the whole buffer at once, then scales each channel.
    norm = norm_body(x: &mut [f32], g: &[f32], b: &[f32], eps: f32)
);

#[inline(always)]
fn row_norm_body<const F: bool, const MR: usize>(x: &mut [f32], groups: usize, g: &[f32], b: &[f32]) {
    let c = g.len();
    let w = c / groups;
    for row in x.chunks_exact_mut(c) {
        for ((v, g), b) in row.chunks_exact_mut(w).zip(g.chunks_exact(w)).zip(b.chunks_exact(w)) {
            let (mut s, mut q) = ([0f32; 8], [0f32; 8]);
            let it = v.chunks_exact(8);
            let mut rest = 0.0;
            for x in it.remainder() {
                rest += x;
            }
            for x in it {
                for i in 0..8 {
                    s[i] += x[i];
                }
            }
            let mean = (rest + s.iter().sum::<f32>()) / w as f32;
            let mut it = v.chunks_exact_mut(8);
            for x in &mut it {
                for i in 0..8 {
                    x[i] -= mean;
                    q[i] += x[i] * x[i];
                }
            }
            let mut rest = 0.0;
            for x in it.into_remainder() {
                *x -= mean;
                rest += *x * *x;
            }
            let k = 1.0 / ((rest + q.iter().sum::<f32>()) / w as f32 + 1e-5).sqrt();
            for j in 0..w {
                v[j] = fma::<F>(v[j] * k, g[j], b[j]);
            }
        }
    }
}
multiversion!(
    /// Normalises every row (split in `groups`), then scales each channel.
    row_norm = row_norm_body(x: &mut [f32], groups: usize, g: &[f32], b: &[f32])
);

#[inline(always)]
fn prelu_body<const F: bool, const MR: usize>(x: &mut [f32], slope: f32) {
    for v in x {
        *v = v.max(0.0) + slope * v.min(0.0);
    }
}
multiversion!(prelu = prelu_body(x: &mut [f32], slope: f32));

#[inline(always)]
fn prelu_each_body<const F: bool, const MR: usize>(x: &mut [f32], slope: &[f32]) {
    for row in x.chunks_exact_mut(slope.len()) {
        for (v, s) in row.iter_mut().zip(slope) {
            *v = v.max(0.0) + s * v.min(0.0);
        }
    }
}
multiversion!(prelu_each = prelu_each_body(x: &mut [f32], slope: &[f32]));

#[inline(always)]
fn fuse_body<const F: bool, const MR: usize>(loc: &mut [f32], gate: &[f32], add: &[f32]) {
    let n = loc.len();
    let (gate, add) = (&gate[..n], &add[..n]);
    for j in 0..n {
        loc[j] = fma::<F>(loc[j], gate[j], add[j]);
    }
}
multiversion!(
    /// `loc = loc * gate + add`
    fuse = fuse_body(loc: &mut [f32], gate: &[f32], add: &[f32])
);

#[inline(always)]
fn add_body<const F: bool, const MR: usize>(x: &mut [f32], y: &[f32], k: f32) {
    let n = x.len();
    let y = &y[..n];
    for j in 0..n {
        x[j] = fma::<F>(y[j], k, x[j]);
    }
}
multiversion!(
    /// `x += k * y`
    add = add_body(x: &mut [f32], y: &[f32], k: f32)
);

#[inline(always)]
fn add_each_body<const F: bool, const MR: usize>(x: &mut [f32], b: &[f32]) {
    for row in x.chunks_exact_mut(b.len()) {
        for (v, b) in row.iter_mut().zip(b) {
            *v += b;
        }
    }
}
multiversion!(
    /// Adds `b` to every row.
    add_each = add_each_body(x: &mut [f32], b: &[f32])
);

#[inline(always)]
fn scale_each_body<const F: bool, const MR: usize>(x: &[f32], w: &[f32], out: &mut [f32]) {
    let c = w.len();
    for (o, x) in out.chunks_exact_mut(c).zip(x.chunks_exact(c)) {
        for j in 0..c {
            o[j] = x[j] * w[j];
        }
    }
}
multiversion!(
    /// `out = x * w` for every row.
    scale_each = scale_each_body(x: &[f32], w: &[f32], out: &mut [f32])
);

#[inline(always)]
fn fft_stages_body<const F: bool, const MR: usize>(x: &mut [Cpx], twiddle: &[Cpx]) {
    let mut half = 1;
    while half < x.len() {
        let tw = &twiddle[half - 1..2 * half - 1];
        for block in x.chunks_exact_mut(2 * half) {
            let (a, b) = block.split_at_mut(half);
            for ((a, b), w) in a.iter_mut().zip(b).zip(tw) {
                let t = b.mul(*w);
                *b = Cpx { re: a.re - t.re, im: a.im - t.im };
                *a = Cpx { re: a.re + t.re, im: a.im + t.im };
            }
        }
        half *= 2;
    }
}
multiversion!(
    /// All steps of a transform whose length is a power of two, after reordering.
    fft_stages = fft_stages_body(x: &mut [Cpx], twiddle: &[Cpx])
);

#[inline(always)]
fn fft_join_body<const F: bool, const MR: usize>(parts: &[Cpx], turn: &[Cpx], out: &mut [Cpx]) {
    let (long, pieces) = (out.len(), turn.len() / out.len() + 1);
    let n = long / pieces;
    for (k, o) in out.chunks_exact_mut(n).enumerate() {
        o.copy_from_slice(&parts[..n]);
        for r in 1..pieces {
            let w = &turn[(r - 1) * long + k * n..][..n];
            for ((o, x), w) in o.iter_mut().zip(&parts[r * n..][..n]).zip(w) {
                let v = x.mul(*w);
                *o = Cpx { re: o.re + v.re, im: o.im + v.im };
            }
        }
    }
}
multiversion!(
    /// One long transform from the transforms of every `pieces`-th number.
    fft_join = fft_join_body(parts: &[Cpx], turn: &[Cpx], out: &mut [Cpx])
);

/// e^x, accurate to about 2e-7 relative; branch-free so it vectorises.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0;
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_57 + r * (0.041_666_4 + r * (0.008_333_5 + r * 0.001_394)))));
    p * f32::from_bits((((n + 12582912.0 + 127.0).to_bits()) & 0x1ff) << 23)
}

#[inline(always)]
pub fn sigmoid_scalar(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
fn sigmoid_body<const F: bool, const MR: usize>(x: &mut [f32]) {
    for v in x {
        *v = sigmoid_scalar(*v);
    }
}
multiversion!(sigmoid = sigmoid_body(x: &mut [f32]));

#[inline(always)]
fn softmax_body<const F: bool, const MR: usize>(x: &mut [f32], scale: f32) {
    let top = x.iter().fold(f32::MIN, |a, &b| if b > a { b } else { a });
    for v in x.iter_mut() {
        *v = exp((*v - top) * scale);
    }
    let mut s = [0f32; 16];
    let it = x.chunks_exact(16);
    s[0] += it.remainder().iter().sum::<f32>();
    for v in it {
        for i in 0..16 {
            s[i] += v[i];
        }
    }
    let k = 1.0 / s.iter().sum::<f32>();
    x.iter_mut().for_each(|v| *v *= k);
}
multiversion!(
    /// Softmax of `scale * x`.
    softmax = softmax_body(x: &mut [f32], scale: f32)
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_accurate() {
        for i in -8000..8000 {
            let x = i as f32 * 0.01;
            let (a, b) = (exp(x) as f64, (x as f64).exp());
            assert!(((a - b) / b).abs() < 5e-6, "exp({x}) = {a}, expected {b}");
        }
    }

    #[test]
    fn mix_matches_plain_loops() {
        for (m, n, c) in [(5, 1, 16), (1030, 25, 48), (96, 12, 32)] {
            let f = |i: usize| ((i * 7919 % 101) as f32 - 50.0) / 50.0;
            let x: Vec<f32> = (0..m * c).map(f).collect();
            let w = pack_mix(m, n, |r, col| f(r * n + col + 13));
            let (k, b): (Vec<f32>, Vec<f32>) = (0..c).map(|i| (f(i) * 0.1, f(i + 5))).unzip();
            let mut o = vec![1.0; n * c];
            mix(&x, c, m, &w, n, &k, &b, &[], &mut o);
            let want = |r: usize, j: usize| {
                let s: f32 = (0..m).map(|i| x[i * c + j] * f(i * n + r + 13)).sum();
                (s * k[j] + b[j]).max(0.0)
            };
            assert!((0..n * c).all(|i| (o[i] - want(i / c, i % c)).abs() < 1e-3));
            mix(&x, c, m, &w, n, &k, &b, &vec![2.0; n * c], &mut o);
            assert!((0..n * c).all(|i| (o[i] - 2.0 - want(i / c, i % c)).abs() < 1e-3));
            // The same in two parts.
            let half = m / 2;
            let part = |from: usize, len: usize| {
                let (w, mut o) = (pack_mix(len, n, |r, col| f((from + r) * n + col + 13)), vec![1.0; n * c]);
                mix(&x[from * c..], c, len, &w, n, &[], &[], &[], &mut o);
                o
            };
            mix_end(&[&part(0, half), &part(half, m - half)], &k, &b, &mut o);
            assert!((0..n * c).all(|i| (o[i] - want(i / c, i % c)).abs() < 1e-3));
        }
    }

    #[test]
    fn matmul_matches_plain_loops() {
        for (rows, m, n) in [(1, 1, 1), (13, 7, 33), (25, 132, 256), (6, 3, 16)] {
            let f = |i: usize| ((i * 7919 % 101) as f32 - 50.0) / 50.0;
            let a: Vec<f32> = (0..rows * m).map(f).collect();
            let b: Vec<f32> = (0..m * n).map(|i| f(i + 13)).collect();
            let mut p = Vec::new();
            pack(m, n, &mut p, |r, c| b[r * n + c]);
            let mut o = vec![0.0; rows * n];
            matmul(&a, m, rows, m, &p, n, &mut o, n);
            for r in 0..rows {
                for c in 0..n {
                    let e: f32 = (0..m).map(|k| a[r * m + k] * b[k * n + c]).sum();
                    assert!((o[r * n + c] - e).abs() < 1e-3);
                }
            }
        }
    }
}
