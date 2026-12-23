//! The few numeric loops the network spends its time in.
//!
//! Every loop is written once in plain Rust and compiled several times for
//! different instruction sets; the best one the CPU offers is used at run time.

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
