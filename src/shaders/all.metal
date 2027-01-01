// The programs of this folder once more, for Macs. What each one does is explained
// in the file with the same name; macOS itself compiles this when it is needed. Names
// end in _ here, because Metal has a few of them already.
#include <metal_stdlib>
using namespace metal;

struct Bend { uint rows, cols, a_row, b_row; };
struct Places { uint sequences, places, wide, sequence_step, place_step; };
struct Shares { uint batch, places, wide; };
struct Product { uint rows, cols, inner, a_row, b_row, c_row, a_next, b_next, c_next; };

// Shares what the 64 threads of a group have: first among eight, then all.
float total(float v, threadgroup float *part, uint me) {
    part[me] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me % 8 == 0) {
        for (uint i = 1; i < 8; i++) v += part[me + i];
        part[me] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = 0.0f;
    for (uint i = 0; i < 64; i += 8) v += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

float highest(float v, threadgroup float *part, uint me) {
    part[me] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me % 8 == 0) {
        for (uint i = 1; i < 8; i++) v = max(v, part[me + i]);
        part[me] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 64; i += 8) v = max(v, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

// Far from 0 this is 0 or 1; exp must not overflow there.
float gate(float v) {
    return 1.0f / (1.0f + exp(-clamp(v, -40.0f, 40.0f)));
}

float gelu_of(float v) {
    float x = v * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * abs(x));
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return v * (0.5f + 0.5f * sign(x) * (1.0f - p * exp(-min(x * x, 80.0f))));
}

kernel void bias_(device half *a [[buffer(0)]], device const half *b [[buffer(1)]], constant Bend &job [[buffer(8)]],
                  uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    uint c = group.y * 64 + me, at = group.x * job.a_row + c;
    if (c < job.cols) a[at] = half(float(a[at]) + float(b[c]));
}

kernel void add_(device half *a [[buffer(0)]], device const half *b [[buffer(1)]], constant Bend &job [[buffer(8)]],
                 uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    uint c = group.y * 64 + me, at = group.x * job.a_row + c;
    if (c < job.cols) a[at] = half(float(a[at]) + float(b[group.x * job.b_row + c]));
}

kernel void gelu_(device half *a [[buffer(0)]], device const half *b [[buffer(1)]], constant Bend &job [[buffer(8)]],
                  uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    uint c = group.y * 64 + me, at = group.x * job.a_row + c;
    if (c < job.cols) a[at] = half(gelu_of(float(a[at]) + float(b[c])));
}

kernel void tanh_(device half *a [[buffer(0)]], device const half *b [[buffer(1)]], constant Bend &job [[buffer(8)]],
                  uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    uint c = group.y * 64 + me, at = group.x * job.a_row + c;
    if (c < job.cols) a[at] = half(metal::tanh(clamp(float(a[at]) + float(b[c]), -20.0f, 20.0f)));
}

kernel void glu_(device const half *a [[buffer(0)]], device half *b [[buffer(1)]], constant Bend &job [[buffer(8)]],
                 uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    uint c = group.y * 64 + me, at = group.x * job.a_row + c;
    if (c < job.cols) b[group.x * job.b_row + c] = half(float(a[at]) * gate(float(a[at + job.cols])));
}

kernel void norm_(device const half *a [[buffer(0)]], device half *b [[buffer(1)]], device const half *g [[buffer(2)]], constant Bend &job [[buffer(8)]],
                  uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    threadgroup float part[64];
    uint from = group.x * job.a_row, to = group.x * job.b_row;
    float sum = 0.0f;
    for (uint i = me; i < job.cols; i += 64) { float v = float(a[from + i]); sum += v * v; }
    float k = sqrt(float(job.cols)) / max(sqrt(total(sum, part, me)), 1e-12f);
    for (uint i = me; i < job.cols; i += 64) b[to + i] = half(float(a[from + i]) * k * float(g[i]));
}

kernel void shares_(device half *a [[buffer(0)]], constant Shares &job [[buffer(8)]],
                    uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    threadgroup float part[64];
    uint at = (group.y * job.wide + group.x) * job.wide;
    float high = -1e30f, sum = 0.0f;
    for (uint i = me; i < job.places; i += 64) high = max(high, float(a[at + i]));
    high = highest(high, part, me);
    for (uint i = me; i < job.places; i += 64) sum += exp(float(a[at + i]) - high);
    sum = 1.0f / total(sum, part, me);
    for (uint i = me; i < job.wide; i += 64) a[at + i] = i < job.places ? half(exp(float(a[at + i]) - high) * sum) : half(0.0f);
}

kernel void heads_(device const half *a [[buffer(0)]], device const half *turn [[buffer(1)]], device half *q [[buffer(2)]], device half *k [[buffer(3)]],
                   device half *v [[buffer(4)]], constant Places &job [[buffer(8)]],
                   uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    uint s = group.x, p = group.y, h = group.z * 2 + me / 32, j = me % 32;
    uint from = (s * job.sequence_step + p * job.place_step) * 1536 + h * 64 + 2 * j, to = (s * 8 + h) * 64 * job.wide;
    float c = float(turn[(p * 32 + j) * 2]), d = float(turn[(p * 32 + j) * 2 + 1]);
    float q0 = float(a[from]), q1 = float(a[from + 1]), k0 = float(a[from + 512]), k1 = float(a[from + 513]);
    q[to + p * 64 + 2 * j] = half((q0 * c - q1 * d) * 0.125f);
    q[to + p * 64 + 2 * j + 1] = half((q1 * c + q0 * d) * 0.125f);
    k[to + 2 * j * job.wide + p] = half(k0 * c - k1 * d);
    k[to + (2 * j + 1) * job.wide + p] = half(k1 * c + k0 * d);
    v[to + p * 64 + 2 * j] = a[from + 1024];
    v[to + p * 64 + 2 * j + 1] = a[from + 1025];
}

kernel void gather_(device const half *o [[buffer(0)]], device const half *gates [[buffer(1)]], device half *b [[buffer(2)]], constant Places &job [[buffer(8)]],
                    uint3 group [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) {
    uint s = group.x, p = group.y, h = group.z, row = s * job.sequence_step + p * job.place_step;
    b[row * 512 + h * 64 + j] = half(float(o[((s * 8 + h) * job.wide + p) * 64 + j]) * gate(float(gates[row * 16 + h])));
}

// For every chip: each thread makes 4 x 4 numbers of a tile of 32 x 32.
kernel void matmul_(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], device half *c [[buffer(2)]], constant Product &job [[buffer(8)]],
                    uint3 group [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]]) {
    threadgroup half4 as[32][4], bs[16][8];
    uint row = group.y * 32, col = group.x * 32, z = group.z;
    uint a0 = z * job.a_next + row * job.a_row, b0 = z * job.b_next + col, c0 = z * job.c_next + row * job.c_row + col;
    uint nr = min(32u, job.rows - row), nc = min(32u, job.cols - col), y = me / 8 * 4, x = me % 8;
    float4 sum[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    for (uint k = 0; k < job.inner; k += 16) {
        for (uint i = 0; i < 2; i++) {
            uint t = me + i * 64, r = t / 4, q = t % 4, p = a0 + r * job.a_row + k + q * 4;
            as[r][q] = r < nr ? half4(a[p], a[p + 1], a[p + 2], a[p + 3]) : half4(0.0h);
            r = t / 8; q = t % 8; p = b0 + (k + r) * job.b_row + q * 4;
            bs[r][q] = q * 4 < nc ? half4(b[p], b[p + 1], b[p + 2], b[p + 3]) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < 4; q++) {
            float4 b0_ = float4(bs[q * 4][x]), b1 = float4(bs[q * 4 + 1][x]), b2 = float4(bs[q * 4 + 2][x]), b3 = float4(bs[q * 4 + 3][x]);
            for (uint r = 0; r < 4; r++) {
                float4 v = float4(as[y + r][q]);
                sum[r] += v[0] * b0_ + v[1] * b1 + v[2] * b2 + v[3] * b3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 4; r++)
        if (y + r < nr && x * 4 < nc) for (uint i = 0; i < 4; i++) c[c0 + (y + r) * job.c_row + x * 4 + i] = half(sum[r][i]);
}

// For chips with instructions for matrices of 8 x 8 (M1 and newer): four parts of
// 32 threads, each makes 32 x 32 numbers of a tile of 64 x 64.
kernel void matmul32_(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], device half *c [[buffer(2)]], constant Product &job [[buffer(8)]],
                      uint3 group [[threadgroup_position_in_grid]], uint part [[simdgroup_index_in_threadgroup]], uint me [[thread_index_in_simdgroup]]) {
    threadgroup float rooms[4][1024];
    uint row = group.y * 64 + part / 2 * 32, col = group.x * 64 + part % 2 * 32, z = group.z;
    if (row >= job.rows || col >= job.cols) return;
    uint a0 = z * job.a_next + row * job.a_row, b0 = z * job.b_next + col, c0 = z * job.c_next + row * job.c_row + col;
    uint nr = min(4u, (job.rows - row + 7) / 8), ns = min(4u, (job.cols - col) / 8);
    simdgroup_float8x8 sum[4][4];
    for (uint r = 0; r < 4; r++) for (uint s = 0; s < 4; s++) sum[r][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k = 0; k < job.inner; k += 8) {
        simdgroup_half8x8 v, w[4];
        for (uint s = 0; s < ns; s++) simdgroup_load(w[s], b + b0 + k * job.b_row + s * 8, job.b_row);
        for (uint r = 0; r < nr; r++) {
            simdgroup_load(v, a + a0 + r * 8 * job.a_row + k, job.a_row);
            for (uint s = 0; s < ns; s++) simdgroup_multiply_accumulate(sum[r][s], v, w[s], sum[r][s]);
        }
    }
    threadgroup float *room = rooms[part];
    for (uint r = 0; r < nr; r++) for (uint s = 0; s < ns; s++) simdgroup_store(sum[r][s], room + r * 256 + s * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row + me < job.rows) for (uint i = 0; i < 32 && col + i < job.cols; i++) c[c0 + me * job.c_row + i] = half(room[me * 32 + i]);
}

kernel void d_half_(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], device half *c [[buffer(2)]], constant Product &job [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint part [[simdgroup_index_in_threadgroup]], uint me [[thread_index_in_simdgroup]]) {
    threadgroup float rooms[4][1024];
    uint row = group.y * 64 + part / 2 * 32, col = group.x * 64 + part % 2 * 32, z = group.z;
    if (row >= job.rows || col >= job.cols) return;
    uint a0 = z * job.a_next + row * job.a_row, b0 = z * job.b_next + col, c0 = z * job.c_next + row * job.c_row + col;
    uint nr = min(4u, (job.rows - row + 7) / 8), ns = min(4u, (job.cols - col) / 8), a_row = job.a_row, b_row = job.b_row, inner = job.inner;
    simdgroup_float8x8 sum[4][4];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) sum[r][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k = 0; k < inner; k += 8) {
        simdgroup_half8x8 w[4];
        _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) if (s < ns) simdgroup_load(w[s], b + b0 + k * b_row + s * 8, b_row);
        _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; r++) if (r < nr) {
            simdgroup_half8x8 v;
            simdgroup_load(v, a + a0 + r * 8 * a_row + k, a_row);
            _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) if (s < ns) simdgroup_multiply_accumulate(sum[r][s], v, w[s], sum[r][s]);
        }
    }
    threadgroup float *room = rooms[part];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) simdgroup_store(sum[r][s], room + r * 256 + s * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row + me < job.rows && me < 32) for (uint i = 0; i < 32 && col + i < job.cols; i++) c[c0 + me * job.c_row + i] = half(room[me * 32 + i]);
}
kernel void d_half42_(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], device half *c [[buffer(2)]], constant Product &job [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint part [[simdgroup_index_in_threadgroup]], uint me [[thread_index_in_simdgroup]]) {
    threadgroup float rooms[4][512];
    uint row = group.y * 64 + part / 2 * 32, col = group.x * 32 + part % 2 * 16, z = group.z;
    if (row >= job.rows || col >= job.cols) return;
    uint a0 = z * job.a_next + row * job.a_row, b0 = z * job.b_next + col, c0 = z * job.c_next + row * job.c_row + col;
    uint nr = min(4u, (job.rows - row + 7) / 8), ns = min(2u, (job.cols - col) / 8), a_row = job.a_row, b_row = job.b_row, inner = job.inner;
    simdgroup_float8x8 sum[4][2];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) sum[r][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k = 0; k < inner; k += 8) {
        simdgroup_half8x8 w[2];
        _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) if (s < ns) simdgroup_load(w[s], b + b0 + k * b_row + s * 8, b_row);
        _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; r++) if (r < nr) {
            simdgroup_half8x8 v;
            simdgroup_load(v, a + a0 + r * 8 * a_row + k, a_row);
            _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) if (s < ns) simdgroup_multiply_accumulate(sum[r][s], v, w[s], sum[r][s]);
        }
    }
    threadgroup float *room = rooms[part];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 4; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) simdgroup_store(sum[r][s], room + r * 128 + s * 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row + me < job.rows && me < 32) for (uint i = 0; i < 16 && col + i < job.cols; i++) c[c0 + me * job.c_row + i] = half(room[me * 16 + i]);
}
kernel void d_half24_(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], device half *c [[buffer(2)]], constant Product &job [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint part [[simdgroup_index_in_threadgroup]], uint me [[thread_index_in_simdgroup]]) {
    threadgroup float rooms[4][512];
    uint row = group.y * 32 + part / 2 * 16, col = group.x * 64 + part % 2 * 32, z = group.z;
    if (row >= job.rows || col >= job.cols) return;
    uint a0 = z * job.a_next + row * job.a_row, b0 = z * job.b_next + col, c0 = z * job.c_next + row * job.c_row + col;
    uint nr = min(2u, (job.rows - row + 7) / 8), ns = min(4u, (job.cols - col) / 8), a_row = job.a_row, b_row = job.b_row, inner = job.inner;
    simdgroup_float8x8 sum[2][4];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) sum[r][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k = 0; k < inner; k += 8) {
        simdgroup_half8x8 w[4];
        _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) if (s < ns) simdgroup_load(w[s], b + b0 + k * b_row + s * 8, b_row);
        _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) if (r < nr) {
            simdgroup_half8x8 v;
            simdgroup_load(v, a + a0 + r * 8 * a_row + k, a_row);
            _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) if (s < ns) simdgroup_multiply_accumulate(sum[r][s], v, w[s], sum[r][s]);
        }
    }
    threadgroup float *room = rooms[part];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; s++) simdgroup_store(sum[r][s], room + r * 256 + s * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row + me < job.rows && me < 16) for (uint i = 0; i < 32 && col + i < job.cols; i++) c[c0 + me * job.c_row + i] = half(room[me * 32 + i]);
}
kernel void p_half_(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], device half *c [[buffer(2)]], constant Product &job [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint part [[simdgroup_index_in_threadgroup]], uint me [[thread_index_in_simdgroup]]) {
    threadgroup half as[32 * 16], bs[16 * 32]; threadgroup float rooms[4][256];
    uint row = group.y * 32, col = group.x * 32, z = group.z, all = part * 32 + me;
    uint a0 = z * job.a_next + row * job.a_row, b0 = z * job.b_next + col, c0 = z * job.c_next + row * job.c_row + col;
    uint nr = min(32u, job.rows - row), nc = min(32u, job.cols - col), a_row = job.a_row, b_row = job.b_row, inner = job.inner;
    simdgroup_float8x8 sum[2][2];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) sum[r][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k = 0; k < inner; k += 16) {
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; i++) {
            uint t = all * 4 + i, r = t / 16, q = t % 16;
            as[t] = r < nr ? half(a[a0 + r * a_row + k + q]) : half(0);
            r = t / 32; q = t % 32;
            bs[t] = q < nc ? half(b[b0 + (k + r) * b_row + q]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (uint q = 0; q < 2; q++) {
            simdgroup_half8x8 v[2], w[2];
            _Pragma("clang loop unroll(full)") for (uint i = 0; i < 2; i++) { simdgroup_load(v[i], as + (part / 2 * 16 + i * 8) * 16 + q * 8, 16); simdgroup_load(w[i], bs + q * 8 * 32 + part % 2 * 16 + i * 8, 32); }
            _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) simdgroup_multiply_accumulate(sum[r][s], v[r], w[s], sum[r][s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *room = rooms[part];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) simdgroup_store(sum[r][s], room + r * 8 * 16 + s * 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 8; i++) { uint t = me * 8 + i, r = part / 2 * 16 + t / 16, q = part % 2 * 16 + t % 16; if (r < nr && q < nc) c[c0 + r * job.c_row + q] = half(room[t]); }
}
kernel void p_float_(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]], device half *c [[buffer(2)]], constant Product &job [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint part [[simdgroup_index_in_threadgroup]], uint me [[thread_index_in_simdgroup]]) {
    threadgroup float as[32 * 16], bs[16 * 32]; threadgroup float rooms[4][256];
    uint row = group.y * 32, col = group.x * 32, z = group.z, all = part * 32 + me;
    uint a0 = z * job.a_next + row * job.a_row, b0 = z * job.b_next + col, c0 = z * job.c_next + row * job.c_row + col;
    uint nr = min(32u, job.rows - row), nc = min(32u, job.cols - col), a_row = job.a_row, b_row = job.b_row, inner = job.inner;
    simdgroup_float8x8 sum[2][2];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) sum[r][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k = 0; k < inner; k += 16) {
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; i++) {
            uint t = all * 4 + i, r = t / 16, q = t % 16;
            as[t] = r < nr ? float(a[a0 + r * a_row + k + q]) : float(0);
            r = t / 32; q = t % 32;
            bs[t] = q < nc ? float(b[b0 + (k + r) * b_row + q]) : float(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (uint q = 0; q < 2; q++) {
            simdgroup_float8x8 v[2], w[2];
            _Pragma("clang loop unroll(full)") for (uint i = 0; i < 2; i++) { simdgroup_load(v[i], as + (part / 2 * 16 + i * 8) * 16 + q * 8, 16); simdgroup_load(w[i], bs + q * 8 * 32 + part % 2 * 16 + i * 8, 32); }
            _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) simdgroup_multiply_accumulate(sum[r][s], v[r], w[s], sum[r][s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *room = rooms[part];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < 2; r++) _Pragma("clang loop unroll(full)") for (uint s = 0; s < 2; s++) simdgroup_store(sum[r][s], room + r * 8 * 16 + s * 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 8; i++) { uint t = me * 8 + i, r = part / 2 * 16 + t / 16, q = part % 2 * 16 + t % 16; if (r < nr && q < nc) c[c0 + r * job.c_row + q] = half(room[t]); }
}
