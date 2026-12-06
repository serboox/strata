// src/qwen35/q36_engine.cu - strata-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Strata's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --cases FILE (several such runs in one process), --bench-pp N / --bench-tg N.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/experts_used.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/igpu_experts.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/engine.hpp"
#include "q36_act_quant.cuh"
#include "q36_kernels.cuh"
#include "q36_overlap.hpp"
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq4xs_vnni.hpp"
#include "strata/kernels/cpu/strict_math.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#define _mm_prefetch(p, h) ((void) 0)
#define _MM_HINT_T2 0
#endif
#include <filesystem>
#include <future>
#include <fstream>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

namespace K = strata::kernels;
namespace MMQ = strata::prefill::mmq;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "strata-q36: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kThreads = 256;
constexpr int kChunkCells = 256;   // attention split-K chunk
constexpr int kGqa = 8;            // query heads per K / V head that k_attn_part_gqa serves
static_assert(kThreads == kChunkCells, "k_attn_part_gqa maps one thread to one cell of a chunk");

// Where the CPU pool and the VRAM slot copies read the routed experts from in the hybrid mode.  Mapped (the default): in
// place from the mapped GGUF, so the host holds only the page cache, which the kernel trims under memory pressure.
// Pinned (--experts pinned): a copy of every expert in pinned host memory, about the size of the experts and never
// swapped out; faster when the RAM is there.
bool experts_mapped = true;
// Where the token-embedding table lives.  Host (the default): in pinned host memory the GPU reads through PCIe, a
// token's row being a few KB; the table is 0.5 GiB of VRAM that a small card needs for context and experts.
bool embd_on_host = true;
// Experts mapped: ask the kernel to read the ranges a copy or a CPU job is about to need, so the disk reads of one expert
// overlap each other and the compute (the default) instead of each page fault waiting for its turn.
bool prefetch_experts = true;
// How a streamed prompt group gets from the file to the card: 1 - the reader thread, O_DIRECT reads into pinned buffers;
// 2 - the reader thread, copies from the mapped file; 0 - the copy from the mapped file in the calling thread.
int stream_io = 1;
// The K / V cache format: q8 (the default) - 8-bit blocks of 32 values with a half scale (ggml's q8_0, 34 bytes per 32
// values, 53% of FP16); f16 - plain halves.
bool kv_q8 = true;
// STRATA_Q36_ATTN_PER_HEAD=1: decode attention with one block per query head (k_attn_part) instead of per K / V head.
const bool attn_per_head = std::getenv("STRATA_Q36_ATTN_PER_HEAD") != nullptr;
// STRATA_Q36_FLASH_MIN=N: a prompt chunk whose keys reach past N positions runs its attention in tiles of keys with a running
// softmax (default 4096); up to N it keeps the row-wide softmax, bit for bit what the engine always computed.
const int flash_min = std::getenv("STRATA_Q36_FLASH_MIN") ? std::max(1, std::atoi(std::getenv("STRATA_Q36_FLASH_MIN"))) : 4096;
// STRATA_ROUTE_TRACE=<file>: every routed expert use, for replaying cache policies offline (uint32 layer << 16 | expert; a
// uint32 0xFFFF0000 | rows ends each layer's batch).
FILE* route_trace = nullptr;
constexpr int kQ8Block = 32;
struct BlockQ8 {
    __half d;
    int8_t q[kQ8Block];
};
__host__ __device__ inline size_t kv_row_bytes(int head_dim, bool q8) { return q8 ? (size_t) (head_dim / kQ8Block) * sizeof(BlockQ8) : (size_t) head_dim * sizeof(__half); }
void willneed(const void* p, size_t bytes) {
    if (!prefetch_experts || p == nullptr || bytes == 0) return;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095;
    // WILLNEED walks every page of the range even when all of it is cached, which costs more than the layer's dot products
    // do: ask only when the middle page of the range is not resident.
    unsigned char resident = 0;
    if (mincore((void*) (((uintptr_t) p + bytes / 2) & ~(uintptr_t) 4095), 1, &resident) == 0 && (resident & 1)) return;
    madvise((void*) a, bytes + ((uintptr_t) p - a), MADV_WILLNEED);
}
constexpr int kConvTile = 16;     // tokens per block of the prompt conv (k_conv_seq tile mode)

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__constant__ int c_zsig = 0;   // 1: the GDN norm's output gate is sigmoid(z) (qwen4exp), 0: SiLU(z) (qwen35moe)
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// Batch rows (several sessions decoded in one window, one token each): row t reads and writes the cache of session
/// slot[t] at cell[t]; its rotary position is cell[t] + delta[t].  Every field null: one session, the rows are its
/// consecutive cells *pos0 + t (the prompt, a verify window, a decode step).
struct RowSel {
    const int32_t* cell = nullptr;   // device [T]
    const int32_t* slot = nullptr;   // device [T]
    const int32_t* delta = nullptr;  // device [T]
    uint8_t* const* kc = nullptr;    // device [n_sessions]: this layer's K / V base of each session
    uint8_t* const* vc = nullptr;
};

/// One value of a cache row: stored (the 32 lanes of a warp together, the block's scale from their largest magnitude) or
/// loaded.  A row is HD halves, or HD / 32 BlockQ8.
__device__ __forceinline__ void kv_store(uint8_t* row, int i, float v, bool q8) {
    if (!q8) {
        reinterpret_cast<__half*>(row)[i] = __float2half(v);
        return;
    }
    float amax = fabsf(v);
    for (int off = kQ8Block / 2; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const __half d = __float2half(amax / 127.f);
    const float df = __half2float(d);
    BlockQ8* b = reinterpret_cast<BlockQ8*>(row) + i / kQ8Block;
    b->q[i % kQ8Block] = (int8_t) (df > 0.f ? max(-127, min(127, __float2int_rn(v / df))) : 0);
    if (i % kQ8Block == 0) b->d = d;
}
__device__ __forceinline__ float kv_load(const uint8_t* row, int i, bool q8) {
    if (!q8) return __half2float(reinterpret_cast<const __half*>(row)[i]);
    const BlockQ8* b = reinterpret_cast<const BlockQ8*>(row) + i / kQ8Block;
    return __half2float(b->d) * (float) b->q[i % kQ8Block];
}

#include "q4_kernels.cuh"

/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache, the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (llama.cpp's IMROPE with sections 11 / 11 / 10: pair p takes stream p % 3).
/// grid (H + HKV, T), block 256 (HD <= 256, a multiple of 32 for the q8 cache).
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, uint8_t* kc, uint8_t* vc, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int ctx, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, bool q8, RowSel rs) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        const size_t row = kv_row_bytes(HD, q8);
        kv_store(kc + ((size_t) kh * ctx + pos) * row, i, v, q8);
        kv_store(vc + ((size_t) kh * ctx + pos) * row, i, vx[((size_t) t * HKV + kh) * HD + i], q8);
    }
}

/// Split-K attention, one block per (chunk of 256 cells, query row): query row qi = t * H + h (t from t0) sees the
/// cells [0, *pos0 + t].  Writes the chunk's partial accumulator, max and sum; chunks past the query's cells write
/// nothing (the merge stops before them).  grid (n_chunk, n_rows), block 256, HD == 256.
__global__ void k_attn_part(const float* q, const uint8_t* kc, const uint8_t* vc, const int32_t* pos0, int t0, int H,
                            int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, bool q8,
                            RowSel rs) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kc) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    __syncthreads();
    const int p = p0 + j;
    const size_t rowb = kv_row_bytes(HD, q8);
    float s = -INFINITY;
    if (p < npos) {
        const uint8_t* kp = kc + ((size_t) kvh * ctx + p) * rowb;
        float a = 0.f;
        if (q8) {
            const BlockQ8* kb = reinterpret_cast<const BlockQ8*>(kp);
            for (int b = 0; b < HD / kQ8Block; ++b) {
                float part = 0.f;
                for (int i = 0; i < kQ8Block; ++i) part += qs[b * kQ8Block + i] * (float) kb[b].q[i];
                a += part * __half2float(kb[b].d);
            }
        } else {
            const __half* kh = reinterpret_cast<const __half*>(kp);
            for (int i = 0; i < HD; ++i) a += qs[i] * __half2float(kh[i]);
        }
        s = a * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const uint8_t* vp = vc + ((size_t) kvh * ctx + p0) * rowb;
    for (int k = 0; k < n; ++k) acc += sc[k] * kv_load(vp + (size_t) k * rowb, j, q8);
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}
/// k_attn_part for the q8 cache with head_dim 256 and kGqa query heads per K / V head, doing the same arithmetic in the same
/// order (so the same bits): one block per (chunk, row, K / V head) reads the chunk's K and V once for all kGqa heads
/// instead of once per head.  grid (n_chunk, n_rows / kGqa), block 256 (= kChunkCells).
template <int kAhead>   // cells whose V loads are issued together: 8 (the default) or 16 (STRATA_Q36_ATTN_AHEAD=16); the sums keep their order
__global__ void k_attn_part_gqa(const float* q, const uint8_t* kc, const uint8_t* vc, const int32_t* pos0, int t0, int H,
                                int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256, G = kGqa, kPad = kQ8Block + 4, kPtRow = 72;   // qs rows padded: the 8 lanes of a cell read distinct banks
    __shared__ __align__(16) float qs[G][HD / kQ8Block * kPad], sc[G][kChunkCells], red[G * kChunkCells + kChunkCells], dsm[kChunkCells];
    static_assert(sizeof(qs) >= sizeof(float) * G * kChunkCells, "et reuses qs");
    const int c = blockIdx.x, kvh = blockIdx.y % HKV, t = t0 + blockIdx.y / HKV;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kc) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    const size_t rowb = kv_row_bytes(HD, true);
    for (int g = 0; g < G; ++g) qs[g][j / kQ8Block * kPad + j % kQ8Block] = q[((size_t) t * H + kvh * G + g) * HD + j];
    __syncthreads();
    // Scores: 8 lanes per cell, one q8 block each, 32 cells per pass; a cell's block sums are added in block order.
    const int b = j & 7, cg = j >> 3;
    for (int pass = 0; pass < kChunkCells / 32; ++pass) {
        const int ci = pass * 32 + cg;
        const bool live = p0 + ci < npos;
        float part[G] = {};
        float d = 0.f;
        if (live) {
            const uint8_t* blk = kc + ((size_t) kvh * ctx + p0 + ci) * rowb + (size_t) b * sizeof(BlockQ8);
            d = __half2float(*reinterpret_cast<const __half*>(blk));
            const uint16_t* w = reinterpret_cast<const uint16_t*>(blk + sizeof(__half));
            float kf[kQ8Block];
#pragma unroll
            for (int i = 0; i < kQ8Block / 2; ++i) {
                const uint16_t v = w[i];
                kf[2 * i] = (float) (int8_t) (v & 0xff);
                kf[2 * i + 1] = (float) (int8_t) (v >> 8);
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < kQ8Block; i += 4) {
                    const float4 qv = *reinterpret_cast<const float4*>(&qs[g][b * kPad + i]);
                    acc = fmaf(qv.x, kf[i], acc);
                    acc = fmaf(qv.y, kf[i + 1], acc);
                    acc = fmaf(qv.z, kf[i + 2], acc);
                    acc = fmaf(qv.w, kf[i + 3], acc);
                }
                part[g] = acc;
            }
        }
        dsm[j] = d;
        float4* pw = reinterpret_cast<float4*>(&red[cg * kPtRow + b * G]);
        pw[0] = make_float4(part[0], part[1], part[2], part[3]);
        pw[1] = make_float4(part[4], part[5], part[6], part[7]);
        __syncwarp();
        float a = 0.f;
#pragma unroll
        for (int bb = 0; bb < 8; ++bb) a = fmaf(red[cg * kPtRow + bb * G + b], dsm[cg * 8 + bb], a);
        sc[b][ci] = live ? a * scale : -INFINITY;
        __syncwarp();
    }
    __syncthreads();
    // Softmax of the chunk per head: the same reduction trees as block_max / block_sum.
    float m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) red[g * kChunkCells + j] = sc[g][j];
    __syncthreads();
    for (int st = kChunkCells / 2; st > 0; st >>= 1) {
        if (j < st) {
#pragma unroll
            for (int g = 0; g < G; ++g) red[g * kChunkCells + j] = fmaxf(red[g * kChunkCells + j], red[g * kChunkCells + j + st]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < G; ++g) m[g] = red[g * kChunkCells];
    __syncthreads();
    float* et = &qs[0][0];   // the probabilities of cell k for the kGqa heads at et[k * kGqa], qs being done with
    float e[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        e[g] = p0 + j < npos ? expf(sc[g][j] - m[g]) : 0.f;
        red[g * kChunkCells + j] = e[g];
    }
    *reinterpret_cast<float4*>(&et[j * G]) = make_float4(e[0], e[1], e[2], e[3]);
    *reinterpret_cast<float4*>(&et[j * G + 4]) = make_float4(e[4], e[5], e[6], e[7]);
    __syncthreads();
    for (int st = kChunkCells / 2; st > 0; st >>= 1) {
        if (j < st) {
#pragma unroll
            for (int g = 0; g < G; ++g) red[g * kChunkCells + j] += red[g * kChunkCells + j + st];
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < G; ++g) l[g] = red[g * kChunkCells];
    // Values: one dim of all kGqa heads per thread, cells in order.
    const int n = min(kChunkCells, npos - p0);
    float acc[G] = {};
    const uint8_t* vp = vc + ((size_t) kvh * ctx + p0) * rowb + (size_t) (j / kQ8Block) * sizeof(BlockQ8);
    const int vi = (int) sizeof(__half) + j % kQ8Block;
    for (int k0 = 0; k0 < n; k0 += kAhead) {
        float d[kAhead];
        int8_t qv[kAhead];
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            if (k0 + u < n) {
                const uint8_t* blk = vp + (size_t) (k0 + u) * rowb;
                d[u] = __half2float(*reinterpret_cast<const __half*>(blk));
                qv[u] = (int8_t) blk[vi];
            }
        }
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            if (k0 + u < n) {
                const float v = d[u] * (float) qv[u];
                const float4 ea = *reinterpret_cast<const float4*>(&et[(k0 + u) * G]);
                const float4 eb = *reinterpret_cast<const float4*>(&et[(k0 + u) * G + 4]);
                acc[0] = fmaf(ea.x, v, acc[0]);
                acc[1] = fmaf(ea.y, v, acc[1]);
                acc[2] = fmaf(ea.z, v, acc[2]);
                acc[3] = fmaf(ea.w, v, acc[3]);
                acc[4] = fmaf(eb.x, v, acc[4]);
                acc[5] = fmaf(eb.y, v, acc[5]);
                acc[6] = fmaf(eb.z, v, acc[6]);
                acc[7] = fmaf(eb.w, v, acc[7]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) pacc[(((size_t) (t - t0) * H + kvh * G + g) * n_chunk + c) * HD + j] = acc[g];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (j == g) {
            const size_t o = ((size_t) (t - t0) * H + kvh * G + g) * n_chunk + c;
            pm[o] = m[g];
            pl[o] = l[g];
        }
    }
}
/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out, RowSel rs) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int nc = (npos + kChunkCells - 1) / kChunkCells;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = num / den * sigm(gate[gi]);
}

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void k_group(const int32_t* ids, int n_ent, int K_, int n_expert, const uint8_t* blobs, unsigned long long blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                        int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
__device__ __forceinline__ float pf_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/// Expert prefetch: the next layer's router logits guessed from this layer's residual stream.  Row t of x is
/// rms-normalised with the next layer's MoE norm weights `w`, then multiplied with that layer's router rows.
/// grid (T), block 256, n floats of dynamic shared memory.
/// grid (ceil(ne / 8), T): a block normalises its row again (2048 floats, cheap) and takes 8 experts, one per warp, so that T rows fill the card
/// instead of T blocks reading the whole router matrix each; every expert's dot product runs in the same order as before.
__global__ void k_pf_logits(const float* x, const float* w, const float* router, int n, int ne, float eps, float* logits) {
    extern __shared__ float hn[];
    __shared__ float red[8];
    const int t = blockIdx.y;
    const float* xr = x + (size_t) t * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = pf_warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float ss = 0.f;
    for (int i = 0; i < 8; ++i) ss += red[i];
    const float r = rsqrtf(ss / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += 256) hn[i] = xr[i] * r * w[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    if (e < ne) {
        const float* row = router + (size_t) e * n;
        float acc = 0.f;
        for (int i = lane; i < n; i += 32) acc += row[i] * hn[i];
        acc = pf_warp_sum(acc);
        if (lane == 0) logits[(size_t) t * ne + e] = acc;
    }
}
/// Expert prefetch: `pn` distinct experts out of the T rows' logits, taking the best of row 0, of row 1, ... and
/// round again, never one that already has a slot.  ids[j] is the j-th pick (-1: none left); slot_of (the next layer's
/// slot table, ne entries) gets slot_base + j for a pick and is otherwise left as it is; only `pn` picks are made, the
/// ids up to `pn_all` stay -1.  One block of 256 threads, ne <= 256.
__global__ void k_pf_select(const float* logits, int T, int ne, int pn, int pn_all, int slot_base, int32_t* ids, int32_t* slot_of) {
    __shared__ int chosen[256];
    __shared__ float wv[8];
    __shared__ int wi[8];
    for (int e = threadIdx.x; e < 256; e += 256) chosen[e] = e >= ne || slot_of[e] >= 0 ? -2 : -1;   // -2: resident
    __syncthreads();
    for (int j = 0; j < pn; ++j) {
        const float* row = logits + (size_t) (j % T) * ne;
        float best = -INFINITY;
        int bi = -1;
        for (int e = threadIdx.x; e < ne; e += 256)
            if (chosen[e] == -1 && (bi < 0 || row[e] > best)) {
                best = row[e];
                bi = e;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (bi < 0 || ov > best || (ov == best && oi < bi))) {
                best = ov;
                bi = oi;
            }
        }
        if ((threadIdx.x & 31) == 0) {
            wv[threadIdx.x >> 5] = best;
            wi[threadIdx.x >> 5] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = wv[0];
            int bidx = wi[0];
            for (int k = 1; k < 8; ++k)
                if (wi[k] >= 0 && (bidx < 0 || wv[k] > b || (wv[k] == b && wi[k] < bidx))) {
                    b = wv[k];
                    bidx = wi[k];
                }
            if (bidx >= 0) chosen[bidx] = j;
            ids[j] = bidx;
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < ne; e += 256)
        if (chosen[e] >= 0) slot_of[e] = slot_base + chosen[e];
    for (int j = pn + (int) threadIdx.x; j < pn_all; j += 256) ids[j] = -1;
}
/// Expert prefetch: the guessed experts' entries of a slot table back to -1 (the resident ones stay).  One block.
__global__ void k_pf_clear(int32_t* slot_of, const int32_t* ids, int pn, int slot_base) {
    const int j = threadIdx.x;
    if (j < pn && ids[j] >= 0 && slot_of[ids[j]] == slot_base + j) slot_of[ids[j]] = -1;
}
/// The prompt attention's FP16 operand: cells [0, P) of each KV head's K or V (cache rows ctx apart) into compact
/// [kvh][P][HD] halves.  grid1(HKV * P * HD).
__global__ void k_kv_f16(const uint8_t* cache, __half* out, int ctx, int P, int HD, int HKV, bool q8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per, cell = rest / HD;
    const int d = (int) (rest % HD);
    const size_t src = ((size_t) kvh * ctx + cell) * kv_row_bytes(HD, q8);
    out[i] = __float2half(kv_load(cache + src, d, q8));
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
/// The prompt attention over one tile of keys with a running softmax: writes the tile's FP16 weights exp(s - running max),
/// rescales the output rows accumulated so far and updates the running max and sum.  grid (nt, G), block 256; S holds
/// [G][nt][ldS] scores of the keys kb .. kb + kw, query t of the tile sits at position qpos0 + t.
__global__ void k_attn_online(const float* S, __half* W, float* O, float* fm, float* fl, int ldS, int nt, int kw, int kb, int qpos0,
                              int t0, float scale, int H, int G, int HD, int kvh) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, g = blockIdx.y;
    const float* row = S + ((size_t) g * nt + t) * ldS;
    __half* out = W + ((size_t) g * nt + t) * ldS;
    const int nvalid = max(0, min(kw, qpos0 + t + 1 - kb));
    const size_t mi = (size_t) (t0 + t) * H + kvh * G + g;
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < nvalid; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    const bool first = kb == 0;
    const float m_old = first ? -INFINITY : fm[mi];
    const float m_new = fmaxf(m_old, mx);
    const float c = first ? 0.f : expf(m_old - m_new);
    float sum = 0.f;
    for (int p = threadIdx.x; p < kw; p += blockDim.x) {
        float e = 0.f;
        if (p < nvalid) {
            e = expf(row[p] * scale - m_new);
            sum += e;
        }
        out[p] = __float2half(e);
    }
    sum = block_sum(sum, sh);
    float* o = O + mi * HD;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) o[d] = first ? 0.f : o[d] * c;
    if (threadIdx.x == 0) {
        fl[mi] = (first ? 0.f : fl[mi] * c) + sum;
        fm[mi] = m_new;
    }
}
/// The accumulated output rows divided by their softmax sums.  grid (nt, G), block 256.
__global__ void k_attn_norm(float* O, const float* fl, int t0, int H, int G, int HD, int kvh) {
    const size_t mi = (size_t) (t0 + blockIdx.x) * H + kvh * G + blockIdx.y;
    const float inv = 1.0f / fl[mi];
    float* o = O + mi * HD;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) o[d] *= inv;
}
__global__ void k_attn_softmax16(const float* S, __half* S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void k_gate_mul(float* att, const float* gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// Picture rows over the embeddings of a chunk: x[r] = img[map[r]] for the rows with map[r] >= 0 (the rows of a picture's
/// <|image_pad|> cells).  grid (T), block 256.
__global__ void k_put_rows(float* x, const float* img, const int32_t* map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[(size_t) r * n + i] = img[(size_t) m * n + i];
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
/// out[i] = b[i] - base for i < n: a group's expert bounds relative to its first sorted row.
__global__ void k_sub_bounds(const int32_t* b, int n, int32_t base, int32_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = b[i] - base;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
/// STRATA_Q36_HEAD2 kernels (see Engine::head_rows_pruned).  Row r of x [rows][n]: its maximum.
__global__ void k_row_max(const float* x, int n, float* out) {
    __shared__ float red[kThreads];
    x += (size_t) blockIdx.x * n;
    float v = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v = fmaxf(v, x[i]);
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = red[0];
}
/// The Euclidean norm of each of `rows` rows of h [rows][n].
__global__ void k_row_norm(const float* h, int n, float* out) {
    __shared__ float red[kThreads];
    h += (size_t) blockIdx.x * n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += h[i] * h[i];
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = sqrtf(red[0]);
}
/// cnt[t] += the number of tokens outside the listed subset whose bound |w_i| |h_t| (with room for the q8 rounding of h) reaches mx[t]:
/// those are the only tokens that could beat the subset's best logit.  grid (blocks over the vocabulary, rows).
__global__ void k_prune_count(const float* wnorm, const uint8_t* in_subset, int vocab, const float* hnorm, const float* mx, int32_t* cnt) {
    const int t = blockIdx.y;
    int c = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += gridDim.x * blockDim.x)
        if (!in_subset[i] && wnorm[i] * hnorm[t] * 1.05f >= mx[t]) ++c;
    if (c > 0) atomicAdd(&cnt[t], c);
}
/// pick[r] (an index into the subset) -> its token id.
__global__ void k_map_pick(int32_t* pick, const int32_t* ids, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) pick[r] = ids[pick[r]];
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A tile's history
    // is the three inputs before its first token (exactly the values the sequential loop carries); tile 0 reads the old history,
    // and, as the only writer, stores the new one: the last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float o0 = v0, o1 = v1, o2 = v2;
            const float old3[3] = {o0, o1, o2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 float* const* state_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                 const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    constexpr int S = 128, RG = 4, RPG = 32;
    if (state_tab) {   // batch rows, grid y = group (see k_conv_seq)
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        h += (size_t) r * C;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * (c_zsig ? 1.0f / (1.0f + __expf(-zz)) : zz / (1.0f + __expf(-zz)));
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (c_zsig ? 1.0f / (1.0f + __expf(-zz)) : zz / (1.0f + __expf(-zz)));
}

// ------------------------------------------------------------------------------------------------ the model
struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // qwen4exp: the gated residual of the mixer block and of the MoE block (down + inject as one matrix), and the n-gram module
    Mat hc_a_di, hc_a_up, hc_f_di, hc_f_up;
    const float *hc_a_norm = nullptr, *hc_f_norm = nullptr;
    const float *idx_q = nullptr, *idx_k = nullptr, *idx_qn = nullptr, *idx_kn = nullptr;   // the sparse attention's indexer
    const float *ple_key = nullptr, *ple_value = nullptr, *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    std::string src_path[3];    // the files the gate / up / down tensors are in, and where their data starts in them
    uint64_t src_off[3] = {};
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    // STRATA_IQ3S_4BIT=1: the gate and up matrices of every expert repacked into 4-bit codes (iq3s_repack_to_4bit), `rp_gsz` bytes per
    // expert each; the CPU jobs of the mapped path read these, the GPU paths keep the GGUF's own bytes
    uint8_t *rp_g = nullptr, *rp_u = nullptr;
    size_t rp_gsz = 0;
    uint8_t* rp_d = nullptr;    // the same layer's down matrices copied next to them: page-locked like rp_g and rp_u, `src_dsz` bytes per expert
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
    int pf_base = -1;           // expert prefetch: the slot index where this layer's guessed experts go (-1: none)
};

struct Model {
    strata::core::ModelGeometry g;
    std::shared_ptr<strata::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<std::tuple<const uint8_t*, uint8_t*, size_t>> packed;
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    // STRATA_Q36_DRAFT_LIST=<file of int32 token ids>: the MTP drafts pick among these rows of the output matrix only (a copy of
    // them in VRAM).  A draft only proposes and the verify pass keeps the full matrix, so the text does not change.
    Mat head_sub;
    std::vector<int32_t> draft_ids;
    std::vector<float> head_norm;   // STRATA_Q36_HEAD2: the Euclidean norm of every row of a Q6_K output matrix
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
    // qwen4exp: the final mixer (the output norm), the n-gram table (host: mapped from its shard) and the MTP block's head mixer
    bool q4 = false;
    Mat hc_out_down, hc_out_up, mtp_hc_down, mtp_hc_up;
    const float *hc_out_norm = nullptr, *mtp_hc_norm = nullptr;
    const uint8_t* ple_table = nullptr;
    int ple_type = -1;
    size_t ple_row = 0;
    int64_t ple_rows = 0;
};

constexpr size_t kMmqTail = 4096;
size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE binary16 -> f32 by hand. __ushort_as_half is a __device__ intrinsic and
// upload_f32 runs on the host, so a CUDA toolkit older than 12.5 refuses the
// call; widen the bits here instead, the way bf16_to_f32 does.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);                   // inf / nan
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else {
        std::fprintf(stderr, "strata-q36: %s is %s, expected F32, BF16, F16 or Q8_0\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    if (m.g.family != strata::ModelFamily::Qwen35Moe && m.g.family != strata::ModelFamily::Qwen4Exp) {
        err = "strata-q36 runs Qwen3.6-35B-A3B (qwen35moe) and Qwen4-35B-A3B (qwen4exp) files only";
        return false;
    }
    m.q4 = m.g.family == strata::ModelFamily::Qwen4Exp;
    size_t checked = 0;
    if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    const auto& g = m.g;
    if (m.q4 && g.has_indexer() && (g.n_head != 8 * g.n_head_kv || g.idx_key_dim > 128 || g.idx_q_heads * g.idx_key_dim > 1024)) {
        err = "a sparse-attention geometry the kernels do not take (8 query heads per KV head, indexer key length <= 128, heads x key length <= 1024)";
        return false;
    }
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)";
        return false;
    }
    const int64_t file_top_k = m.top_k;
    if (!strata::core::resolve_experts_used(std::getenv(strata::core::kExpertsUsedEnv), file_top_k, m.top_k, err)) return false;
    if (m.top_k != file_top_k) {
        m.g.n_expert_used = m.top_k;
        std::fprintf(stderr, "strata-q36: %s: %lld of the model's %lld routed experts per token\n", strata::core::kExpertsUsedEnv,
                     (long long) m.top_k, (long long) file_top_k);
    }
    const std::string p = std::string(strata::model_family_arch(m.g.family)) + ".";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    uint64_t bytes = 0;
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "strata-q36: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(s).tensor_data(*t));
    };
    // a matrix, or `rows` of its rows from row `row0` (qwen4exp's fused tensors hold two matrices one after the other)
    auto mat = [&](const std::string& name, int64_t row0 = 0, int64_t rows = -1) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = rows < 0 ? (int) t->shape[1] : (int) rows;
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "strata-q36: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const size_t rb = row_bytes(w.type, w.n_in);
        const uint8_t* src = gm.shard(s).tensor_data(*t) + (size_t) row0 * rb;
        const uint64_t nb = rows < 0 ? strata::tensor_payload_bytes(*t) : (uint64_t) rows * rb;
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // STRATA_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(src, packed.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            m.packed.emplace_back(d, pd, (size_t) nb);
            bytes += nb;
        }
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0;
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || strata::core::is_qsa_layer(g, l);
        if (m.q4) {
            y.hc_a_di = mat(L(l, "hc_attn_down_inject.weight"));
            y.hc_a_up = mat(L(l, "hc_attn_up.weight"));
            y.hc_a_norm = f32(L(l, "hc_attn_norm.weight"));
            y.hc_f_di = mat(L(l, "hc_ffn_down_inject.weight"));
            y.hc_f_up = mat(L(l, "hc_ffn_up.weight"));
            y.hc_f_norm = f32(L(l, "hc_ffn_norm.weight"));
            if (g.has_ple() && l == g.ple_layer) {
                y.ple_key = f32(L(l, "ple_key.weight"));
                y.ple_value = f32(L(l, "ple_value.weight"));
                y.ple_nk = f32(L(l, "ple_norm_key.weight"));
                y.ple_nq = f32(L(l, "ple_norm_query.weight"));
                y.ple_nc = f32(L(l, "ple_norm_conv.weight"));
                y.ple_conv = f32(L(l, "ple_conv1d.weight"));
            }
        } else {
            y.attn_norm = f32(L(l, "attn_norm.weight"));
            y.post_norm = f32(L(l, "post_attention_norm.weight"));
        }
        if (!y.attn) {
            if (m.q4) {
                y.qkv = mat(L(l, "attn_qkv_gate.weight"), 0, g.ssm_conv_channels);
                y.zg = mat(L(l, "attn_qkv_gate.weight"), g.ssm_conv_channels, g.ssm_value_dim);
                const float* ba = f32(L(l, "ssm_beta_alpha.weight"));   // beta rows, then alpha rows
                y.beta = ba;
                y.alpha = ba + (size_t) g.ssm_v_heads * g.n_embd;
            } else {
                y.qkv = mat(L(l, "attn_qkv.weight"));
                y.zg = mat(L(l, "attn_gate.weight"));
                y.alpha = f32(L(l, "ssm_alpha.weight"));
                y.beta = f32(L(l, "ssm_beta.weight"));
            }
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
            if (m.q4 && g.has_indexer()) {
                y.idx_q = f32(L(l, "indexer.q_proj.weight"));
                y.idx_k = f32(L(l, "indexer.k_proj.weight"));
                y.idx_qn = f32(L(l, "indexer.q_norm.weight"));
                y.idx_kn = f32(L(l, "indexer.k_norm.weight"));
            }
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        CK(cudaFree(const_cast<float*>(y.router)));   // router_ext starts with the same rows
        y.router = y.router_ext;
        bytes += (size_t) g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSTRATA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
        y.src_path[0] = gm.shard(sg).path();
        y.src_path[1] = gm.shard(su).path();
        y.src_path[2] = gm.shard(sd).path();
        y.src_off[0] = gm.shard(sg).data_start() + tg->offset;
        y.src_off[1] = gm.shard(su).data_start() + tu->offset;
        y.src_off[2] = gm.shard(sd).data_start() + td->offset;
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        if (m.q4) {   // the block's own final mixer takes the place of the shared head norm
            m.mtp_hc_down = mat(L(l, "nextn.hc_head_down.weight"));
            m.mtp_hc_up = mat(L(l, "nextn.hc_head_up.weight"));
            m.mtp_hc_norm = f32(L(l, "nextn.hc_head_norm.weight"));
        } else {
            m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
        }
    }
    if (m.q4) {
        m.hc_out_down = mat("output_hc_down.weight");
        m.hc_out_up = mat("output_hc_up.weight");
        m.hc_out_norm = f32("output_hc_norm.weight");
        int one = 1;
        CK(cudaMemcpyToSymbol(c_zsig, &one, sizeof one));
        if (g.has_ple()) {
            size_t s = 0;
            const strata::TensorInfo* tt = find("per_layer_token_embd.weight", s);
            const int ty = (int) tt->type;
            if (tt->shape.size() != 2 || (int64_t) tt->shape[0] != g.ple_head_dim ||
                (ty != 20 && ty != 8 && ty != 7 && ty != 30 && ty != 1)) {
                err = "per_layer_token_embd.weight is " + std::string(tt->type_name()) + ", the n-gram table must be IQ4_NL, Q5_1, Q8_0, BF16 or F16 with " +
                      std::to_string(g.ple_head_dim) + " values per row";
                return false;
            }
            int64_t need = 0;
            for (int64_t h = 0; h < g.ple_heads(); ++h) need = std::max<int64_t>(need, (int64_t) (g.ple_offset[h] + g.ple_vocab[h]));
            m.ple_type = ty;
            m.ple_rows = (int64_t) tt->shape[1];
            m.ple_row = ty == 30 || ty == 1 ? (size_t) g.ple_head_dim * 2 : row_bytes(ty, g.ple_head_dim);
            m.ple_table = gm.shard(s).tensor_data(*tt);
            if (m.ple_rows < need) {
                err = "per_layer_token_embd.weight has " + std::to_string(m.ple_rows) + " rows, the heads reach row " + std::to_string(need);
                return false;
            }
        }
    } else {
        m.out_norm = f32("output_norm.weight");
    }
    m.head = mat("output.weight");
    if (const char* list_path = std::getenv("STRATA_Q36_DRAFT_LIST")) {
        std::ifstream in(list_path, std::ios::binary);
        std::vector<int32_t> ids;
        int32_t v;
        while (in.read(reinterpret_cast<char*>(&v), 4))
            if (v >= 0 && v < m.head.n_out) ids.push_back(v);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        size_t hs = 0;
        const strata::TensorInfo* ht = find("output.weight", hs);
        const size_t rb = row_bytes(m.head.type, m.head.n_in);
        if (ids.empty() || rb == 0 || ht == nullptr) {
            std::fprintf(stderr, "strata-q36: STRATA_Q36_DRAFT_LIST %s holds no usable token ids: the drafts use the whole vocabulary\n", list_path);
        } else {
            std::vector<uint8_t> rows(ids.size() * rb);
            const uint8_t* src = gm.shard(hs).tensor_data(*ht);
            for (size_t i = 0; i < ids.size(); ++i) std::memcpy(rows.data() + i * rb, src + (size_t) ids[i] * rb, rb);
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, rows.size()));
            CK(cudaMemcpy(d, rows.data(), rows.size(), cudaMemcpyHostToDevice));
            bytes += rows.size();
            m.head_sub = m.head;
            m.head_sub.d = d;
            m.head_sub.n_out = (int) ids.size();
            m.draft_ids = std::move(ids);
            std::fprintf(stderr, "strata-q36: the MTP drafts pick among %zu tokens (%.1f MiB of the output matrix)\n", m.draft_ids.size(),
                         (double) (m.draft_ids.size() * rb) / (1 << 20));
        }
    }
    if (std::getenv("STRATA_Q36_HEAD2") != nullptr && m.head.type == 14 && m.head_sub.d != nullptr) {   // Q6_K: 210 bytes per 256 weights
        size_t hs = 0;
        const strata::TensorInfo* ht = find("output.weight", hs);
        const uint8_t* src = gm.shard(hs).tensor_data(*ht);
        const size_t rb = row_bytes(14, m.head.n_in);
        m.head_norm.assign((size_t) m.head.n_out, 0.f);
        for (int r = 0; r < m.head.n_out; ++r) {
            double sum = 0;
            for (int b = 0; b < m.head.n_in / 256; ++b) {
                const uint8_t* blk = src + (size_t) r * rb + (size_t) b * 210;
                const uint8_t *ql = blk, *qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t dh;
                std::memcpy(&dh, blk + 208, 2);
                const float d = f16_to_f32(dh);
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const double y1 = (double) d * sc[is] * q1, y2 = (double) d * sc[is + 2] * q2;
                        const double y3 = (double) d * sc[is + 4] * q3, y4 = (double) d * sc[is + 6] * q4;
                        sum += y1 * y1 + y2 * y2 + y3 * y3 + y4 * y4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            m.head_norm[(size_t) r] = (float) std::sqrt(sum);
        }
        std::fprintf(stderr, "strata-q36: STRATA_Q36_HEAD2: row norms of the output matrix computed\n");
    }
    {
        size_t s = 0;
        const strata::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        if (embd_on_host) {
            uint8_t* h = nullptr;
            CK(cudaHostAlloc((void**) &h, nb, cudaHostAllocMapped));
            std::memcpy(h, gm.shard(s).tensor_data(*t), nb);
            CK(cudaHostGetDevicePointer((void**) &d, h, 0));
        } else {
            CK(cudaMalloc(&d, nb));
            CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            bytes += nb;
        }
        m.embd = d;
    }
    std::fprintf(stderr, "strata-q36: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// One row of the n-gram table (n values) as f32: IQ4_NL, Q8_0, Q5_1, BF16 or F16 blocks.
void ple_dequant_row(int type, const uint8_t* src, int n, float* dst) {
    static const int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    auto half_at = [&](const uint8_t* q) { return f16_to_f32((uint16_t) (q[0] | (q[1] << 8))); };
    if (type == 20) {   // IQ4_NL: an f16 scale and 16 bytes of two nibbles, the low ones first
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t* q = src + (size_t) b * 18;
            const float d = half_at(q);
            for (int j = 0; j < 16; ++j) {
                dst[b * 32 + j] = d * (float) kIq4nl[q[2 + j] & 0xf];
                dst[b * 32 + j + 16] = d * (float) kIq4nl[q[2 + j] >> 4];
            }
        }
    } else if (type == 8) {
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t* q = src + (size_t) b * 34;
            const float d = half_at(q);
            for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else if (type == 7) {   // Q5_1: f16 scale and minimum, 32 high bits, 16 bytes of nibbles
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t* q = src + (size_t) b * 24;
            const float d = half_at(q), mn = half_at(q + 2);
            uint32_t qh;
            std::memcpy(&qh, q + 4, 4);
            for (int j = 0; j < 16; ++j) {
                const int lo = (q[8 + j] & 0xf) | (int) (((qh >> j) << 4) & 0x10);
                const int hi = (q[8 + j] >> 4) | (int) ((qh >> (j + 12)) & 0x10);
                dst[b * 32 + j] = (float) lo * d + mn;
                dst[b * 32 + j + 16] = (float) hi * d + mn;
            }
        }
    } else if (type == 30) {
        for (int i = 0; i < n; ++i) dst[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    } else {
        for (int i = 0; i < n; ++i) dst[i] = half_at(src + 2 * i);
    }
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    if (cudaMalloc(&p, n * 4) != cudaSuccess) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        std::fprintf(stderr, "strata-q36: a buffer of %.1f MiB does not fit: %.1f MiB of %.1f MiB free\n", (double) (n * 4) / (1 << 20),
                     (double) fr / (1 << 20), (double) tot / (1 << 20));
        std::exit(1);
    }
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
/// STRATA_Q36_KV_LAZY=1: a K / V buffer is a reserved address range whose pages get physical memory only as the context grows (CUDA virtual
/// memory), so the layout of the cache (a head's cells `ctx` apart) and every pointer stay as they are.
struct VmmBuf {
    CUdeviceptr base = 0;
    size_t reserved = 0, gran = 0;
    std::vector<CUmemGenericAllocationHandle> handles;
    std::vector<char> mapped;
    static CUmemAllocationProp prop() {
        CUmemAllocationProp p = {};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        int dev = 0;
        cudaGetDevice(&dev);
        p.location.id = dev;
        return p;
    }
    static size_t granule() {
        static const size_t g = [] {
            CUmemAllocationProp p = prop();
            size_t v = 0;
            if (cuMemGetAllocationGranularity(&v, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || v == 0) v = (size_t) 2 << 20;
            return v;
        }();
        return g;
    }
    bool reserve(size_t bytes) {
        gran = granule();
        reserved = (bytes + gran - 1) / gran * gran;
        if (cuMemAddressReserve(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) return false;
        handles.assign(reserved / gran, 0);
        mapped.assign(reserved / gran, 0);
        return true;
    }
    /// Maps the granules that cover bytes [lo, hi); false when the device has no memory left for one of them.
    bool map(size_t lo, size_t hi) {
        if (hi > reserved) hi = reserved;
        for (size_t gi = lo / gran; gi * gran < hi; ++gi) {
            if (mapped[gi]) continue;
            CUmemAllocationProp p = prop();
            CUmemGenericAllocationHandle h = 0;
            if (cuMemCreate(&h, gran, &p, 0) != CUDA_SUCCESS) return false;
            if (cuMemMap(base + gi * gran, gran, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); return false; }
            CUmemAccessDesc desc = {};
            desc.location = p.location;
            desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (cuMemSetAccess(base + gi * gran, gran, &desc, 1) != CUDA_SUCCESS) { cuMemUnmap(base + gi * gran, gran); cuMemRelease(h); return false; }
            handles[gi] = h;
            mapped[gi] = 1;
        }
        return true;
    }
    /// Gives the pages and the address range back.
    void release() {
        unmap_all();
        if (base != 0) cuMemAddressFree(base, reserved);
        base = 0;
    }
    /// Gives every mapped page back to the driver (the address range stays reserved).
    void unmap_all() {
        for (size_t gi = 0; gi < mapped.size(); ++gi) {
            if (!mapped[gi]) continue;
            cuMemUnmap(base + gi * gran, gran);
            cuMemRelease(handles[gi]);
            mapped[gi] = 0;
        }
    }
};

template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

// ------------------------------------------------------------------------------------------------ the expert reader
/// Reads the tensor ranges of the experts a prompt chunk streams through VRAM into pinned host buffers on its own thread,
/// a few groups ahead of the copies to the card.  The copy from the mapped file itself runs in the calling thread, is
/// staged through the driver's bounce buffer and takes every page fault inside the call: about a third of what the SSD
/// delivers.  Direct reads (O_DIRECT, large blocks) reach the SSD's speed, leave the page cache to the experts the
/// decode keeps hot, and the DMA from the pinned buffer overlaps the card's work.
class ExpertReader {
public:
    static constexpr int kSlots = 3;
    struct Unit {   // one group of experts: the gate, up and down ranges
        int path[3];
        uint64_t off[3];
        size_t bytes[3];
        const uint8_t* map[3];
    };
    ExpertReader(size_t part_cap, bool direct) : direct_(direct) {
        region_ = (part_cap + 8192 + 4095) / 4096 * 4096;
        for (Slot& sl : slots_) {
            CK(cudaHostAlloc((void**) &sl.raw, 3 * region_ + 4096, cudaHostAllocDefault));
            sl.buf = (uint8_t*) (((uintptr_t) sl.raw + 4095) & ~(uintptr_t) 4095);
        }
        thread_ = std::thread([this] { loop(); });
    }
    ~ExpertReader() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
        for (Slot& sl : slots_) cudaFreeHost(sl.raw);
        for (int fd : fds_) if (fd >= 0) ::close(fd);
    }
    /// The file `path` as an index of the units' `path` fields.
    int path_index(const std::string& path) {
        for (size_t i = 0; i < paths_.size(); ++i)
            if (paths_[i] == path) return (int) i;
        paths_.push_back(path);
        int fd = direct_ ? ::open(path.c_str(), O_RDONLY | O_DIRECT) : -1;
        if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
        fds_.push_back(fd);
        return (int) paths_.size() - 1;
    }
    /// Starts reading `units` in order.  The units must stay as they are until the last one is taken.
    void begin(const std::vector<Unit>* units) {
        std::vector<cudaEvent_t> pending;
        {
            std::lock_guard<std::mutex> lk(m_);
            for (Slot& sl : slots_) {
                if (sl.state == Slot::Consumed && sl.ev != nullptr) pending.push_back(sl.ev);
                sl.state = Slot::Free;
            }
        }
        // the copies out of the last chunk's units must be done before their slots are read into again (a read from the
        // page cache is fast enough to overwrite a buffer the card is still copying from)
        for (cudaEvent_t ev : pending) cudaEventSynchronize(ev);
        std::lock_guard<std::mutex> lk(m_);
        units_ = units;
        ++job_;
        cv_.notify_all();
    }
    /// Waits for unit i and gives the three ranges' data.
    void wait(int i, const uint8_t* out[3]) {
        Slot& sl = slots_[i % kSlots];
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return sl.state == Slot::Ready && sl.unit == i; });
        for (int r = 0; r < 3; ++r) out[r] = sl.data[r];
    }
    /// The copies out of unit i's slot are queued and `ev` follows them: the slot may be read into again once it is done.
    void consumed(int i, cudaEvent_t ev) {
        Slot& sl = slots_[i % kSlots];
        {
            std::lock_guard<std::mutex> lk(m_);
            sl.ev = ev;
            sl.state = Slot::Consumed;
        }
        cv_.notify_all();
    }

private:
    struct Slot {
        enum State { Free, Ready, Consumed };
        void* raw = nullptr;
        uint8_t* buf = nullptr;
        const uint8_t* data[3] = {};
        State state = Free;
        int unit = -1;
        cudaEvent_t ev = nullptr;
    };
    bool read_part(int fd, const Unit& u, int r, uint8_t* dst, const uint8_t*& data) {
        if (fd >= 0) {
            const uint64_t a0 = u.off[r] & ~4095ull, a1 = (u.off[r] + u.bytes[r] + 4095) & ~4095ull;
            uint64_t got = 0;
            while (got < a1 - a0) {
                const ssize_t k = ::pread(fd, dst + got, (size_t) (a1 - a0 - got), (off_t) (a0 + got));
                if (k <= 0) break;
                got += (uint64_t) k;
            }
            if (got >= u.off[r] - a0 + u.bytes[r]) {
                data = dst + (u.off[r] - a0);
                return true;
            }
        }
        std::memcpy(dst, u.map[r], u.bytes[r]);   // buffered mode, or the direct read did not give the range
        data = dst;
        return true;
    }
    void loop() {
        int done = 0;
        for (;;) {
            const std::vector<Unit>* units = nullptr;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || job_ != done; });
                if (stop_) return;
                units = units_;
                done = job_;
            }
            for (int u = 0; u < (int) units->size(); ++u) {
                Slot& sl = slots_[u % kSlots];
                cudaEvent_t ev = nullptr;
                {
                    std::unique_lock<std::mutex> lk(m_);
                    cv_.wait(lk, [&] { return stop_ || job_ != done || sl.state != Slot::Ready; });
                    if (stop_ || job_ != done) break;
                    if (sl.state == Slot::Consumed) ev = sl.ev;
                }
                if (ev != nullptr) cudaEventSynchronize(ev);   // the copies out of the slot's last unit are done
                const Unit& un = (*units)[(size_t) u];
                const uint8_t* data[3] = {};
                // the three ranges at once: one thread's copy from the page cache is slower than the card's link
                std::thread helpers[2];
                for (int r = 1; r < 3; ++r)
                    helpers[r - 1] = std::thread([&, r] { read_part(fds_[(size_t) un.path[r]], un, r, sl.buf + (size_t) r * region_, data[r]); });
                read_part(fds_[(size_t) un.path[0]], un, 0, sl.buf, data[0]);
                for (std::thread& h : helpers) h.join();
                {
                    std::lock_guard<std::mutex> lk(m_);
                    for (int r = 0; r < 3; ++r) sl.data[r] = data[r];
                    sl.unit = u;
                    sl.state = Slot::Ready;
                }
                cv_.notify_all();
            }
        }
    }
    bool direct_;
    size_t region_ = 0;
    Slot slots_[kSlots];
    std::vector<std::string> paths_;
    std::vector<int> fds_;
    const std::vector<Unit>* units_ = nullptr;
    int job_ = 0;
    bool stop_ = false;
    std::mutex m_;
    std::condition_variable cv_;
    std::thread thread_;
};

struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    // ---- qwen4exp (Model::q4): the residual is hc streams per token (xr), and the n-gram module has buffers of its own
    bool q4 = false;
    float *xr = nullptr, *hc_xn = nullptr, *hc_gate = nullptr, *hc_lo_raw = nullptr, *hc_lo = nullptr, *hc_inj = nullptr;
    float *ple_emb = nullptr, *ple_k = nullptr, *ple_q = nullptr, *ple_v = nullptr, *ple_g = nullptr, *ple_gated = nullptr,
          *ple_norm = nullptr, *ple_conv_out = nullptr, *ple_vrows = nullptr, *ple_tmp = nullptr, *ple_pin = nullptr;
    std::vector<__half*> ik, ipool;       // the current session's indexer caches (per layer)
    float *ix_k = nullptr, *ix_q = nullptr, *ix_q2 = nullptr, *ix_sc = nullptr;   // the indexer's scratch: keys, queries, scores
    int32_t* ix_sel = nullptr;            // [T][top] the blocks each row attends to
    /// Blocks each row attends to (the model's: indexer.top_k / block); STRATA_Q4_TOP=N is a debug override (N above the number of blocks: all)
    int ix_top() const {
        const char* v = std::getenv("STRATA_Q4_TOP");
        return v != nullptr ? std::max(1, std::atoi(v)) : (int) (m->g.idx_top_k / m->g.idx_block);
    }
    /// Past 2048 cells the model attends to a selection of blocks; up to there the dense attention gives the same result.
    bool ix_on() const { return m->q4 && ctx > 2048 && std::getenv("STRATA_Q4_DENSE_ATTN") == nullptr; }   // (the env var: dense attention at any length, to check the selection)
    float *xrm = nullptr, *mtp_seedq = nullptr;   // the MTP block's own residual [T][hc][N], and its seed rows [T][hc * N]
    /// Width of a seed row: the main model's hidden state (qwen35moe: the normed hidden, qwen4exp: the residual's streams).
    size_t sw() const { return (size_t) (m->q4 ? m->g.hc : 1) * (size_t) m->g.n_embd; }
    const float* hseed() const { return q4 ? xr : hmain; }
    float* ple_hist = nullptr;           // the current session's conv history [(kernel - 1) * dilation][hc * N]
    int32_t ple_prev[3] = {-1, -1, -1};  // the current session's tokens before the next one (oldest first), -1: none
    int ple_hist_rows() const { return (int) ((m->g.ple_conv_kernel - 1) * m->g.ple_ngram); }
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    float *fm = nullptr, *fl = nullptr;   // the prompt attention's running softmax max and sum per (token, head)
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S;           // per layer; the MTP block's K / V at index n_layers: the CURRENT session's (select)
    std::vector<uint8_t*> kc, vc;          // the K / V cache of the attention layers [kv head][ctx] rows (kv_row_bytes)
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    static constexpr int kPrefetchUnits = 6;   // streamed groups the kernel is asked to read ahead (experts mapped)
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur]; }
    strata::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores of one K / V head, kAttScoreFloats / n_head_kv floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][<= 257]
    __half* att_p16 = nullptr;         // the probabilities of one K / V head in FP16
    __half *kv16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands (kv16: the K, then the V, of one K / V head of a layer)
    size_t kAttScoreFloats = (size_t) 64 << 20;   // 256 MB (16 M floats when the experts' fit is close)
    // the prompt's MMQ experts
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only)
    // STRATA_Q36_MTP_ADAPT=1: a step that follows one whose first draft was rejected verifies one draft only (a failed chain costs a
    // verify row of 16 to 21 ms); the step after that goes back to mtp_d drafts. The verification is unchanged, so the text is too.
    bool mtp_adapt = false;
    int mtp_last_a = 1, mtp_last_d = 0;
    int mtp_depth() const { return (mtp_adapt && mtp_d > 1 && mtp_last_a == 0 && mtp_last_d == mtp_d) ? 1 : mtp_d; }
    void mtp_note(int accepted_drafts, int depth) { mtp_last_a = accepted_drafts; mtp_last_d = depth; }

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their rows share one decode window (forward_rows).  The
    // members conv / S / kc / vc / pos / hlast above are the CURRENT session's (select() swaps them).
    struct Sess {
        std::vector<float*> conv, S;
        std::vector<uint8_t*> kc, vc;
        float* hlast = nullptr;
        std::vector<__half*> ik, ipool;     // qwen4exp: per layer the raw indexer keys [ctx][128] and the pooled ones [ctx / 4][128]
        float* ple_hist = nullptr;          // qwen4exp: the n-gram module's conv history
        int32_t ple_prev[3] = {-1, -1, -1}; // qwen4exp: the tokens before the next one for the n-gram hash (oldest first), -1: none
        int64_t pos = 0;
        int32_t rdelta = 0;                 // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;          // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;           // the pictures among them
        bool active = false;                // a batch slot is decoding in it
        uint64_t used = 0;                  // when it was last used (the LRU pick)
    };
    std::vector<Sess> sess;
    // Checkpoints: the state after a prompt's first n tokens, kept in pinned host memory.  The recurrent layers cannot step
    // back, so a request that shares only a prefix with the held state (a new conversation with the same system prompt
    // and tools) restarts from the checkpoint instead of reading the prefix again.
    struct Ckpt {
        std::vector<int32_t> toks;
        uint8_t* blob = nullptr;
        size_t bytes = 0;
        int32_t rdelta = 0;
        uint64_t used = 0;
        std::string file;   // where it is kept between runs (empty: not at all)
    };
    std::vector<Ckpt> ckpts;
    std::string ckpt_dir;       // --ckpt-dir: the checkpoints survive a restart
    uint64_t ckpt_sig = 0;      // what a stored checkpoint must have been made with (model file, engine, cache format)
    int ckpt_max = 0;           // --ckpt N: how many are kept (0 = none)
    // --cpu-experts N: of a streamed prompt chunk's experts the last N (a multiple of --mmq-group) are computed by the CPU pool
    // while the card receives and multiplies the rest: the PCIe link caps the streaming, the CPU has the time
    int cpu_experts = 0;
    cudaEvent_t ev_cpu_h2d = nullptr;   // the CPU share's rows have reached the card (cpu_out may be written again)
    int cpu_expert_count() const {
        const int group = std::max(1, mmq_group), ne = (int) m->g.n_expert;
        return std::max(0, std::min(cpu_experts / group * group, ne - group));
    }
    int32_t ckpt_token = -1;    // --ckpt-token ID: the token that opens a turn of the chat template
    int n_sess = 1, cur = 0;
    uint64_t use_clock = 0;
    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr;
    uint8_t **d_kc_tab = nullptr, **d_vc_tab = nullptr;
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows' cell / session / rotary offset
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;                                                        // groups of the rows being run
    int32_t* hrow = nullptr;                                                // pinned staging for the rows
    bool rows_mode = false;                                                 // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;                                                      // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;                                                  // (eager) the highest cell of the rows
    // STRATA_Q36_INTERLEAVE=1: a batch window of two or more sessions runs as two windows that alternate layer by layer, so the GPU
    // computes one window's mixer, router and resident experts while the CPU pool computes the other window's experts (run_rows,
    // forward_pair). The second window's rows follow the first one's in every buffer, so the callers see one window.
    bool interleave = false;
    int win_row0 = 0;                // the first row of the window being run inside the combined window (0, or the first window's rows)
    bool win_no_prefetch = false;    // the second window makes no prefetch guess: the guess slots hold the first window's
    /// One of two interleaved windows: the buffers whose contents must survive while the other window uses the GPU or the host.
    struct WinView {
        float *x, *h, *eparts, *sy, *sgate, *logits_r, *ewts, *hmain, *logits, *cpu_out, *h_h;
        int32_t *ids, *pick, *tok, *d_rcell, *d_rslot, *d_rdelta, *d_gslot, *d_grow0, *d_gcnt, *h_ids, *h_miss;
        cudaEvent_t ev_route;
        int rows_G, row0;
        bool no_prefetch;
    };
    // the second window's row tables on the device, their pinned staging and its routing event (made at the first such window)
    int32_t *tok_w2 = nullptr, *d_rcell_w2 = nullptr, *d_rslot_w2 = nullptr, *d_rdelta_w2 = nullptr;
    int32_t *d_gslot_w2 = nullptr, *d_grow0_w2 = nullptr, *d_gcnt_w2 = nullptr, *hrow_w2 = nullptr;
    cudaEvent_t ev_route_w2 = nullptr;
    long long interleaved_windows = 0;
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;          // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;  // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;         // device scalar: the current session's rotary offset (decode graphs read it)
    float* d_img = nullptr;             // the request's picture rows [n][N]
    size_t img_cap = 0;                 // floats
    int32_t* d_map = nullptr;           // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;           // pinned
    bool map_on = false;                // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;       // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;       // the request's prompt length: cells below it use the table

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        int32_t* slot_of_d = nullptr;
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(STRATA_Q36_CPU_POOL)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
    std::vector<strata::kernels::cpu::NativeFmt> job_fmt;   // experts mapped: each job's own layout (reserved, never moved)
#endif
    // the iGPU's fixed share of the routed experts (STRATA_IGPU_EXPERTS): its entries are taken out of the pool's jobs and
    // land in cpu_out like the pool's rows
    std::unique_ptr<strata::kernels::igpu::ExpertShare> igpu;
    std::vector<strata::kernels::igpu::Entry> igpu_entries;
    bool igpu_stats = false;
    size_t igpu_cap = 0;   // most entries one layer sends to the iGPU; the pool takes the rest
    strata::kernels::igpu::Stats igpu_seen;
    double igpu_seen_pool_ms = 0;
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    // Expert prefetch (--expert-prefetch P): while layer li's experts run, the P experts that layer li+1's router is
    // guessed to pick (from li's residual stream) cross PCIe from the pinned arena into a ring slot, so that the GPU
    // computes them and the CPU pool has fewer left.  Layers of the same parity share one ring; a layer's device and
    // host slot tables hold the guesses only between the guess and the end of that layer.
    int pf_n = 0;                          // guessed experts per layer; 0 = off
    int vram_reserve_mib = 768;            // VRAM the hybrid placement leaves free (--vram-reserve)
    bool vram_reserve_set = false;         // given on the command line: the placement keeps it
    uint8_t* pf_ring[3] = {};              // device: pf_n blobs each (the layers' blobs point here)
    cudaStream_t pf_st = nullptr;
    cudaEvent_t pf_pred_ev = nullptr;      // the guess has reached pf_ids_h
    cudaEvent_t pf_rows_ev = nullptr;      // the layer's CPU rows have been uploaded and merged on `st`: the copies start after it
    cudaEvent_t pf_done[3] = {};           // the guessed experts of a layer of that ring index have reached the card
    // the number of guesses adapts to the copy speed: a layer whose guesses were still crossing PCIe when its CPU part
    // ended was late; many late layers lower the number used, a calm stretch raises it again (never above pf_n)
    int pf_use = 0, pf_seen = 0, pf_late = 0, pf_calm = 0;
    long long pf_late_total = 0, pf_observed = 0;
    float* pf_logits = nullptr;            // device [kGemmT][n_expert]
    int32_t* pf_ids_d[3] = {};             // device [pf_n]: the guess for a layer of that ring index
    std::vector<int> pf_issued[3];         // host: the same ids of the layer whose guess is in use, by ring index
    int32_t* pf_ids_h = nullptr;           // pinned [pf_n]
    int pf_target = -1;                    // the layer whose guess is on its way to the host
    // STRATA_Q36_PF_LEAD=2: the guess for layer li+2 is made after layer li's router (from the residual stream one layer earlier, so a little
    // less accurate) and its copies get a layer more time; three rings and three guess buffers then take turns instead of two
    int pf_lead = 1;
    int pf_rings() const { return pf_lead == 2 ? 3 : 2; }
    int pfi(size_t layer) const { return (int) (layer % (size_t) pf_rings()); }
    std::vector<char> pf_ready;            // by layer: its guessed experts are in the ring (or on their way)
    bool pf_is_ready(size_t li) const { return li < pf_ready.size() && pf_ready[li] != 0; }
    long long pf_hits = 0, pf_entries = 0; // entries computed from the ring / entries of the layers that had a guess
    struct StreamUnit { int li, e0, n; };   // a layer's experts [e0, e0 + n)
    std::vector<StreamUnit> stream_units;   // what a streamed forward copies, in order
    int mmq_group = 32;                     // experts per streamed group: the staging buffers hold this many
    std::unique_ptr<ExpertReader> reader;   // experts mapped: reads the streamed groups ahead (stream_io)
    std::vector<ExpertReader::Unit> reader_units;
    cudaEvent_t ev_h2d[ExpertReader::kSlots] = {};
    int32_t* h_rb = nullptr;                // pinned [n_expert + 1]: the sorted entries' expert bounds of this layer
    int32_t* rb_rel = nullptr;              // device [n_expert + 1]: one group's bounds relative to its first row
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_igpu = 0, hy_swaps = 0;   // entries computed on the CPU pool / GPU / iGPU, slot replacements
    long long hy_jobs = 0;   // expert weight sets the CPU pool read (one per distinct expert of a layer's batch)
    double hy_cpu_ms = 0, hy_wait_ms = 0, hy_prep_ms = 0;   // pool time; waiting for the router; job building before the pool
    // STRATA_Q36_OVERLAP: ways to overlap the GPU and CPU work of a hybrid step (all off unless asked for)
    q36::Overlap ov = q36::overlap_from_env();
    uint8_t* d_acts = nullptr;       // [rows][kNativeActBytes] the CPU path's activations quantized on the device (ov.quant)
    uint8_t* h_acts = nullptr;       // their pinned host copy
    std::vector<char> hy_dev_quant;  // per state index: that layer's activations come from d_acts
    std::vector<uint8_t> ov_ref_act; // verify: the host quantizer's row
    std::vector<int32_t> job_open;   // ov.glue: expert -> the index of its job with room, -1 for none
    std::vector<char> tok_quant;     // ov.glue: the row's activation is quantized on the host already
    double ov_enq_ms = 0;            // host time spent enqueuing the CPU rows' upload and merge
    long long ov_layers = 0, ov_route_ready = 0;   // hybrid layers run / those whose router result had already arrived
    long long ov_v_calls = 0, ov_v_bad = 0;
    cudaStream_t sc = nullptr;                          // ov.commit: the GDN state commit runs here
    cudaEvent_t ev_commit_in = nullptr, ev_commit_out = nullptr;
    float* sc_hc = nullptr;                             // the side-stream commit's own conv output (never read back)
    bool commit_pending = false;                        // the commit on `sc` has not been joined by `st` yet
    float *vc_S = nullptr, *vc_conv = nullptr, *vc_hc = nullptr;   // verify: one layer's state commit run the old way
    int vc_layer = -1;
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    static constexpr int kPeriodicSwaps = 8;
    static constexpr int kQ4RebalanceSwaps = 512;   // measured: coverage of the card slots 11.7% at 8 swaps per period, 26% at 512 and above
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
            if (!row_ids[li].empty())
                for (int e = 0; e < n * Kp; ++e) hy[li].score[(size_t) row_ids[li][(size_t) e]] += 1.0;
    }
    void igpu_report() {
        const strata::kernels::igpu::Stats now = igpu->stats();
        std::fprintf(stderr, "strata-q36 iGPU step: %lld entries in %lld calls, iGPU %.2f ms (graph %.2f, io %.2f, run %.2f), "
                     "CPU pool %.2f ms, join wait %.2f ms\n", now.entries - igpu_seen.entries, now.calls - igpu_seen.calls,
                     now.compute_ms - igpu_seen.compute_ms, now.graph_ms - igpu_seen.graph_ms, now.io_ms - igpu_seen.io_ms,
                     now.run_ms - igpu_seen.run_ms, hy_cpu_ms - igpu_seen_pool_ms, now.wait_ms - igpu_seen.wait_ms);
        igpu_seen = now;
        igpu_seen_pool_ms = hy_cpu_ms;
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        if (igpu && igpu_stats) igpu_report();
        count_rows(n);
        if (pos % kRebalanceEvery == 0) {
            CK(cudaStreamSynchronize(st));
            rebalance(kPeriodicSwaps);
        }
    }

    size_t kv_bytes() const { return (size_t) m->g.n_head_kv * ctx * kv_row_bytes(m->g.head_dim, kv_q8); }

    // ---- lazy K / V (STRATA_Q36_KV_LAZY=1, one session): physical pages follow the position; when the card is full, whole layers' resident
    // expert slots are given up (evict_one_layer_of_slots) to make room.  STRATA_Q36_KV_TIER=<cells> (default 8192) is the context the
    // expert placement leaves room for.
    // STRATA_Q36_LEND=1: the expert staging pair (about 70 MiB, read only while a prompt chunk streams its experts) has physical memory only while
    // a prompt is read; the rest of the time its pages belong to the K / V cache and the slots
    bool lend = false;
    struct Lent { size_t bytes; VmmBuf buf; };
    std::vector<std::unique_ptr<Lent>> lent;
    template <class T> void lent_alloc(T*& field, size_t bytes) {
        auto l = std::make_unique<Lent>();
        l->bytes = bytes;
        if (!l->buf.reserve(bytes)) {
            std::fprintf(stderr, "strata-q36: STRATA_Q36_LEND: the address range could not be reserved\n");
            std::exit(1);
        }
        field = reinterpret_cast<T*>(l->buf.base);
        lent.push_back(std::move(l));
    }
    /// A lent buffer of another size in place of `field` (the prompt attention's score buffers change size with --att-scores).
    template <class T> void lent_replace(T*& field, size_t bytes) {
        for (auto it = lent.begin(); it != lent.end(); ++it)
            if (reinterpret_cast<T*>((*it)->buf.base) == field) {
                CK(cudaDeviceSynchronize());
                (*it)->buf.release();
                lent.erase(it);
                break;
            }
        lent_alloc(field, bytes);
    }
    void lend_map(bool on) {
        arena_map(on);
        for (auto& l : lent) {
            if (!on) {
                CK(cudaDeviceSynchronize());
                l->buf.unmap_all();
                continue;
            }
            while (!l->buf.map(0, l->bytes)) {
                if (!evict_one_layer_of_slots()) {
                    std::fprintf(stderr, "strata-q36: STRATA_Q36_LEND: no video memory for the prompt buffers and no expert slots left to give up\n");
                    std::exit(1);
                }
            }
        }
    }
    std::unique_ptr<VmmBuf> arena_vmm;                // the shared scratch region on virtual memory (STRATA_Q36_LEND)
    size_t arena_bytes_total = 0;
    std::vector<std::pair<size_t, size_t>> arena_decode;   // the byte ranges a decode window of kGemmT rows touches
    /// full: every page (a prompt chunk); else only the pages the decode ranges cover, the others go back to the driver.
    void arena_map(bool full) {
        if (!arena_vmm) return;
        VmmBuf& b = *arena_vmm;
        std::vector<char> keep(b.reserved / b.gran, 0);
        for (const auto& r : arena_decode)
            for (size_t gi = r.first / b.gran; gi * b.gran < r.second && gi < keep.size(); ++gi) keep[gi] = 1;
        if (!full) {
            CK(cudaDeviceSynchronize());
            for (size_t gi = 0; gi < keep.size(); ++gi) {
                if (keep[gi] || !b.mapped[gi]) continue;
                cuMemUnmap(b.base + gi * b.gran, b.gran);
                cuMemRelease(b.handles[gi]);
                b.mapped[gi] = 0;
            }
        }
        for (size_t gi = 0; gi < keep.size(); ++gi) {
            if ((!full && !keep[gi]) || b.mapped[gi]) continue;
            while (!b.map(gi * b.gran, (gi + 1) * b.gran)) {
                if (!evict_one_layer_of_slots()) {
                    std::fprintf(stderr, "strata-q36: STRATA_Q36_LEND: no video memory for the scratch region and no expert slots left to give up\n");
                    std::exit(1);
                }
            }
            CK(cudaMemset(reinterpret_cast<void*>(b.base + gi * b.gran), 0, b.gran));
        }
    }
    bool kv_lazy = false;
    int64_t kv_tier = 8192;
    mutable std::map<const uint8_t*, std::unique_ptr<VmmBuf>> vmm;
    uint8_t* kv_alloc() const {
        if (!kv_lazy) return dalloc_t<uint8_t>(kv_bytes());
        auto buf = std::make_unique<VmmBuf>();
        if (!buf->reserve(kv_bytes())) {
            std::fprintf(stderr, "strata-q36: STRATA_Q36_KV_LAZY: the address range for a K/V buffer could not be reserved\n");
            std::exit(1);
        }
        uint8_t* ptr = reinterpret_cast<uint8_t*>(buf->base);
        vmm[ptr] = std::move(buf);
        return ptr;
    }
    /// The bytes of K / V the placement of the experts must leave free at the tier: every attention layer's K and V, tier cells each.
    size_t kv_tier_bytes() const {
        size_t layers = m->has_mtp ? 1 : 0;
        for (const Layer& L : m->layers) layers += L.attn ? 1 : 0;
        return layers * 2 * (size_t) m->g.n_head_kv * (size_t) std::min<int64_t>(kv_tier, ctx) * kv_row_bytes(m->g.head_dim, kv_q8);
    }
    bool evict_one_layer_of_slots() {
        for (size_t li = hy.size(); li-- > 0;) {
            Layer& L = const_cast<Layer&>(layer_at((int) li));
            if (L.n_slots <= 0 || L.blobs == nullptr) continue;
            CK(cudaDeviceSynchronize());
            Hy& H = hy[li];
            std::fill(H.slot_of.begin(), H.slot_of.end(), -1);
            CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), H.slot_of.size() * 4, cudaMemcpyHostToDevice));
            H.exp_in_slot.clear();
            CK(cudaFree(L.blobs));   // the guess slots sit after the resident ones in the same blobs: the layer gives up its prefetch too
            L.blobs = nullptr;
            L.n_slots = 0;
            L.pf_base = -1;
            if (li < pf_ready.size()) pf_ready[li] = 0;
            return true;
        }
        return false;
    }
    /// Gives the K / V buffers physical memory for `cells` cells of every head (of the selected session).
    void kv_ensure(int64_t cells) {
        if (!kv_lazy) return;
        const size_t rowb = kv_row_bytes(m->g.head_dim, kv_q8);
        const size_t used = (size_t) std::min<int64_t>(cells, ctx) * rowb;
        for (int pass = 0; pass < 2; ++pass)
            for (uint8_t* buf : (pass == 0 ? kc : vc)) {
                if (buf == nullptr) continue;
                auto it = vmm.find(buf);
                if (it == vmm.end()) continue;
                for (int h = 0; h < (int) m->g.n_head_kv; ++h) {
                    const size_t lo = (size_t) h * (size_t) ctx * rowb;
                    while (!it->second->map(lo, lo + used)) {
                        if (!evict_one_layer_of_slots()) {
                            std::fprintf(stderr, "strata-q36: STRATA_Q36_KV_LAZY: out of video memory at %lld cells and no expert slots left to give up\n", (long long) cells);
                            std::exit(1);
                        }
                    }
                }
            }
    }

    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        for (const Layer& L : m->layers) {
            if (L.attn) {
                ss.conv.push_back(nullptr);
                ss.S.push_back(nullptr);
                ss.kc.push_back(kv_alloc());
                ss.vc.push_back(kv_alloc());
            } else {
                ss.conv.push_back(dalloc(C * (g.ssm_d_conv - 1)));
                ss.S.push_back(dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size));
                ss.kc.push_back(nullptr);
                ss.vc.push_back(nullptr);
            }
        }
        if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers)
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
            ss.kc.push_back(kv_alloc());
            ss.vc.push_back(kv_alloc());
        }
        if (ix_on()) {   // the indexer's caches go with the K / V ones
            const size_t id = (size_t) g.idx_key_dim, kp = (size_t) g.idx_block;
            for (size_t l = 0; l < ss.kc.size(); ++l) {
                ss.ik.push_back(ss.kc[l] ? dalloc_t<__half>((size_t) ctx * id) : nullptr);
                ss.ipool.push_back(ss.kc[l] ? dalloc_t<__half>((size_t) ((ctx + kp - 1) / kp) * id) : nullptr);
            }
        }
        ss.hlast = dalloc(sw());
        if (m->q4 && g.has_ple()) ss.ple_hist = dalloc((size_t) ple_hist_rows() * (size_t) (g.hc * g.n_embd));
    }

    /// The current session: `i`'s state, cache and position become the engine's (conv / S / kc / vc / pos / hlast).
    void select(int i) {
        if (i == cur) return;
        join_commit();
        sess[(size_t) cur].pos = pos;
        std::memcpy(sess[(size_t) cur].ple_prev, ple_prev, sizeof ple_prev);
        cur = i;
        load_cur();
    }
    void load_cur() {
        Sess& ss = sess[(size_t) cur];
        conv = ss.conv; S = ss.S; kc = ss.kc; vc = ss.vc;
        hlast = ss.hlast;
        ple_hist = ss.ple_hist;
        ik = ss.ik;
        ipool = ss.ipool;
        std::memcpy(ple_prev, ss.ple_prev, sizeof ple_prev);
        pos = ss.pos;
        ss.used = ++use_clock;
        set_delta(ss.rdelta);
    }
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta(int32_t d) {
        sess[(size_t) cur].rdelta = d;
        if (!d_delta) return;
        hpin[60] = d;
        CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
    }

    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false) {
        m = &model;
        ctx = ctx_;
        n_sess = std::max(1, std::min(n_sessions, kVerify));
        vision = vision_;
        tmax = std::max(tmax_, kVerify);
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        q4 = m->q4;
        x = dalloc(T * N); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N);
        if (q4) q4_init(T);
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads);
        logits_r = dalloc(T * (g.n_expert + 1));
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp, g.hc_dim()});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cuBLAS handle failed\n");
            std::exit(1);
        }
        if (lend) lent_alloc(att_s, kAttScoreFloats / g.n_head_kv * sizeof(float));
        else att_s = dalloc(kAttScoreFloats / g.n_head_kv);
        sk_part = dalloc(T * std::max<size_t>((size_t) kSplitK * (g.n_expert + 1), (size_t) g.hc_dim()));
        if (lend) lent_alloc(att_p16, kAttScoreFloats / g.n_head_kv * sizeof(__half));
        else att_p16 = dalloc_t<__half>(kAttScoreFloats / g.n_head_kv);
        use_mmq = MMQ::built() && std::getenv("STRATA_Q36_NO_MMQ") == nullptr;
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L);
        if (m->has_mtp) use_mmq = use_mmq && mmq_ok(m->mtp);
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx = std::make_unique<MMQ::Context>();
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rb_rel = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            CK(cudaHostAlloc((void**) &h_rb, ((size_t) g.n_expert + 1) * 4, cudaHostAllocDefault));
            rmax = dalloc_t<int32_t>(1);
            ident = dalloc_t<int32_t>((size_t) ne);
            rinv = dalloc_t<int32_t>((size_t) ne);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ne, st);
        }
        std::fprintf(stderr, "strata-q36: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down, &L.hc_a_di,
                                     &L.hc_a_up, &L.hc_f_di, &L.hc_f_up, &m->hc_out_down, &m->hc_out_up, &m->mtp_hc_down, &m->mtp_hc_up})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            if (!gemm.init(st, big, gerr)) {
                std::fprintf(stderr, "strata-q36: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        CK(cudaMalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, kGemmT));   // a bigger batch (a prompt chunk) runs its attention as GEMMs
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        fm = dalloc(T * g.n_head);
        fl = dalloc(T * g.n_head);
        {
            // A GDN layer's mixer, an attention layer's mixer and the MoE block run one after another on the stream, so
            // their scratch buffers share one region, as large as the largest of the three.
            enum { kGdn, kAttn, kMoe, kFamilies };
            struct Carve { void* dst; size_t at; size_t bytes; bool per_row; };
            std::vector<Carve> carves;
            size_t used[kFamilies] = {0, 0, 0};
            // per_row: the buffer's size grows with the number of rows T (a decode window of kGemmT rows needs the first kGemmT / T of it)
            auto carve = [&](int family, void* dst, size_t bytes, bool per_row = true) {
                carves.push_back({dst, used[family], bytes, per_row});
                used[family] += (bytes + 255) / 256 * 256;
            };
            const size_t kF = sizeof(float), kH = sizeof(__half), HDm = (size_t) g.head_dim;
            carve(kGdn, &qkv, T * C * kF);
            carve(kGdn, &hc, T * C * kF);
            carve(kGdn, &z, T * g.ssm_value_dim * kF);
            carve(kGdn, &gdn_y, T * g.ssm_value_dim * kF);
            carve(kAttn, &qg, T * 2 * g.n_head * HDm * kF);
            carve(kAttn, &kx, T * g.n_head_kv * HDm * kF);
            carve(kAttn, &vx, T * g.n_head_kv * HDm * kF);
            carve(kAttn, &q, T * g.n_head * HDm * kF);
            carve(kAttn, &gate, T * g.n_head * HDm * kF);
            carve(kAttn, &att, T * g.n_head * HDm * kF);
            carve(kAttn, &q16, T * g.n_head * HDm * kH);
            carve(kAttn, &kv16, std::max<size_t>(4096, std::min<size_t>((size_t) ctx, (size_t) flash_min)) * HDm * kH, false);
            carve(kAttn, &pacc, (size_t) att_rows * n_chunk * HDm * kF, false);
            carve(kMoe, &eparts, T * Kp * N * kF);
            carve(kMoe, &moe_out, T * N * kF);
            for (float** p : {&sg, &su, &shh}) carve(kMoe, p, T * g.n_ff_shexp * kF);
            carve(kMoe, &sy, T * N * kF);
            if (use_mmq) {
                const int64_t ne = (int64_t) T * Kp;
                carve(kMoe, &mq_x, MMQ::q8_bytes(ne, g.n_embd));
                carve(kMoe, &mq_hq, MMQ::q8_bytes(ne, g.n_ff));
                carve(kMoe, &mq_gu, (size_t) ne * 2 * FF * kF);
                carve(kMoe, &mq_h, (size_t) ne * FF * kF);
            }
            const size_t arena_bytes = std::max({used[kGdn], used[kAttn], used[kMoe]});
            char* arena = nullptr;
            if (lend) {   // STRATA_Q36_LEND: the tails of the row-proportional buffers get pages only while a prompt is read
                auto buf = std::make_unique<VmmBuf>();
                if (!buf->reserve(arena_bytes)) {
                    std::fprintf(stderr, "strata-q36: STRATA_Q36_LEND: the address range of the scratch region could not be reserved\n");
                    std::exit(1);
                }
                arena = reinterpret_cast<char*>(buf->base);
                arena_vmm = std::move(buf);
                arena_bytes_total = arena_bytes;
                for (const Carve& c : carves) {
                    const size_t need = c.per_row ? std::min(c.bytes, (c.bytes * (size_t) kGemmT + (size_t) T - 1) / (size_t) T + 4096) : c.bytes;
                    arena_decode.push_back({c.at, c.at + need});
                }
                arena_map(false);
            } else {
                CK(cudaMalloc(&arena, arena_bytes));
                CK(cudaMemset(arena, 0, arena_bytes));
            }
            for (const Carve& c : carves) *(char**) c.dst = arena + c.at;
            if (q4) q4_ple_alias(T);
            std::fprintf(stderr, "strata-q36: scratch buffers %.0f MiB, shared by the GDN mixer, the attention mixer and the MoE block (%.0f MiB apart)\n",
                         (double) arena_bytes / (1 << 20), (double) (used[kGdn] + used[kAttn] + used[kMoe]) / (1 << 20));
        }
        for (const Layer& L : m->layers) {   // the verify windows' GDN inputs (one set, whichever session runs)
            if (L.attn) {
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                v_qkv.push_back(dalloc((size_t) kVerify * C));
                v_hc.push_back(dalloc((size_t) kVerify * C));
                v_alpha.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
            }
        }
        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            if (q4) {
                xrm = dalloc(T * sw());
                mtp_seedq = dalloc(T * sw());
            }
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        sess.resize((size_t) n_sess);
        gsets.resize((size_t) n_sess);
        {   // the sessions' caches: said before they fail (a slot's K / V at the context for the attention layers and the
            // MTP block, and its recurrent state)
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
            for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
            const size_t per = 2 * kv_bytes() * n_attn +
                               (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            if (n_sess > 1)
                std::fprintf(stderr, "strata-q36: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                             "all), %.2f GiB free before them\n", n_sess, (double) per / (1 << 30), ctx,
                             (double) per * n_sess / (1 << 30), (double) fr0 / (1 << 30));
            if (n_sess > 1 && per * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
                std::fprintf(stderr, "strata-q36: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                             "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n", n_sess, ctx,
                             (double) per / (1 << 30), (double) fr0 / (1 << 30));
                std::exit(1);
            }
        }
        for (Sess& ss : sess) alloc_session(ss);
        if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on the device
            const size_t ns = sess[0].conv.size();
            std::vector<float*> hc(ns * (size_t) n_sess), hs(hc);
            std::vector<uint8_t*> hk(ns * (size_t) n_sess), hv(hk);
            for (size_t li = 0; li < ns; ++li)
                for (int s_ = 0; s_ < n_sess; ++s_) {
                    hc[li * n_sess + s_] = sess[(size_t) s_].conv[li];
                    hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
                    hk[li * n_sess + s_] = sess[(size_t) s_].kc[li];
                    hv[li * n_sess + s_] = sess[(size_t) s_].vc[li];
                }
            auto upload_tab = [&](auto& dev, const auto& host) {
                using Ptr = typename std::remove_reference_t<decltype(host)>::value_type;
                CK(cudaMalloc((void**) &dev, host.size() * sizeof(Ptr)));
                CK(cudaMemcpy((void*) dev, host.data(), host.size() * sizeof(Ptr), cudaMemcpyHostToDevice));
            };
            upload_tab(d_conv_tab, hc);
            upload_tab(d_S_tab, hs);
            upload_tab(d_kc_tab, hk);
            upload_tab(d_vc_tab, hv);
            d_rcell = dalloc_t<int32_t>(kVerify);
            d_rslot = dalloc_t<int32_t>(kVerify);
            d_rdelta = dalloc_t<int32_t>(kVerify);
            d_gslot = dalloc_t<int32_t>(kVerify);
            d_grow0 = dalloc_t<int32_t>(kVerify);
            d_gcnt = dalloc_t<int32_t>(kVerify);
            CK(cudaHostAlloc((void**) &hrow, 128 * sizeof(int32_t), cudaHostAllocDefault));
        }
        if (vision) {
            d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
            d_map = dalloc_t<int32_t>(T);
            CK(cudaHostAlloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
        }
        d_delta = dalloc_t<int32_t>(1);
        cur = 0;
        load_cur();
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                     m->has_mtp ? ", MTP block loaded" : "", (double) fr / (1 << 30));
        {   // where the rest of the card went: what the routed experts' VRAM slots could use is what stays free
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
            for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
            const double kv = 2.0 * (double) kv_bytes() * (double) n_attn * (double) n_sess;
            const double rec = (double) m->g.ssm_v_heads * (double) m->g.ssm_state_size * (double) m->g.ssm_state_size * 4.0 *
                               (double) n_gdn * (double) n_sess;
            const double gib = (double) (1 << 30);
            std::fprintf(stderr, "strata-q36: VRAM %.2f GiB in use of %.2f: the K/V caches take %.2f GiB at a context of %d "
                         "(every %d cells %.3f GiB), the recurrent states %.2f GiB; weights, buffers and the driver the rest\n",
                         (double) (tot - fr) / gib, (double) tot / gib, kv / gib, ctx, 1024,
                         kv / gib / (double) ctx * 1024.0, rec / gib);
        }
    }

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        const auto& g = m->g;
        join_commit();
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, sw() * 4, st));
        if (ple_hist) CK(cudaMemsetAsync(ple_hist, 0, (size_t) ple_hist_rows() * (size_t) (g.hc * g.n_embd) * 4, st));
        for (int32_t& v : ple_prev) v = -1;
        CK(cudaStreamSynchronize(st));
        pos = 0;
        sess[(size_t) cur].pos = 0;
        set_delta(0);
    }

    size_t ckpt_bytes(int64_t n) const {
        const auto& g = m->g;
        size_t total = (size_t) g.n_embd * 4;
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) total += (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4 + (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
            if (kc[l]) total += 2 * (size_t) g.n_head_kv * (size_t) n * kv_row_bytes(g.head_dim, kv_q8);
        }
        return total;
    }
    /// Every copy of a checkpoint, state to the host (save) or back (restore), in one fixed order: per state index the
    /// recurrent state, or K then V as [kv head][n cells] rows, then the last hidden vector.
    void ckpt_copy(uint8_t* blob, int64_t n, bool save) {
        const auto& g = m->g;
        join_commit();
        if (!save) kv_ensure(n);
        const size_t row = kv_row_bytes(g.head_dim, kv_q8);
        const cudaMemcpyKind kind = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        auto flat = [&](void* dev, size_t bytes) {
            CK(cudaMemcpyAsync(save ? (void*) blob : dev, save ? dev : (const void*) blob, bytes, kind, st));
            blob += bytes;
        };
        auto rows = [&](uint8_t* dev) {
            const size_t width = (size_t) n * row;
            if (kv_lazy) {   // only the first n cells of each head have pages: a 2D copy would span the unmapped rest of the range
                for (int h = 0; h < (int) g.n_head_kv; ++h) {
                    uint8_t* head_dev = dev + (size_t) h * (size_t) ctx * row;
                    CK(cudaMemcpyAsync(save ? (void*) (blob + (size_t) h * width) : (void*) head_dev,
                                       save ? (const void*) head_dev : (const void*) (blob + (size_t) h * width), width, kind, st));
                }
            } else if (save) CK(cudaMemcpy2DAsync(blob, width, dev, (size_t) ctx * row, width, (size_t) g.n_head_kv, kind, st));
            else CK(cudaMemcpy2DAsync(dev, (size_t) ctx * row, blob, width, width, (size_t) g.n_head_kv, kind, st));
            blob += width * (size_t) g.n_head_kv;
        };
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) {
                flat(conv[l], (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4);
                flat(S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4);
            }
            if (kc[l]) {
                rows(kc[l]);
                rows(vc[l]);
            }
        }
        flat(hlast, (size_t) g.n_embd * 4);
        CK(cudaStreamSynchronize(st));
    }
    /// The selected session's state, after exactly toks.size() tokens, as a checkpoint (the least recently used goes first).
    void ckpt_save(const std::vector<int32_t>& toks) {
        if (ckpt_max <= 0 || toks.empty()) return;
        Ckpt* slot = nullptr;
        if ((int) ckpts.size() < ckpt_max) {
            ckpts.emplace_back();
            slot = &ckpts.back();
        } else {
            slot = &*std::min_element(ckpts.begin(), ckpts.end(), [](const Ckpt& a, const Ckpt& b) { return a.used < b.used; });
            CK(cudaFreeHost(slot->blob));
            slot->blob = nullptr;
            if (!slot->file.empty()) std::filesystem::remove(slot->file);
            slot->file.clear();
        }
        slot->bytes = ckpt_bytes((int64_t) toks.size());
        CK(cudaHostAlloc((void**) &slot->blob, slot->bytes, cudaHostAllocDefault));
        slot->toks = toks;
        slot->rdelta = sess[(size_t) cur].rdelta;
        slot->used = ++use_clock;
        ckpt_copy(slot->blob, (int64_t) toks.size(), true);
        if (!ckpt_dir.empty()) ckpt_write(*slot);
    }
    static uint64_t fnv(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
        for (size_t i = 0; i < bytes; ++i) h = (h ^ ((const uint8_t*) data)[i]) * 1099511628211ull;
        return h;
    }
    struct CkptHeader {
        uint64_t magic, sig, bytes;
        uint32_t n_toks;
        int32_t rdelta;
    };
    static constexpr uint64_t kCkptMagic = 0x315f4b43525453ull;   // "STRCK_1"
    void ckpt_write(Ckpt& c) {
        std::error_code ec;
        std::filesystem::create_directories(ckpt_dir, ec);
        char name[64];
        std::snprintf(name, sizeof name, "%016llx.ckpt", (unsigned long long) fnv(c.toks.data(), c.toks.size() * 4));
        c.file = (std::filesystem::path(ckpt_dir) / name).string();
        const std::string tmp = c.file + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            const CkptHeader h{kCkptMagic, ckpt_sig, (uint64_t) c.bytes, (uint32_t) c.toks.size(), c.rdelta};
            f.write((const char*) &h, sizeof h);
            f.write((const char*) c.toks.data(), (std::streamsize) (c.toks.size() * 4));
            f.write((const char*) c.blob, (std::streamsize) c.bytes);
            if (!f) { f.close(); std::filesystem::remove(tmp, ec); c.file.clear(); return; }
        }
        std::filesystem::rename(tmp, c.file, ec);
        if (ec) c.file.clear();
    }
    /// The checkpoints a former run left (the newest ones that fit), when they were made with this model and engine.
    void ckpt_load_all() {
        if (ckpt_dir.empty() || ckpt_max <= 0) return;
        std::error_code ec;
        std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> files;
        for (const auto& e : std::filesystem::directory_iterator(ckpt_dir, ec))
            if (e.path().extension() == ".ckpt") files.emplace_back(e.last_write_time(), e.path());
        std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int loaded = 0;
        for (const auto& [when, path] : files) {
            if (loaded >= ckpt_max) {
                std::filesystem::remove(path, ec);
                continue;
            }
            std::ifstream f(path, std::ios::binary);
            CkptHeader h{};
            f.read((char*) &h, sizeof h);
            if (!f || h.magic != kCkptMagic || h.sig != ckpt_sig || h.n_toks == 0 || h.n_toks >= (uint32_t) ctx ||
                h.bytes != ckpt_bytes((int64_t) h.n_toks)) {
                std::filesystem::remove(path, ec);
                continue;
            }
            Ckpt c;
            c.toks.resize(h.n_toks);
            f.read((char*) c.toks.data(), (std::streamsize) (h.n_toks * 4));
            c.bytes = (size_t) h.bytes;
            CK(cudaHostAlloc((void**) &c.blob, c.bytes, cudaHostAllocDefault));
            f.read((char*) c.blob, (std::streamsize) c.bytes);
            if (!f) {
                CK(cudaFreeHost(c.blob));
                std::filesystem::remove(path, ec);
                continue;
            }
            c.rdelta = h.rdelta;
            c.used = (uint64_t) (files.size() - (size_t) loaded);   // the newest file counts as the most recently used
            c.file = path.string();
            ckpts.push_back(std::move(c));
            ++loaded;
        }
        use_clock = std::max<uint64_t>(use_clock, files.size() + 1);
        if (loaded > 0) std::fprintf(stderr, "strata-q36: %d prompt checkpoint(s) loaded from %s\n", loaded, ckpt_dir.c_str());
    }
    /// A checkpoint into the selected session: its recurrent state, cells and last hidden vector, positioned after its tokens.
    void ckpt_restore(Ckpt& c) {
        ckpt_copy(c.blob, (int64_t) c.toks.size(), false);
        pos = (int64_t) c.toks.size();
        sess[(size_t) cur].pos = pos;
        set_delta(c.rdelta);
        c.used = ++use_clock;
    }

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("STRATA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* q) {
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) n * T), kThreads, 0, st>>>(xin, x16, (int64_t) n * T);
        else quant(xin, n, T, q);
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (T > kGemmT) gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        else mmq(w, q, out, T);
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) { K::native_quantize_q8_1(xin, q, n * T, 1, st); }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (STRATA_Q36_VERIFY=1 compares)
    bool fast_k = std::getenv("STRATA_Q36_OLD_KERNELS") == nullptr;
    bool verify_k = std::getenv("STRATA_Q36_VERIFY") != nullptr;
    float* vbuf = nullptr;                       // verify scratch
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_by;   // mismatches per check
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3)
                std::fprintf(stderr, "strata-q36 VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], *(unsigned*) &ha[i], *(unsigned*) &hb[i]);
        }
    }
    /// A Q8_0 matrix that is not on the packed decode kernel (the shared expert, attention k / v: fewer than 2048
    /// rows) for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the 4-warp block of
    /// native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* q, float* out, int T) {
        if (!fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in % 32 != 0) return false;
        if (K::native_q8_0_packed_eligible(w.n_in, w.n_out) && K::native_q8_0_packed_enabled()) return false;
        const int nb = w.n_in / 32;
        if (nb > 64) return false;
        const void* wp = w.d;
        const half* dpl = nullptr;
        const int NJ = nb <= 32 ? 1 : 2;
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (NJ == 1) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, q, out, nb, w.n_out, st);                  \
        else q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, q, out, nb, w.n_out, st);                          \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, vbuf + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vbuf, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void* vq = nullptr;
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        if (!vq) CK(cudaMalloc(&vq, qb * 8));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        if (v_bad != before && std::getenv("STRATA_Q36_VDEBUG") && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float v[32], t[32];
                    for (int l = 0; l < 32; ++l) v[l] = t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    const __half t0h = __float2half(t[0]);   // host side: __half_as_ushort is __device__ only
                    unsigned short t0bits;
                    std::memcpy(&t0bits, &t0h, sizeof(t0bits));
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) t0bits);
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && T <= kGemmT) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T <= kGemmT) {
            if (verify_k) {
                if (!vx_) {
                    CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                    CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
                }
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            xq_post = true;
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (!fast_k || T < 1 || T > 4 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0 ||
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) && K::native_q8_0_packed_enabled()))
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const bool pkd = false;
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
        const half* da = nullptr;
        const half* db = nullptr;
#define Q36_SH(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (pkd)                                                                                             \
            q36k::k_sh_gu<NCV, 2, true><<<grid, 1024, 0, st>>>(wa, da, wb, db, (const q36k::QB*) xq,        \
                                                               (q36k::QB*) q8, nb, FS);                      \
        else                                                                                                 \
            q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq, \
                                                                (q36k::QB*) q8, nb, FS);                     \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
#undef Q36_SH
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            if (!vq) CK(cudaMalloc(&vq, K::native_q8_1_bytes(m->g.n_embd, 1) * 8));
            float* vg = vbuf;
            float* vu = vbuf + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, L.blobs, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, L.blobs, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(cudaMalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no;
        if (!bad) {
            std::vector<unsigned long long> a((size_t) nn + 1), b((size_t) nn + 1);
            std::vector<int32_t> sa((size_t) nn + 1), sb((size_t) nn + 1), da(64), db(64), ta(64), tb(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                  std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                  std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                  std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "strata-q36 VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T > 8 || m->g.n_expert != 256 || !q36k::route_group_supports(Kp)) return false;
        if (slot_of)
            q36k::route_group_launch<true>(Kp, logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr, grp_start, n_groups,
                                           ent_dst, ent_tok, st);
        else
            q36k::route_group_launch<false>(Kp, logits_r, ids, ewts, T, ld, nullptr, L.blobs, L.stride, grp_ptr, grp_start,
                                            n_groups, ent_dst, ent_tok, st);
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * 16384 * 4));
            int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
            float* vw = vbuf + 8 * 8192 + 64;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, const float* wn, float* hout, int sgs = 1) {
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const bool small = fast_k && T <= 8 && N <= 2048 && N % 256 == 0 && Kp <= 15;
        if (small && verify_k) {
            if (!vx_) {
                CK(cudaMalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                CK(cudaMalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
            }
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            xq_ready = mkq;
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        if (q8_small(w, q, out, T)) return;
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }

    // ------------------------------------------------------------------------------------------------ qwen4exp
    void q4_init(size_t T) {
        const auto& g = m->g;
        const size_t N = (size_t) g.n_embd, HC = (size_t) g.hc, W = HC * N, LR = (size_t) g.hc_lr;
        xr = dalloc(T * W);
        hc_xn = dalloc(T * W);
        hc_gate = dalloc(T * W);
        hc_lo_raw = dalloc(T * (LR + HC));
        hc_lo = dalloc(T * LR);
        hc_inj = dalloc(T * HC);
        if (ix_on()) {
            const size_t id = (size_t) g.idx_key_dim, ih = (size_t) g.idx_q_heads, top = (size_t) ix_top();
            ix_k = dalloc(T * id);
            ix_q = dalloc(T * ih * id);
            ix_q2 = dalloc(T * ih * id);
            ix_sc = dalloc(T * (size_t) ((ctx + g.idx_block - 1) / g.idx_block));
            ix_sel = dalloc_t<int32_t>(T * top);
        }
        if (!g.has_ple()) return;
        ple_emb = dalloc(T * N);
        ple_v = dalloc(T * N);
        ple_g = dalloc(T * HC);
        ple_vrows = dalloc((size_t) kVerify * W);
        ple_tmp = dalloc((size_t) ple_hist_rows() * W);
        CK(cudaHostAlloc((void**) &ple_pin, T * N * sizeof(float), cudaHostAllocDefault));
    }
    /// The n-gram module runs before the layer's mixer and its norms, so their scratch buffers hold its temporaries (no VRAM of their own):
    /// the GDN mixer's qkv / hc / z+gdn_y (each T * 8192 floats), the gated-residual norm and gate buffers.
    void q4_ple_alias(size_t T) {
        const auto& g = m->g;
        if (!g.has_ple()) return;
        const size_t W = (size_t) g.hc_dim();
        if (g.ssm_conv_channels < (int64_t) W || g.ssm_value_dim * 2 < (int64_t) W || gdn_y != z + T * (size_t) g.ssm_value_dim) {
            std::fprintf(stderr, "strata-q36: qwen4exp: the scratch buffers do not have the shape the n-gram module needs\n");
            std::exit(1);
        }
        ple_k = qkv;
        ple_q = hc;
        ple_conv_out = z;
        ple_gated = hc_gate;
        ple_norm = hc_xn;
    }
    /// h = the block's input mixed from the residual's streams; hc_inj = the block's scatter weights (T rows).
    void q4_mix(const Mat& di, const Mat& up, const float* norm, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, HC = (int) g.hc;
        if (q4_normed_with != norm) k_q4_norm<<<dim3(HC, T), kThreads, 0, st>>>(xr, norm, hc_xn, N, HC, m->eps);
        q4_normed_with = nullptr;
        q4_mix_after_norm(di, up, T);
    }
    /// Set by forward() before each layer: the norm weights of whatever reads the residual next, so the previous block's last
    /// step can norm the streams in the same kernel (null: the next reader is not the next layer's mixer input).
    const float* q4_next_norm = nullptr;
    /// The weights hc_xn was already normed with by the previous block's last kernel (null: not done).
    const float* q4_normed_with = nullptr;
    /// q4_mix from the point where hc_xn (the normed streams) is ready.
    void q4_mix_after_norm(const Mat& di, const Mat& up, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, HC = (int) g.hc, LR = (int) g.hc_lr;
        mm(di, hc_xn, hc_lo_raw, T);
        k_q4_lo<<<grid1((int64_t) (LR + HC) * T), kThreads, 0, st>>>(hc_lo_raw, LR + HC, hc_lo, hc_inj, LR, HC, 1.0f / (float) HC, T);
        mm(up, hc_lo, hc_gate, T);
        k_q4_mix<<<T, kThreads, 0, st>>>(hc_xn, hc_gate, h, N, HC);
        xq_ready = false;
    }
    /// The mixer's output (y) goes back into the streams; then the MoE block's input is mixed.
    void q4_after_mixer(const Layer& L, int T) {
        const int N = (int) m->g.n_embd, HC = (int) m->g.hc;
        k_q4_combine_norm<<<dim3(HC, T), kThreads, 0, st>>>(xr, y, hc_inj, L.hc_f_norm, hc_xn, N, HC, m->eps);
        q4_mix_after_norm(L.hc_f_di, L.hc_f_up, T);
        xq_post = false;
    }
    /// The MoE block's output (the picked experts and the gated shared expert) goes back into the streams.
    void q4_moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, int sgs) {
        const int N = (int) m->g.n_embd, HC = (int) m->g.hc, Kp = (int) m->top_k;
        k_q4_moe_sum<<<T, kThreads, 0, st>>>(y, eparts, prow, ewts, Kp, shared, sgate, sgs, N);
        if (q4_next_norm) {
            k_q4_combine_norm<<<dim3(HC, T), kThreads, 0, st>>>(xr, y, hc_inj, q4_next_norm, hc_xn, N, HC, m->eps);
            q4_normed_with = q4_next_norm;
        } else {
            k_q4_combine<<<T, kThreads, 0, st>>>(xr, y, hc_inj, N, HC);
        }
        xq_ready = false;
    }
    /// The final mixer: hmain = the normed hidden of every row, from the residual's streams.
    void q4_head(int T) { q4_head_to(T, m->hc_out_down, m->hc_out_up, m->hc_out_norm, hmain); }
    void q4_head_to(int T, const Mat& down, const Mat& up, const float* norm, float* out) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, HC = (int) g.hc, LR = (int) g.hc_lr;
        if (q4_normed_with != norm) k_q4_norm<<<dim3(HC, T), kThreads, 0, st>>>(xr, norm, hc_xn, N, HC, m->eps);
        q4_normed_with = nullptr;
        mm(down, hc_xn, hc_lo_raw, T);
        k_q4_lo<<<grid1((int64_t) LR * T), kThreads, 0, st>>>(hc_lo_raw, LR, hc_lo, nullptr, LR, 0, 1.0f / (float) HC, T);
        mm(up, hc_lo, hc_gate, T);
        k_q4_mix<<<T, kThreads, 0, st>>>(hc_xn, hc_gate, out, N, HC);
    }
    /// The MTP block of qwen4exp over T rows: every stream of a row reads [enorm(embedding) | hnorm_s(seed stream s)] through
    /// eh_proj, then one attention + MoE layer on its own residual (xrm), then its own final mixer.  Row t's seed is the
    /// main model's residual (or the block's own for a chained draft) of the position before.
    void forward_mtp_q4(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, HC = (int) g.hc;
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        k_rms<<<T, kThreads, 0, st>>>(y, m->mtp_enorm, x, N, m->eps);
        k_q4_norm<<<dim3(HC, T), kThreads, 0, st>>>(seeds, m->mtp_hnorm, hc_xn, N, HC, m->eps);
        for (int s = 0; s < HC; ++s) {   // eh_proj one stream at a time: its input rows are T rows of [e | h_s]
            k_q4_cat<<<T, kThreads, 0, st>>>(x, hc_xn, mtp_cat, N, HC, s);
            mm(m->eh_proj, mtp_cat, h, T);
            k_q4_put<<<T, kThreads, 0, st>>>(h, xrm, N, HC, s);
        }
        float* main_xr = xr;
        xr = xrm;
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, nullptr, nullptr);
        q4_head_to(T, m->mtp_hc_down, m->mtp_hc_up, m->mtp_hc_norm, hmtp);
        xr = main_xr;
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
    }
    /// The conv history takes `keep` more rows of `cur`.
    void q4_ple_hist(const float* cur, int keep, cudaStream_t cs) {
        const int W = (int) (m->g.hc * m->g.n_embd), rows = ple_hist_rows();
        k_q4_ple_hist<<<grid1((int64_t) rows * W), kThreads, 0, cs>>>(ple_hist, cur, ple_tmp, keep, W, rows);
        CK(cudaMemcpyAsync(ple_hist, ple_tmp, (size_t) rows * W * 4, cudaMemcpyDeviceToDevice, cs));
    }
    /// The attention of a full-attention layer over the blocks the indexer picks, for T rows (q, gate and the cache are ready).
    void q4_sparse(const Layer& L, size_t li, int T, const int32_t* dpos) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim, ID = (int) g.idx_key_dim,
                  IH = (int) g.idx_q_heads, KP = (int) g.idx_block, TOP = ix_top();
        const int n_blocks = (ctx + KP - 1) / KP;
        f32mm(L.idx_k, h, ix_k, N, ID, T);
        k_q4_ik_store<<<T, ID, 0, st>>>(ix_k, ik[li], dpos, ID);
        k_q4_pool<<<T / KP + 1, ID, 0, st>>>(ik[li], ipool[li], L.idx_kn, dpos, T, ID, KP, m->eps, m->rope_base, m->n_rot);
        f32mm(L.idx_q, h, ix_q, N, IH * ID, T);
        k_q4_iq_prep<<<dim3(IH, T), ID, 0, st>>>(ix_q, L.idx_qn, ix_q2, dpos, ID, m->eps, m->rope_base, m->n_rot);
        k_q4_iscore<<<dim3((n_blocks + 127) / 128, T), 128, 0, st>>>(ix_q2, ipool[li], ix_sc, dpos, IH, ID, KP, TOP, n_blocks);
        k_q4_itop<<<T, 1024, 0, st>>>(ix_sc, ix_sel, dpos, KP, TOP, n_blocks);
        k_q4_sattn<<<dim3(T, HKV), 256, 0, st>>>(q, gate, kc[li], vc[li], ix_sel, dpos, H, HKV, ctx, 1.0f / sqrtf((float) HD), kv_q8,
                                                 TOP, KP, att);
    }
    /// The n-gram module on the residual of the layer it belongs to (T rows; ple_emb holds their table rows).
    /// `verify`: a verify window - the history is read, not written (commit() writes it for the kept rows).
    void q4_ple(const Layer& L, int T, bool verify) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, HC = (int) g.hc, W = N * HC, kern = (int) g.ple_conv_kernel, dil = (int) g.ple_ngram;
        f32mm(L.ple_key, ple_emb, ple_k, N, W, T);
        f32mm(L.ple_value, ple_emb, ple_v, N, N, T);
        k_q4_norm<<<dim3(HC, T), kThreads, 0, st>>>(ple_k, L.ple_nk, ple_k, N, HC, m->eps);
        k_q4_norm<<<dim3(HC, T), kThreads, 0, st>>>(xr, L.ple_nq, ple_q, N, HC, m->eps);
        k_q4_ple_gate<<<dim3(HC, T), kThreads, 0, st>>>(ple_k, ple_q, ple_g, N, HC);
        k_q4_ple_gated<<<T, kThreads, 0, st>>>(ple_v, ple_g, ple_gated, N, HC);
        k_q4_norm<<<dim3(HC, T), kThreads, 0, st>>>(ple_gated, L.ple_nc, ple_norm, N, HC, m->eps);
        if (verify) CK(cudaMemcpyAsync(ple_vrows, ple_norm, (size_t) T * W * 4, cudaMemcpyDeviceToDevice, st));
        k_q4_ple_conv<<<grid1((int64_t) T * W), kThreads, 0, st>>>(ple_hist, ple_norm, L.ple_conv, ple_conv_out, T, W, kern, dil);
        k_q4_ple_add<<<grid1((int64_t) T * W), kThreads, 0, st>>>(xr, ple_gated, ple_conv_out, (int64_t) T * W);
        if (!verify) q4_ple_hist(ple_norm, T, st);
    }
    /// The table rows of the T tokens `toks` (host), uploaded to ple_emb: each token hashes itself with the tokens before it
    /// (those of this call, then the history) once per n-gram size and head.  A missing predecessor, or one that is the end
    /// token, ends the window: it and everything before it read as the end token.
    void q4_ple_fill(const int32_t* toks, int T) {
        if (!m->g.has_ple()) return;
        const auto& g = m->g;
        const int hd = (int) g.ple_head_dim, heads = (int) g.ple_heads(), gram = (int) g.ple_ngram, per = (int) g.ple_heads_per_ngram;
        const int prev_n = gram - 1;
        CK(cudaStreamSynchronize(st));   // the pinned rows are free again
        std::vector<int64_t> ctx((size_t) gram);
        for (int i = 0; i < T; ++i) {
            ctx[0] = toks[i];
            bool cut = false;
            for (int s = 1; s < gram; ++s) {
                const int j = i - s;
                const int64_t tk = j >= 0 ? toks[j] : (prev_n + j >= 0 ? ple_prev[prev_n + j] : -1);
                cut = cut || tk < 0 || tk == g.ple_eos;
                ctx[(size_t) s] = cut ? g.ple_eos : tk;
            }
            for (int n = 2; n <= gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * g.ple_mult[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[(size_t) j] * g.ple_mult[j];
                for (int k = 0; k < per; ++k) {
                    const int h = (n - 2) * per + k;
                    const int64_t row = (int64_t) (mixed % g.ple_vocab[h] + g.ple_offset[h]);
                    ple_dequant_row(m->ple_type, m->ple_table + (size_t) row * m->ple_row, hd, ple_pin + ((size_t) i * heads + h) * hd);
                }
            }
        }
        CK(cudaMemcpyAsync(ple_emb, ple_pin, (size_t) T * heads * hd * 4, cudaMemcpyHostToDevice, st));
    }
    /// The tokens `toks` are kept: they are the history of the next ones.
    void q4_ple_commit(const int32_t* toks, int n) {
        const int prev_n = (int) m->g.ple_ngram - 1;
        std::vector<int32_t> seq(ple_prev, ple_prev + prev_n);
        seq.insert(seq.end(), toks, toks + n);
        for (int i = 0; i < prev_n; ++i) ple_prev[i] = seq[seq.size() - (size_t) prev_n + (size_t) i];
    }

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout) {
        if (q4) {
            if (m->g.has_ple() && (int64_t) li == m->g.ple_layer) q4_ple(L, T, verify);
            q4_mix(L.hc_a_di, L.hc_a_up, L.hc_a_norm, T);
        }
        const LayerTail tail = layer_front(L, li, T, p0, dpos, graph_mode, verify);
        layer_back(li, T, tail, wn, hout);
    }
    /// What layer_back needs from layer_front.
    struct LayerTail {
        bool hy_rows = false;            // the layer ran the hybrid rows path: the CPU pool's experts are still to come
        bool ext = false;                // the shared expert's gate is the last column of logits_r
        const int32_t* prow = nullptr;   // entry -> sorted row (the prompt's MMQ path), or null
    };
    /// The layer up to the point where the host takes part: the mixer, the router, the experts the GPU computes and the shared
    /// expert, all queued on the stream.
    LayerTail layer_front(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        if (!L.attn) {
            // (win_row0: the second of two interleaved windows keeps its rows after the first one's, where commit_rows expects them)
            float* qkv_b = verify ? v_qkv[li] + (size_t) win_row0 * (size_t) C : qkv;
            float* hc_b = verify ? v_hc[li] + (size_t) win_row0 * (size_t) C : hc;
            float* al_b = verify ? v_alpha[li] + (size_t) win_row0 * (size_t) HV : alpha;
            float* be_b = verify ? v_beta[li] + (size_t) win_row0 * (size_t) HV : beta;
            prep_in(T);
            apply(L.qkv, xq, qkv_b, T);
            apply(L.zg, xq, z, T);
            if (T <= kGemmT) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                      HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
                k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                                  !verify, d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, rows_G), dim3(128, 4), 0, st>>>(nullptr, hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps,
                                                                     gdn_y, HK, HV, 1, !verify, d_S_tab + li * n_sess,
                                                                     d_gslot, d_grow0, d_gcnt);
            } else {
                // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
                // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
                // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
                // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
                // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
                // a prompt chunk: tiles of kConvTile tokens side by side (tile mode); else one block per head walks the tokens
                const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
                k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
                if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                    k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                      be_b, gdn_y, HK, HV, T);
                    k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
                } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                           T, !verify);
                }
            }
            mm(L.ssm_out, gdn_y, y, T);
        } else {
            prep_in(T);
            apply(L.wq, xq, qg, T);
            apply(L.wk, xq, kx, T);
            apply(L.wv, xq, vx, T);
            RowSel rs;
            if (rows_mode) {
                rs.cell = d_rcell;
                rs.slot = d_rslot;
                rs.delta = d_rdelta;
                rs.kc = d_kc_tab + li * n_sess;
                rs.vc = d_vc_tab + li * n_sess;
            }
            k_attn_prep<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, rows_mode ? nullptr : kc[li],
                                                              rows_mode ? nullptr : vc[li], H, HKV, HD, m->n_rot, dpos, ctx,
                                                              m->rope_base, m->eps, d_delta, mtab_now, kv_q8, rs);
            if (q4 && ix_on()) {
                q4_sparse(L, li, T, dpos);
            } else if (T > kGemmT) {
                // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
                // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
                // FP16 probabilities; the queries in slices whose scores fit
                const int P = (int) p0 + T;
                const int ldp = (P + 7) / 8 * 8;
                const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
                const int G = H / HKV;
                const float one = 1.0f, zero = 0.0f;
                k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
                if (P > flash_min) {
                    // tiles of keys: each is converted once, the query tile sees them all with a running softmax
                    const size_t s_floats = kAttScoreFloats / HKV;
                    const int tq_cap = (int) std::min<int64_t>(T, 512);
                    const int Kt = (int) std::min<size_t>(4096, std::max<size_t>(64, s_floats / ((size_t) G * tq_cap) / 64 * 64));
                    const int tqf = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (s_floats / ((size_t) G * Kt))));
                    const float scale = 1.0f / sqrtf((float) HD);
                    const size_t rowb = kv_row_bytes(HD, kv_q8);
                    for (int t0 = 0; t0 < T; t0 += tqf) {
                        const int nt = std::min(tqf, T - t0);
                        const int keys = (int) p0 + t0 + nt;   // the last query of the tile sees the keys 0 .. keys - 1
                        for (int kvh = 0; kvh < HKV; ++kvh) {
                            const size_t head_off = (size_t) kvh * ctx * rowb;
                            const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                            float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                            for (int kb = 0; kb < keys; kb += Kt) {
                                const int kw = std::min(Kt, keys - kb);
                                k_kv_f16<<<grid1((int64_t) kw * HD), kThreads, 0, st>>>(kc[li] + head_off + (size_t) kb * rowb, kv16, ctx, kw, HD, 1, kv_q8);
                                if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, kw, nt, HD, &one, kv16, CUDA_R_16F, HD,
                                                               0, Qh, CUDA_R_16F, H * HD, HD, &zero, att_s, CUDA_R_32F, Kt,
                                                               (long long) nt * Kt, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                                    CUBLAS_STATUS_SUCCESS) {
                                    std::fprintf(stderr, "strata-q36: attention scores GEMM failed\n");
                                    std::exit(1);
                                }
                                k_attn_online<<<dim3(nt, G), kThreads, 0, st>>>(att_s, att_p16, att, fm, fl, Kt, nt, kw, kb, (int) p0 + t0, t0,
                                                                                scale, H, G, HD, kvh);
                                k_kv_f16<<<grid1((int64_t) kw * HD), kThreads, 0, st>>>(vc[li] + head_off + (size_t) kb * rowb, kv16, ctx, kw, HD, 1, kv_q8);
                                if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, kw, &one, kv16, CUDA_R_16F, HD,
                                                               0, att_p16, CUDA_R_16F, Kt, (long long) nt * Kt, &one, Oh, CUDA_R_32F,
                                                               H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                                    CUBLAS_STATUS_SUCCESS) {
                                    std::fprintf(stderr, "strata-q36: attention values GEMM failed\n");
                                    std::exit(1);
                                }
                            }
                            k_attn_norm<<<dim3(nt, G), kThreads, 0, st>>>(att, fl, t0, H, G, HD, kvh);
                        }
                    }
                } else
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    for (int kvh = 0; kvh < HKV; ++kvh) {   // one K / V head at a time: kv16, att_s, att_p16 hold only its share
                        const size_t head_off = (size_t) kvh * ctx * kv_row_bytes(HD, kv_q8);
                        k_kv_f16<<<grid1((int64_t) P * HD), kThreads, 0, st>>>(kc[li] + head_off, kv16, ctx, P, HD, 1, kv_q8);
                        const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, kv16, CUDA_R_16F, HD,
                                                       0, Qh, CUDA_R_16F, H * HD, HD, &zero, att_s, CUDA_R_32F, ldp,
                                                       (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                        k_attn_softmax16<<<dim3(nt, G), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                           1.0f / sqrtf((float) HD));
                        k_kv_f16<<<grid1((int64_t) P * HD), kThreads, 0, st>>>(vc[li] + head_off, kv16, ctx, P, HD, 1, kv_q8);
                        float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, kv16, CUDA_R_16F, HD,
                                                       0, att_p16, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                       H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention values GEMM failed\n");
                            std::exit(1);
                        }
                    }
                }
                k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
            } else {
                // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
                // context, past-the-end chunks return at once)
                const int rows_per = att_rows / H;
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    const int nc = graph_mode ? n_chunk
                                              : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                    if (kv_q8 && HD == 256 && H == HKV * kGqa && !attn_per_head) {
                        if (attn_ahead == 16)
                            k_attn_part_gqa<16><<<dim3(nc, nt * HKV), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : kc[li],
                                                                                            rows_mode ? nullptr : vc[li], dpos, t0, H, HKV,
                                                                                            ctx, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm,
                                                                                            pl, rs);
                        else
                            k_attn_part_gqa<8><<<dim3(nc, nt * HKV), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : kc[li],
                                                                                           rows_mode ? nullptr : vc[li], dpos, t0, H, HKV,
                                                                                           ctx, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm,
                                                                                           pl, rs);
                    } else {
                        k_attn_part<<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : kc[li],
                                                                             rows_mode ? nullptr : vc[li], dpos, t0, H, HKV, ctx,
                                                                             1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl,
                                                                             kv_q8, rs);
                    }
                    k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, rs);
                }
            }
            mm(L.wo, att, y, T);
        }
        if (q4) q4_after_mixer(L, T);
        else add_rms_post(L, T);
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        const bool one = T == 1;
        // a decode batch of up to 8 rows takes the router and the shared expert's gate in one product too (rows of 257) when the fused
        // router follows; the prompt chunks and the checks keep the separate products
        const bool ext = one || (fast_k && std::getenv("STRATA_Q36_NO_EXT") == nullptr && !verify_k && T <= kGemmT && g.n_expert == 256 && q36k::route_group_supports(Kp));
        if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
        else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = lhy(li) && (T <= hybrid_t || !main_hybrid);
        const bool mmq_rows = !hy_rows && T > kGemmT && use_mmq;
        if (!(!mmq_rows && route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T, ext ? (int) g.n_expert + 1 : (int) g.n_expert)))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && use_mmq) {
            // a prompt chunk: the experts on llama.cpp's MMQ (int8, the weights read once per expert): the entries
            // sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down into rows the
            // combine reads through entry -> sorted row
            const int ne = (int) g.n_expert;
            CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
            k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt);
            k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
            k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
            CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_rb, rbounds, (size_t) (ne + 1) * 4, cudaMemcpyDeviceToHost, st));
            const int cpu_n = lhy(li) ? cpu_expert_count() : 0;
            if (cpu_n > 0) {   // what the CPU share needs: its entries' tokens and the hidden rows
                CK(cudaMemcpyAsync(h_ids, ent_tok, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
            }
            if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (lhy(li))
                for (int x = 0; x < ne; ++x) hy[li].score[(size_t) x] += h_cnt[li * g.n_expert + x];
            const int64_t maxr = hpin[10];
            MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);   // every entry's row, once for all groups
            // The experts in groups: a streamed layer's staging buffer holds `mmq_group` of them at a time (copied
            // while the previous group is multiplied), a layer all in VRAM is one group.  A group's products see only
            // its own rows [r0, r1) of the sorted entries.
            const bool streamed = lhy(li);
            const int group = streamed ? std::max(1, mmq_group) : ne;
#if defined(STRATA_Q36_CPU_POOL)
            namespace C = strata::kernels::cpu;
            std::vector<C::ExpertJobMulti> cpu_jobs;
            std::vector<C::NativeFmt> cpu_fmt;
            std::future<void> cpu_run;
            const int ne_gpu = ne - cpu_n;
            const int64_t r_cpu0 = h_rb[ne_gpu];
            if (cpu_n > 0 && n_ent > r_cpu0) {
                Hy& H = hy[li];
                if (ev_cpu_h2d == nullptr) CK(cudaEventCreateWithFlags(&ev_cpu_h2d, cudaEventDisableTiming));
                CK(cudaEventSynchronize(ev_cpu_h2d));
                std::vector<char> quantized((size_t) T, 0);
                cpu_fmt.reserve((size_t) (n_ent - r_cpu0));
                for (int x = ne_gpu; x < ne; ++x)
                    for (int64_t r = h_rb[x]; r < h_rb[x + 1];) {
                        C::ExpertJobMulti j;
                        C::NativeFmt& f = cpu_fmt.emplace_back(H.fmt);
                        j.blob = cpu_gate_up(L, (size_t) x, f);
                        j.fmt = &f;
                        for (; r < h_rb[x + 1] && j.nt < C::MAXT; ++r) {
                            const int t = h_ids[r];
                            if (!quantized[(size_t) t]) {
                                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                                quantized[(size_t) t] = 1;
                            }
                            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
                            j.out[j.nt] = cpu_out + (size_t) (r - r_cpu0) * N;
                            ++j.nt;
                        }
                        cpu_jobs.push_back(j);
                    }
                cpu_run = std::async(std::launch::async, [&] {
                    pool->run_split_multi_native(H.fmt, cpu_jobs.data(), (int) cpu_jobs.size());
                });
            }
#else
            const int ne_gpu = ne;
#endif
            for (int e0 = 0; e0 < ne_gpu; e0 += group) {
                const int n = std::min(group, ne - e0);
                const int64_t r0 = h_rb[e0], r1 = h_rb[e0 + n];
                const uint8_t* wbase = streamed ? stream_take((int) li, e0) : L.blobs + (size_t) e0 * L.stride;
                if (r1 > r0) {
                    MMQ::Product gu;
                    gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
                    gu.n = n; gu.xq = mq_x; gu.bounds = rbounds + e0; gu.ids = ident; gu.total_rows = n_ent;
                    gu.max_rows = maxr; gu.dst = mq_gu; gu.ld_dst = 2 * FF;
                    mctx->run(gu, st);
                    MMQ::swiglu(mq_gu + (size_t) r0 * 2 * FF, mq_h + (size_t) r0 * FF, r1 - r0, FF, false, st);
                    // the group's rows quantized on their own (the MMQ layout depends on the row count): its bounds
                    // and its output rows are numbered from r0
                    MMQ::quantize(mq_h + (size_t) r0 * FF, nullptr, mq_hq, L.L.d_type, FF, FF, r1 - r0, st);
                    k_sub_bounds<<<grid1(n + 1), kThreads, 0, st>>>(rbounds + e0, n + 1, (int32_t) r0, rb_rel);
                    MMQ::Product dn;
                    dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
                    dn.expert_bytes = L.stride; dn.n = n; dn.xq = mq_hq; dn.bounds = rb_rel; dn.ids = ident + r0;
                    dn.total_rows = r1 - r0; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
                    mctx->run(dn, st);
                }
                if (streamed) stream_done();
            }
#if defined(STRATA_Q36_CPU_POOL)
            if (cpu_run.valid()) {
                cpu_run.get();
                CK(cudaMemcpyAsync(eparts + (size_t) r_cpu0 * N, cpu_out, (size_t) (n_ent - r_cpu0) * N * 4, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev_cpu_h2d, st));
            }
#endif
            prow = rinv;
        } else {
            group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        }
        // the shared expert, scaled by sigmoid(w . h)
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
        if (T <= kGemmT) {
            if (!shared_gu(L, T)) {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);   // SwiGLU and its q8_1 image in one launch
            }
            mmq(L.sh_down, q8, sy, T);
        } else {
            apply(L.sh_gate, xq, sg, T);
            apply(L.sh_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        return {hy_rows, ext, prow};
    }
    /// The rest of the layer: the CPU pool's experts (while the GPU runs what layer_front queued), merged; then the combine,
    /// the shared expert's gate, the residual add and the next norm in one launch.
    void layer_back(size_t li, int T, const LayerTail& tail, const float* wn, float* hout) {
        const int ne = (int) m->g.n_expert;
        if (tail.hy_rows) moe_hybrid_cpu(li, T);
        if (q4) {
            q4_moe_end(T, tail.prow, sy, tail.ext ? logits_r + ne : sgate, tail.ext ? ne + 1 : 1);
            return;
        }
        moe_end(T, tail.prow, sy, tail.ext ? logits_r + ne : sgate, wn, hout, tail.ext ? ne + 1 : 1);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && T > hybrid_t && use_mmq) {
            std::vector<int> seq;
            for (size_t l = 0; l < m->layers.size(); ++l)
                if (lhy(l)) seq.push_back((int) l);
            stream_begin(seq);
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        if (q4) {   // the residual starts as hc copies of the embedding; every block's input is mixed from its streams
            k_q4_init<<<T, kThreads, 0, st>>>(x, xr, N, (int) g.hc);
            const size_t n_layers = m->layers.size();
            for (size_t l = 0; l < n_layers; ++l) {
                const bool next_is_ple = g.has_ple() && (int64_t) (l + 1) == g.ple_layer;
                q4_next_norm = next_is_ple ? nullptr : l + 1 < n_layers ? m->layers[l + 1].hc_a_norm : m->hc_out_norm;
                layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, nullptr, nullptr);
            }
            q4_next_norm = nullptr;
            q4_head(T);
            if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
            return;
        }
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
        k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);   // later layers: from k_moe_out
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,
                  last ? hmain : h);
        }
        if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The draft head: the MTP block's pick over the first `draft_n` rows of the output matrix only (the lowest token ids are
    /// the most frequent ones).  A draft only proposes: the verify window decides, so a token outside the subset is a
    /// rejected draft and nothing else - the answer is the plain greedy answer whatever draft_n is.  0 = the whole vocabulary.
    int draft_n = 0;
    bool chain_device = false;   // STRATA_Q36_CHAIN_DEV
    // STRATA_Q36_HEAD2=1 (needs STRATA_Q36_DRAFT_LIST and a Q6_K output matrix): the verify pass first computes the logits of the listed tokens only; when
    // the row norms prove that no other token can beat their best, that best is the pick (no pass over the whole matrix), else the whole
    // matrix runs as before.  The bound is |w| |h| x 1.05, so a pick is only taken when it is safe.
    bool head2 = false;
    float *h2_logits = nullptr, *h2_wnorm = nullptr, *h2_hnorm = nullptr, *h2_mx = nullptr;
    uint8_t* h2_in_subset = nullptr;
    int32_t *h2_cnt = nullptr, *h2_ids = nullptr, *h2_cnt_h = nullptr;
    long long h2_hit = 0, h2_miss = 0;
    void head2_init() {
        if (std::getenv("STRATA_Q36_HEAD2") == nullptr) return;
        if (m->head_sub.d == nullptr || m->head_norm.empty()) {
            std::fprintf(stderr, "strata-q36: STRATA_Q36_HEAD2 needs STRATA_Q36_DRAFT_LIST and a Q6_K output matrix: off\n");
            return;
        }
        const size_t ns = m->draft_ids.size(), V = (size_t) m->head.n_out;
        h2_logits = dalloc((size_t) kVerify * ns);
        h2_wnorm = dalloc(V);
        CK(cudaMemcpy(h2_wnorm, m->head_norm.data(), V * 4, cudaMemcpyHostToDevice));
        h2_hnorm = dalloc(kVerify);
        h2_mx = dalloc(kVerify);
        h2_cnt = dalloc_t<int32_t>(kVerify);
        h2_ids = dalloc_t<int32_t>(ns);
        CK(cudaMemcpy(h2_ids, m->draft_ids.data(), ns * 4, cudaMemcpyHostToDevice));
        h2_in_subset = dalloc_t<uint8_t>(V);
        std::vector<uint8_t> flags(V, 0);
        for (int32_t id : m->draft_ids) flags[(size_t) id] = 1;
        CK(cudaMemcpy(h2_in_subset, flags.data(), V, cudaMemcpyHostToDevice));
        CK(cudaHostAlloc((void**) &h2_cnt_h, kVerify * 4, cudaHostAllocDefault));
        head2 = true;
    }
    /// The picks of n rows (n <= kVerify) of normed hidden vectors: the listed subset first, the whole matrix when a pick is not proven.
    void head_rows_pruned(const float* hn, int n, float* lg, int32_t* pk) {
        const int ns = (int) m->draft_ids.size();
        mm(m->head_sub, hn, h2_logits, n);
        k_row_max<<<n, kThreads, 0, st>>>(h2_logits, ns, h2_mx);
        k_row_norm<<<n, kThreads, 0, st>>>(hn, (int) m->g.n_embd, h2_hnorm);
        CK(cudaMemsetAsync(h2_cnt, 0, (size_t) n * 4, st));
        k_prune_count<<<dim3(64, n), kThreads, 0, st>>>(h2_wnorm, h2_in_subset, (int) m->head.n_out, h2_hnorm, h2_mx, h2_cnt);
        CK(cudaMemcpyAsync(h2_cnt_h, h2_cnt, (size_t) n * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        bool proven = true;
        for (int r = 0; r < n; ++r) proven = proven && h2_cnt_h[r] == 0;
        if (!proven) {
            ++h2_miss;
            head_rows(hn, n, lg, pk);
            return;
        }
        ++h2_hit;
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(h2_logits, ns, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(h2_logits, kArgBlocks, pk, amv, ami, true);
        k_map_pick<<<1, 32, 0, st>>>(pk, h2_ids, n);
    }
    // STRATA_Q36_STRICT=1: a routed expert gives the bits of the CPU kernels wherever it is computed, so the output does not depend
    // on the slots or on the prefetch guesses. strict_gpu: the experts in VRAM slots run kernels with the CPU's arithmetic
    // (setup_strict decides it per model); otherwise no expert is resident, no guess is made and the CPU computes them all.
    // STRATA_Q36_STRICT=cpu asks for the second form.
    bool strict = false;
    bool strict_gpu_wanted = false;
    bool strict_gpu = false;
    std::vector<char> strict_cpu_layer;   // per state index: the layer's formats have no strict GPU kernel, the CPU computes its experts
    bool strict_on_gpu(size_t li) const { return strict_gpu && !(li < strict_cpu_layer.size() && strict_cpu_layer[li]); }
    /// The CPU computes this layer's gate/up rows with the 4-bit kernel on repacked rows (build_jobs_glue sets gu_odd4 the same way)
    static bool layer_odd4(const Layer& L) { return L.hblobs == nullptr && L.rp_g != nullptr; }
    /// Expert x's down matrix: the page-locked copy when the layer has one (the CPU jobs, the slot uploads and the streamed prompt chunks all
    /// read it: no page of the file is needed for it any more), else the GGUF in place.
    static const uint8_t* down_of(const Layer& L, size_t x) { return (L.rp_d != nullptr ? L.rp_d : L.src_d) + x * L.src_dsz; }
    /// Expert x's gate/up as a CPU job reads them: the repacked page-locked copies (the 4-bit kernel) or the GGUF's IQ3_S bytes in place.
    /// Fills the format fields the choice needs; returns the gate row pointer, the job's blob.
    static const uint8_t* cpu_gate_up(const Layer& L, size_t x, strata::kernels::cpu::NativeFmt& f) {
        const uint8_t* gate = L.rp_g != nullptr ? L.rp_g + x * L.rp_gsz : L.src_g + x * L.src_gsz;
        const uint8_t* up = L.rp_g != nullptr ? L.rp_u + x * L.rp_gsz : L.src_u + x * L.src_gsz;
        f.up_off = (size_t) ((uintptr_t) up - (uintptr_t) gate);   // modular: the files' tensor order does not matter
        f.down_off = (size_t) ((uintptr_t) down_of(L, x) - (uintptr_t) gate);
        if (L.rp_g != nullptr) { f.gu_odd4 = true; f.gu_row = L.rp_gsz / (size_t) f.n_ff; }
        return gate;
    }
    int attn_ahead = 8;          // STRATA_Q36_ATTN_AHEAD: V cells loaded together by the decode attention kernel
    bool head_sub_off() const { return m->head_sub.d == nullptr; }
    int32_t draft_token(int32_t picked) const {
        return m->head_sub.d != nullptr && picked >= 0 && picked < (int32_t) m->draft_ids.size() ? m->draft_ids[(size_t) picked] : picked;
    }
    void head_draft(const float* hn) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (m->head_sub.d != nullptr) {   // the listed rows only; the pick is an index into the list (draft_token maps it)
            mm(m->head_sub, hn, logits_m, 1);
            k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, m->head_sub.n_out, pick_m, amv, ami, false);
            k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
            return;
        }
        const Mat& hd = m->head;
        if (!fast_k || draft_n <= 0 || draft_n >= g.n_vocab || draft_n % 8 != 0 || hd.type != 8 || hd.n_in != N || N / 32 != 64) {
            head_rows(hn, 1, logits_m, pick_m);
            return;
        }
        quant(hn, N, 1, q8);
        const uint8_t* pk = nullptr;
        for (const auto& p : m->packed)
            if (std::get<0>(p) == hd.d) pk = std::get<1>(p);
        if (pk) {
            const half* dpl = reinterpret_cast<const half*>(pk + (size_t) hd.n_in * hd.n_out);
            q36k::launch_q8_rows<1, 2, true>(pk, dpl, q8, logits_m, 64, draft_n, st);
        } else {
            q36k::launch_q8_rows<1, 2, false>(hd.d, nullptr, q8, logits_m, 64, draft_n, st);
        }
        k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
        k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && use_mmq) stream_begin({(int) m->layers.size()});
        if (q4) {
            forward_mtp_q4(T, p0, seeds, draft, graph_mode);
            return;
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep, cudaStream_t cs = nullptr, float* conv_out = nullptr) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        if (cs == nullptr) cs = st;
        if (conv_out == nullptr) conv_out = hc;
        if (q4 && ple_hist) q4_ple_hist(ple_vrows, n_keep, cs);
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<C / 128, 128, 0, cs>>>(conv[l], v_qkv[l], L.conv, conv_out, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, cs>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
    }

    /// STRATA_Q36_OVERLAP_STATS: one line per decode / speculative step.  Times are host wall-clock, so the GPU work
    /// that the step overlaps with the CPU shows up as the part of `rest` that is not launch time.
    struct OvMark {
        Clock::time_point t0;
        double wait = 0, prep = 0, cpu = 0, enq = 0;
        long long cpu_n = 0, gpu_n = 0, jobs = 0, layers = 0, ready = 0;
    };
    long long ov_steps = 0;
    OvMark ov_mark() const {
        OvMark a;
        a.t0 = Clock::now();
        a.wait = hy_wait_ms;
        a.prep = hy_prep_ms;
        a.cpu = hy_cpu_ms;
        a.enq = ov_enq_ms;
        a.cpu_n = hy_cpu;
        a.gpu_n = hy_gpu;
        a.jobs = hy_jobs;
        a.layers = ov_layers;
        a.ready = ov_route_ready;
        return a;
    }
    void ov_report(const char* what, const OvMark& a) {
        if (++ov_steps % ov.stats_every != 0) return;
        const double total = ms_since(a.t0), wait = hy_wait_ms - a.wait, prep = hy_prep_ms - a.prep;
        const double cpu_all = hy_cpu_ms - a.cpu, enq = ov_enq_ms - a.enq;
        std::fprintf(stderr, "strata-q36 OVERLAP %s: total %.2f ms = GPU wait %.2f + host glue %.2f + pool %.2f + upload/merge "
                     "enqueue %.2f + rest %.2f; expert entries: %lld on the CPU (%lld weight sets read), %lld on the GPU; router result "
                     "already there when the host looked: %lld of %lld layers\n", what, total, wait, prep, cpu_all - prep, enq,
                     total - wait - cpu_all - enq, hy_cpu - a.cpu_n, hy_jobs - a.jobs, hy_gpu - a.gpu_n,
                     ov_route_ready - a.ready, ov_layers - a.layers);
    }

    /// ov.commit: commit() on a side stream, so the next step's MTP forward (attention only: it neither reads nor
    /// writes the GDN state or the verify buffers) starts without waiting for it.  Everything that reads or moves the
    /// GDN state, or reuses the verify buffers the commit reads, calls join_commit() first (spec_step's next verify
    /// forward, process, the batch rows, select, reset, copy_session, the checkpoints).
    void commit_overlapped(int n_keep) {
        if (sc == nullptr) {
            CK(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&ev_commit_in, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_commit_out, cudaEventDisableTiming));
            CK(cudaMalloc(&sc_hc, (size_t) kVerify * m->g.ssm_conv_channels * 4));
        }
        join_commit();
        CK(cudaEventRecord(ev_commit_in, st));
        CK(cudaStreamWaitEvent(sc, ev_commit_in, 0));
        if (ov.verify) verify_commit_begin();
        commit(n_keep, sc, sc_hc);
        if (ov.verify) verify_commit_end(n_keep);
        CK(cudaEventRecord(ev_commit_out, sc));
        commit_pending = true;
    }
    void join_commit() {
        if (!commit_pending) return;
        CK(cudaStreamWaitEvent(st, ev_commit_out, 0));
        commit_pending = false;
        if (ov.verify) verify_commit_compare();
    }
    /// STRATA_Q36_VERIFY_OVERLAP for the commit: the first GDN layer's state is copied before the side-stream commit and
    /// run again the old way (own scratch) after it; join_commit() compares the two states bitwise.
    void verify_commit_begin() {
        const auto& g = m->g;
        if (vc_layer < 0) {
            for (size_t l = 0; l < m->layers.size() && vc_layer < 0; ++l)
                if (!m->layers[l].attn) vc_layer = (int) l;
            if (vc_layer < 0) return;
            CK(cudaMalloc(&vc_S, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4));
            CK(cudaMalloc(&vc_conv, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4));
            CK(cudaMalloc(&vc_hc, (size_t) kVerify * g.ssm_conv_channels * 4));
        }
        CK(cudaMemcpyAsync(vc_S, S[vc_layer], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                           cudaMemcpyDeviceToDevice, sc));
        CK(cudaMemcpyAsync(vc_conv, conv[vc_layer], (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4,
                           cudaMemcpyDeviceToDevice, sc));
    }
    void verify_commit_end(int n_keep) {
        if (vc_layer < 0) return;
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        const Layer& L = m->layers[(size_t) vc_layer];
        k_conv_seq<<<C / 128, 128, 0, sc>>>(vc_conv, v_qkv[vc_layer], L.conv, vc_hc, C, 2 * HK, m->eps, n_keep, true);
        k_gdn_seq<<<HV, dim3(128, 4), 0, sc>>>(vc_S, v_hc[vc_layer], C, v_alpha[vc_layer], v_beta[vc_layer], z, L.ssm_norm,
                                               m->eps, nullptr, HK, HV, n_keep, true);
    }
    void verify_commit_compare() {
        if (vc_layer < 0) return;
        const auto& g = m->g;
        CK(cudaStreamSynchronize(sc));
        const size_t s_bytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
        const size_t c_bytes = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4;
        std::vector<char> a(s_bytes + c_bytes), b(s_bytes + c_bytes);
        CK(cudaMemcpy(a.data(), S[vc_layer], s_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(a.data() + s_bytes, conv[vc_layer], c_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), vc_S, s_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data() + s_bytes, vc_conv, c_bytes, cudaMemcpyDeviceToHost));
        ++ov_v_calls;
        if (a != b) {
            ++ov_v_bad;
            std::fprintf(stderr, "strata-q36 VERIFY_OVERLAP commit: layer %d state after the side-stream commit differs from "
                         "the old way's\n", vc_layer);
        }
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// Expert x of layer L into the blob at `dst` (device memory): from the host arena, or - experts mapped - from the
    /// GGUF's three expert tensors.
    void upload_expert(const Layer& L, int64_t x, uint8_t* dst, cudaStream_t s) const {
        if (L.hblobs != nullptr) {
            CK(cudaMemcpyAsync(dst, L.hblobs + (size_t) x * L.stride, L.L.bytes, cudaMemcpyHostToDevice, s));
            return;
        }
        CK(cudaMemcpyAsync(dst, L.src_g + (size_t) x * L.src_gsz, L.src_gsz, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(dst + L.L.up_off, L.src_u + (size_t) x * L.src_gsz, L.src_gsz, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(dst + L.L.down_off, down_of(L, (size_t) x), L.src_dsz, cudaMemcpyHostToDevice, s));
    }
    /// Experts [x0, x0 + n) of layer L into consecutive blobs, `stride` apart, at `dst`; the bytes between a blob's end
    /// and the next one's start are zero, as in the arena.
    void upload_run(const Layer& L, int x0, int n, uint8_t* dst, cudaStream_t s) const {
        if (L.hblobs != nullptr) {
            CK(cudaMemcpyAsync(dst, L.hblobs + (size_t) x0 * L.stride, (size_t) n * L.stride, cudaMemcpyHostToDevice, s));
            return;
        }
        const size_t un = (size_t) n;
        const bool gaps = L.L.up_off != L.src_gsz || L.L.down_off != 2 * L.src_gsz || L.stride != 2 * L.src_gsz + L.src_dsz;
        if (gaps) CK(cudaMemsetAsync(dst, 0, un * L.stride, s));
        CK(cudaMemcpy2DAsync(dst, L.stride, L.src_g + (size_t) x0 * L.src_gsz, L.src_gsz, L.src_gsz, un,
                             cudaMemcpyHostToDevice, s));
        CK(cudaMemcpy2DAsync(dst + L.L.up_off, L.stride, L.src_u + (size_t) x0 * L.src_gsz, L.src_gsz, L.src_gsz, un,
                             cudaMemcpyHostToDevice, s));
        CK(cudaMemcpy2DAsync(dst + L.L.down_off, L.stride, down_of(L, (size_t) x0), L.src_dsz, L.src_dsz, un,
                             cudaMemcpyHostToDevice, s));
    }

    /// Expert prefetch, GPU side: once layer li's router result is on its way to the host, guess layer li+1's experts from
    /// the residual stream (the guess also fills that layer's device slot table) and bring the guess to the host.
    void pf_predict(size_t li, int T) {
        const size_t tl = li + (size_t) pf_lead;   // the layer the guess is for
        if (pf_n <= 0 || T > kGemmT || T > hybrid_t || tl >= m->layers.size() || !lhy(li)) return;
        const Layer& NL = m->layers[tl];
        if (!lhy(tl) || NL.pf_base < 0) return;
        const int N = (int) m->g.n_embd, ne = (int) m->g.n_expert;
        int32_t* const ids_d = pf_ids_d[pfi(tl)];
        k_pf_logits<<<dim3((unsigned) ((ne + 7) / 8), (unsigned) T), 256, (size_t) N * 4, st>>>(x, NL.post_norm, NL.router, N, ne, m->eps, pf_logits);
        k_pf_select<<<1, 256, 0, st>>>(pf_logits, T, ne, std::max(1, std::min(pf_use, pf_n)), pf_n, NL.pf_base, ids_d,
                                       hy[tl].slot_of_d);
        CK(cudaMemcpyAsync(pf_ids_h, ids_d, (size_t) pf_n * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(pf_pred_ev, st));
        pf_target = (int) tl;
    }
    /// Expert prefetch, host side: layer li's router result is here, so the guess for layer li+1 is too.  Its experts
    /// start crossing PCIe from the pinned arena (no host work: the copies are asynchronous) while layer li's CPU part
    /// runs, and the host slot table learns them.
    /// STRATA_Q36_WARM=<KiB per matrix>: the guessed experts' first bytes are pulled into the shared cache (prefetcht2) while the
    /// GPU still runs the next layer's mixer, so the pool's first reads of them hit the cache.  No effect on the output.
    size_t warm_kib = 0;
    void warm_guessed(const Layer& NL, const int32_t* ids, int n) {
        if (warm_kib == 0) return;
        const size_t bytes = warm_kib << 10;
        for (int j = 0; j < n; ++j) {
            const int id = ids[j];
            if (id < 0 || id >= (int) m->g.n_expert) continue;
            const uint8_t* part[3];
            size_t size[3];
            if (NL.hblobs != nullptr) {
                part[0] = NL.hblobs + (size_t) id * NL.stride;
                part[1] = part[2] = nullptr;
                size[0] = std::min(bytes * 3, (size_t) NL.stride);
                size[1] = size[2] = 0;
            } else {
                part[0] = NL.src_g + (size_t) id * NL.src_gsz;
                part[1] = NL.src_u + (size_t) id * NL.src_gsz;
                part[2] = down_of(NL, (size_t) id);
                size[0] = std::min(bytes, NL.src_gsz);
                size[1] = std::min(bytes, NL.src_gsz);
                size[2] = std::min(bytes, NL.src_dsz);
            }
            for (int r = 0; r < 3; ++r)
                for (size_t o = 0; part[r] != nullptr && o < size[r]; o += 64) _mm_prefetch(reinterpret_cast<const char*>(part[r] + o), _MM_HINT_T2);
        }
    }
    void pf_issue(size_t li) {
        if (pf_n <= 0) return;
        if (li < pf_ready.size()) pf_ready[li] = 0;   // layer li's own guesses are used up (the caller noted them before)
        const size_t tl = li + (size_t) pf_lead;
        if (pf_target != (int) tl) return;
        pf_target = -1;
        while (cudaEventQuery(pf_pred_ev) == cudaErrorNotReady) {
        }
        const Layer& NL = m->layers[tl];
        Hy& NH = hy[tl];
        uint8_t* const base = NL.blobs;   // the shared ring (no resident slots) or the layer's own blobs past its resident slots
        CK(cudaEventRecord(pf_rows_ev, st));   // the copies must not start before the CPU rows queued on `st` have gone to the card
        CK(cudaStreamWaitEvent(pf_st, pf_rows_ev, 0));
        pf_issued[pfi(tl)].assign(pf_ids_h, pf_ids_h + pf_n);
        warm_guessed(NL, pf_ids_h, pf_n);
        for (int j = 0; j < pf_n; ++j) {
            const int id = pf_ids_h[j];
            if (id < 0 || id >= (int) m->g.n_expert) continue;
            upload_expert(NL, id, base + (size_t) (NL.pf_base + j) * NL.stride, pf_st);
            NH.slot_of[(size_t) id] = NL.pf_base + j;
        }
        CK(cudaEventRecord(pf_done[pfi(tl)], pf_st));
        if (tl >= pf_ready.size()) pf_ready.resize(m->layers.size() + 2, 0);
        pf_ready[tl] = 1;
    }

    /// Expert prefetch: the CPU part of layer li has ended and its rows are about to go to the card; is the copy engine still
    /// busy with this layer's own guesses (issued after the previous layer's rows)?  Then the rows queue behind them and the
    /// layer is late.  Every 64 layers the number of guesses follows: more than a sixteenth late lowers it, three calm
    /// stretches in a row raise it.
    void pf_observe(size_t li) {
        ++pf_seen;
        if (cudaEventQuery(pf_done[pfi(li)]) == cudaErrorNotReady) {
            ++pf_late;
            ++pf_late_total;
        }
        if (++pf_observed % 8192 == 0)
            std::fprintf(stderr, "strata-q36: expert prefetch so far: %lld of %lld entries from the ring (%.1f%%), %lld late layers, %d of %d guesses in use\n",
                         pf_hits, pf_entries, pf_entries ? 100.0 * (double) pf_hits / (double) pf_entries : 0.0, pf_late_total, pf_use, pf_n);
        if (pf_seen < 64) return;
        if (pf_late * 16 > pf_seen && pf_use > 1) {
            --pf_use;
            pf_calm = 0;
        } else if (pf_late == 0) {
            if (++pf_calm >= 3 && pf_use < pf_n) {
                ++pf_use;
                pf_calm = 0;
            }
        } else {
            pf_calm = 0;
        }
        pf_seen = pf_late = 0;
    }

    /// A streamed forward over the state indices `seq`: each layer's experts reach the staging buffers (two,
    /// double-buffered) in groups of `mmq_group`, the first two groups start copying now.
    void stream_begin(const std::vector<int>& seq) {
        stream_units.clear();
        const int ne = (int) m->g.n_expert, group = std::max(1, mmq_group), ne_gpu = ne - cpu_expert_count();
        for (int li : seq)
            for (int e0 = 0; e0 < ne_gpu; e0 += group) stream_units.push_back({li, e0, std::min(group, ne_gpu - e0)});
        stream_pos = 0;
        if (reader) {
            reader_units.clear();
            for (const StreamUnit& u : stream_units) {
                const Layer& L = layer_at(u.li);
                const size_t sz[3] = {L.src_gsz, L.src_gsz, L.src_dsz};
                const uint8_t* base[3] = {L.src_g, L.src_u, L.src_d};
                ExpertReader::Unit ru{};
                for (int r = 0; r < 3; ++r) {
                    ru.path[r] = reader->path_index(L.src_path[r]);
                    ru.off[r] = L.src_off[r] + (uint64_t) u.e0 * sz[r];
                    ru.bytes[r] = (size_t) u.n * sz[r];
                    ru.map[r] = base[r] + (size_t) u.e0 * sz[r];
                }
                reader_units.push_back(ru);
            }
            reader->begin(&reader_units);
        }
        for (int i = 0; i < kPrefetchUnits; ++i) prefetch_unit(i);
        for (int i = 0; i < 2 && i < (int) stream_units.size(); ++i) stream_kick(i);
    }
    /// Experts mapped: the kernel starts reading unit j's three tensor ranges now.
    void prefetch_unit(int j) const {
        if (j >= (int) stream_units.size()) return;
        const StreamUnit& u = stream_units[(size_t) j];
        const Layer& L = layer_at(u.li);
        if (L.hblobs != nullptr || reader) return;
        willneed(L.src_g + (size_t) u.e0 * L.src_gsz, (size_t) u.n * L.src_gsz);
        willneed(L.src_u + (size_t) u.e0 * L.src_gsz, (size_t) u.n * L.src_gsz);
        willneed(down_of(L, (size_t) u.e0), (size_t) u.n * L.src_dsz);
    }
    void stream_kick(int i) {   // the i-th unit of the sequence into staging buffer i % 2, after its last reader
        prefetch_unit(i + kPrefetchUnits);
        const int b = i % 2;
        const StreamUnit& u = stream_units[(size_t) i];
        const Layer& L = layer_at(u.li);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        const Hy& H = hy[(size_t) u.li];
        const int x_end = u.e0 + u.n;
        if (reader) {   // the group is already in a pinned buffer (the slots' experts are the same bytes)
            const uint8_t* data[3];
            reader->wait(i, data);
            const size_t sz[3] = {L.src_gsz, L.src_gsz, L.src_dsz};
            const size_t at[3] = {0, L.L.up_off, L.L.down_off};
            if (L.L.up_off != L.src_gsz || L.L.down_off != 2 * L.src_gsz || L.stride != 2 * L.src_gsz + L.src_dsz)
                CK(cudaMemsetAsync(stage[b], 0, (size_t) u.n * L.stride, cst));
            for (int r = 0; r < 3; ++r)
                CK(cudaMemcpy2DAsync(stage[b] + at[r], L.stride, data[r], sz[r], sz[r], (size_t) u.n, cudaMemcpyHostToDevice, cst));
            CK(cudaEventRecord(ev_h2d[i % ExpertReader::kSlots], cst));
            reader->consumed(i, ev_h2d[i % ExpertReader::kSlots]);
        } else
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each
        for (int x = u.e0; x < x_end;) {
            const bool dev = H.slot_of[(size_t) x] >= 0;
            int y = x + 1;
            if (dev)   // consecutive slots holding consecutive experts
                while (y < x_end && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
            else
                while (y < x_end && H.slot_of[(size_t) y] < 0) ++y;
            uint8_t* dst = stage[b] + (size_t) (x - u.e0) * L.stride;
            if (dev)
                CK(cudaMemcpyAsync(dst, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride, (size_t) (y - x) * L.stride,
                                   cudaMemcpyDeviceToDevice, cst));
            else
                upload_run(L, x, y - x, dst, cst);
            x = y;
        }
        CK(cudaMemsetAsync(stage[b] + (size_t) u.n * L.stride, 0, kMmqTail, cst));   // what MMQ over-reads past the last expert
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li, int e0) {
        if (stream_pos >= (int) stream_units.size() || stream_units[(size_t) stream_pos].li != li ||
            stream_units[(size_t) stream_pos].e0 != e0) {
            std::fprintf(stderr, "strata-q36: the expert stream is out of step (layer %d, expert %d)\n", li, e0);
            std::exit(1);
        }
        const int b = stream_pos % 2;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % 2;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + 2 < (int) stream_units.size()) stream_kick(stream_pos + 2);
        ++stream_pos;
    }

    /// Whether layer li's CPU-path activations are quantized on the device (ov.quant, and the layer's format is one the
    /// device quantizer reproduces bit for bit: the probe at placement checked it).
    bool dev_quant(size_t li) const { return ov.quant && li < hy_dev_quant.size() && hy_dev_quant[li] != 0; }

    /// Strict mode: the grouped entries of the experts in VRAM slots with the CPU kernels' arithmetic. The tokens' Q8_K
    /// activations and the entries' Q8_K hidden rows come from the device quantizer, whose bytes are the host quantizer's
    /// (setup_strict probed both); the entries' hidden rows and their Q8_K image use the expert scratch.
    void expert_grouped_strict(const Layer& L, size_t li, int T) {
#if defined(STRATA_Q36_CPU_POOL)
        const auto& g = m->g;
        const int N = (int) g.n_embd, FF = (int) g.n_ff;
        const int64_t n_ent = (int64_t) T * m->top_k, cap_groups = std::min<int64_t>(n_ent, g.n_expert);
        const Hy& H = hy[li];
        constexpr size_t kActStride = strata::kernels::cpu::kNativeActBytes;
        if (!dev_quant(li)) q36act::launch(H.fmt.gu_act, h, d_acts, N, T, kActStride, st);   // dev_quant: moe_hybrid_gpu wrote them
        float* const hidden = static_cast<float*>(escr);
        uint8_t* const hq = static_cast<uint8_t*>(escr) + (((size_t) n_ent * (size_t) FF * sizeof(float) + 255) & ~(size_t) 255);
        const size_t hq_stride = K::native_expert_strict_hq_stride(FF);
        K::native_expert_strict_gu(L.L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, d_acts, kActStride, layer_odd4(L), hidden, st);
        q36act::launch(H.fmt.d_act, hidden, hq, FF, (int) n_ent, hq_stride, st);
        CK(cudaGetLastError());
        K::native_expert_strict_down(L.L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, hq, hq_stride, eparts, st);
#else
        (void) L;
        (void) li;
        (void) T;
#endif
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
#if defined(STRATA_Q36_CPU_POOL)
        if (dev_quant(li)) {
            const Hy& H = hy[li];
            q36act::launch(H.fmt.gu_act, h, d_acts, N, T, strata::kernels::cpu::kNativeActBytes, st);
            CK(cudaGetLastError());
            const size_t bytes = (size_t) (T - 1) * strata::kernels::cpu::kNativeActBytes + H.fmt.act_bytes;
            CK(cudaMemcpyAsync(h_acts, d_acts, bytes, cudaMemcpyDeviceToHost, st));
            if (ov.verify || igpu) CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
        } else
#endif
        CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(ev_route, st));
        if (!win_no_prefetch) pf_predict(li, T);   // after the router result is on its way: the guess runs while the CPU pool works, not before the router
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        const bool pf_here = !win_no_prefetch && pf_is_ready(li);   // this layer's guessed experts are in the ring (or on their way)
        if (pf_here) CK(cudaStreamWaitEvent(st, pf_done[pfi(li)], 0));
        if (strict_on_gpu(li)) expert_grouped_strict(L, li, T);
        else K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                      std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        if (pf_here) k_pf_clear<<<1, 32, 0, st>>>(hy[li].slot_of_d, pf_ids_d[pfi(li)], pf_n, L.pf_base);   // the guesses' slots -1 again
    }
#if defined(STRATA_Q36_CPU_POOL)
    static void cpu_relax() {
#if defined(__x86_64__)
        asm volatile("pause" ::: "memory");
#endif
    }

    /// The CPU pool's jobs for the entries of a layer's batch that have no slot: up to MAXT tokens per expert.  `miss`
    /// gets each entry's flag.  `effects` off: no routing counts and no row ids are recorded (the verify run).
    int build_jobs_classic(size_t li, int T, bool gpu_act, std::vector<strata::kernels::cpu::ExpertJobMulti>& out_jobs,
                           std::vector<strata::kernels::cpu::NativeFmt>& out_fmt, int32_t* miss, bool effects,
                           std::vector<strata::kernels::igpu::Entry>* divert) {
        namespace C = strata::kernels::cpu;
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        const uint8_t* act_base = gpu_act ? h_acts : acts;
        out_jobs.clear();
        out_fmt.clear();
        out_fmt.reserve((size_t) n_ent);
        std::vector<char> quantized((size_t) T, 0);
        int n_miss = 0;
        std::map<int, size_t> open;   // expert -> its job with room
        const bool defer = effects && rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            if (win_row0 > 0) row_ids[li].insert(row_ids[li].end(), h_ids, h_ids + n_ent);   // after the first window's rows
            else row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (effects && !(rows_deferred && li < m->layers.size())) H.score[(size_t) x] += 1.0;
            miss[e] = H.slot_of[(size_t) x] < 0;
            if (!miss[e]) continue;
            ++n_miss;
            if (igpu && divert->size() < igpu_cap && igpu->owns(li, x)) {
                divert->push_back({h_h + (size_t) (e / Kp) * N, x, cpu_out + (size_t) e * N});
                continue;
            }
            const int t = e / Kp;
            if (!gpu_act && !quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(x);
            if (it == open.end() || out_jobs[it->second].nt == C::MAXT) {
                C::ExpertJobMulti j;
                if (L.hblobs != nullptr) {
                    j.blob = L.hblobs + (size_t) x * L.stride;
                } else {   // the GGUF in place: the gate rows are the blob, up and down at their distance in the mapping
                    const uint8_t* gate = L.rp_g != nullptr ? L.rp_g + (size_t) x * L.rp_gsz : L.src_g + (size_t) x * L.src_gsz;
                    const uint8_t* up = L.rp_g != nullptr ? L.rp_u + (size_t) x * L.rp_gsz : L.src_u + (size_t) x * L.src_gsz;
                    C::NativeFmt& f = out_fmt.emplace_back(H.fmt);
                    f.up_off = (size_t) ((uintptr_t) up - (uintptr_t) gate);   // modular: the
                    f.down_off = (size_t) ((uintptr_t) down_of(L, (size_t) x) - (uintptr_t) gate); // file's tensor order does not matter
                    if (L.rp_g != nullptr) { f.gu_odd4 = true; f.gu_row = L.rp_gsz / (size_t) f.n_ff; }
                    j.blob = gate;
                    j.fmt = &f;
                }
                out_jobs.push_back(j);
                it = open.insert_or_assign(x, out_jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = out_jobs[it->second];
            j.nact[j.nt] = act_base + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = cpu_out + (size_t) e * N;
            ++j.nt;
        }
        return n_miss;
    }

    /// build_jobs_classic with its per-call containers kept between calls: the expert -> job table is an array, the
    /// activation flags and the job vectors are reused.  The same jobs in the same order.
    int build_jobs_glue(size_t li, int T, bool gpu_act, int32_t* miss) {
        namespace C = strata::kernels::cpu;
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        const uint8_t* act_base = gpu_act ? h_acts : acts;
        if (job_open.size() < H.slot_of.size()) job_open.assign(H.slot_of.size(), -1);
        if (tok_quant.size() < (size_t) T) tok_quant.resize((size_t) T);
        std::fill(tok_quant.begin(), tok_quant.begin() + T, 0);
        jobs.clear();
        job_fmt.clear();
        job_fmt.reserve((size_t) n_ent);
        int n_miss = 0;
        const bool defer = rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            if (win_row0 > 0) row_ids[li].insert(row_ids[li].end(), h_ids, h_ids + n_ent);   // after the first window's rows
            else row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (!defer) H.score[(size_t) x] += 1.0;
            miss[e] = H.slot_of[(size_t) x] < 0;
            if (!miss[e]) continue;
            ++n_miss;
            if (igpu && igpu_entries.size() < igpu_cap && igpu->owns(li, x)) {
                igpu_entries.push_back({h_h + (size_t) (e / Kp) * N, x, cpu_out + (size_t) e * N});
                continue;
            }
            const int t = e / Kp;
            if (!gpu_act && !tok_quant[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                tok_quant[(size_t) t] = 1;
            }
            int at = job_open[(size_t) x];
            if (at < 0 || jobs[(size_t) at].nt == C::MAXT) {
                C::ExpertJobMulti j;
                if (L.hblobs != nullptr) {
                    j.blob = L.hblobs + (size_t) x * L.stride;
                } else {
                    const uint8_t* gate = L.rp_g != nullptr ? L.rp_g + (size_t) x * L.rp_gsz : L.src_g + (size_t) x * L.src_gsz;
                    const uint8_t* up = L.rp_g != nullptr ? L.rp_u + (size_t) x * L.rp_gsz : L.src_u + (size_t) x * L.src_gsz;
                    C::NativeFmt& f = job_fmt.emplace_back(H.fmt);
                    f.up_off = (size_t) ((uintptr_t) up - (uintptr_t) gate);
                    f.down_off = (size_t) ((uintptr_t) down_of(L, (size_t) x) - (uintptr_t) gate);
                    if (L.rp_g != nullptr) { f.gu_odd4 = true; f.gu_row = L.rp_gsz / (size_t) f.n_ff; }
                    j.blob = gate;
                    j.fmt = &f;
                }
                jobs.push_back(j);
                at = (int) jobs.size() - 1;
                job_open[(size_t) x] = at;
            }
            C::ExpertJobMulti& j = jobs[(size_t) at];
            j.nact[j.nt] = act_base + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = cpu_out + (size_t) e * N;
            ++j.nt;
        }
        for (int e = 0; e < n_ent; ++e) job_open[(size_t) h_ids[e]] = -1;
        return n_miss;
    }

    /// STRATA_Q36_VERIFY_OVERLAP: the job list and the miss flags of the glue builder against the classic builder's, and
    /// the device-quantized activations against the host quantizer's.
    void verify_cpu_path(size_t li, int T, bool gpu_act, const int32_t* miss) {
        namespace C = strata::kernels::cpu;
        const int N = (int) m->g.n_embd, n_ent = T * (int) m->top_k;
        Hy& H = hy[li];
        const char* bad = nullptr;
        if (ov.glue) {
            std::vector<C::ExpertJobMulti> vj;
            std::vector<C::NativeFmt> vf;
            std::vector<int32_t> vm((size_t) n_ent);
            std::vector<strata::kernels::igpu::Entry> vd;
            build_jobs_classic(li, T, gpu_act, vj, vf, vm.data(), false, &vd);
            if (vj.size() != jobs.size()) bad = "job count";
            for (size_t i = 0; bad == nullptr && i < vj.size(); ++i) {
                const C::ExpertJobMulti &a = vj[i], &b = jobs[i];
                if (a.blob != b.blob || a.nt != b.nt) bad = "job blob or token count";
                for (int k = 0; bad == nullptr && k < a.nt; ++k)
                    if (a.nact[k] != b.nact[k] || a.out[k] != b.out[k]) bad = "job activation or output row";
                if (bad == nullptr && (a.fmt == nullptr) != (b.fmt == nullptr)) bad = "job layout";
                if (bad == nullptr && a.fmt != nullptr && (a.fmt->up_off != b.fmt->up_off || a.fmt->down_off != b.fmt->down_off))
                    bad = "job layout offsets";
            }
            for (int e = 0; bad == nullptr && e < n_ent; ++e)
                if ((vm[(size_t) e] != 0) != (miss[e] != 0)) bad = "miss flags";
            ++ov_v_calls;
            if (bad != nullptr) {
                ++ov_v_bad;
                std::fprintf(stderr, "strata-q36 VERIFY_OVERLAP glue: layer %zu T %d: %s differ\n", li, T, bad);
            }
        }
        if (gpu_act) {
            ov_ref_act.resize(C::kNativeActBytes);
            for (int t = 0; t < T; ++t) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, ov_ref_act.data());
                ++ov_v_calls;
                if (!q36act::same_row(H.fmt.gu_act, N, ov_ref_act.data(), h_acts + (size_t) t * C::kNativeActBytes)) {
                    ++ov_v_bad;
                    std::fprintf(stderr, "strata-q36 VERIFY_OVERLAP quant: layer %zu row %d: device bytes differ from the host's\n", li, t);
                }
            }
        }
    }

    /// Whether the device quantizer writes the host quantizer's bytes for this layer's format (a few rows of mixed
    /// magnitude, once at placement): a build whose host quantizer differs keeps the host path.
    /// `hidden`: the down activation (n_ff values in d_act, native_quant_h) instead of the gate/up one.
    bool probe_dev_quant(const strata::kernels::cpu::NativeFmt& f, bool hidden = false) {
        namespace C = strata::kernels::cpu;
        const int64_t n = hidden ? f.n_ff : f.n_embd;
        const int act_type = hidden ? f.d_act : f.gu_act;
        const size_t act_bytes = hidden ? f.h_bytes : f.act_bytes;
        if ((hidden ? f.had_d : f.had_gu) || act_bytes > C::kNativeActBytes || !q36act::supported(act_type, n)) return false;
        constexpr int kRows = 4;
        constexpr size_t kBytes = C::kNativeActBytes;
        std::vector<float> x((size_t) kRows * (size_t) n);
        uint32_t seed = 0x9e3779b9u;
        for (size_t i = 0; i < x.size(); ++i) {
            seed = seed * 1664525u + 1013904223u;
            const float v = (float) (seed >> 8) / 16777216.f - 0.5f;
            const size_t row = i / (size_t) n;
            x[i] = row == 0 ? v : row == 1 ? v * 1e-3f : row == 2 ? v * 300.f : ((i / 256) % 2 ? 0.f : v);
        }
        float* dx = nullptr;
        uint8_t* dd = nullptr;
        CK(cudaMalloc(&dx, x.size() * 4));
        CK(cudaMalloc(&dd, kRows * kBytes));
        CK(cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, st));
        q36act::launch(act_type, dx, dd, n, kRows, kBytes, st);
        CK(cudaGetLastError());
        std::vector<uint8_t> dev(kRows * kBytes), host(kBytes);
        CK(cudaMemcpyAsync(dev.data(), dd, dev.size(), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(dx));
        CK(cudaFree(dd));
        bool same = true;
        for (int r = 0; r < kRows; ++r) {
            if (hidden) C::native_quant_h(f, x.data() + (size_t) r * (size_t) n, host.data());
            else C::native_quant_act(f, x.data() + (size_t) r * (size_t) n, host.data());
            same = same && q36act::same_row(act_type, n, host.data(), dev.data() + (size_t) r * kBytes);
        }
        return same;
    }
#endif
    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T) {
#if defined(STRATA_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        const auto tw = Clock::now();
        if (ov.stats) {
            ++ov_layers;
            if (cudaEventQuery(ev_route) == cudaSuccess) ++ov_route_ready;
        }
        while (cudaEventQuery(ev_route) == cudaErrorNotReady) {
            if (ov.glue) cpu_relax();
        }
        const auto t0 = Clock::now();
        hy_wait_ms += std::chrono::duration<double, std::milli>(t0 - tw).count();
        if (route_trace) {   // STRATA_ROUTE_TRACE=file: per call one byte of layer, two of rows (uint16), then rows x top-k expert ids (uint16)
            const uint8_t head[3] = {(uint8_t) li, (uint8_t) (T & 0xff), (uint8_t) ((T >> 8) & 0xff)};
            std::fwrite(head, 1, 3, route_trace);
            for (int e = 0; e < n_ent; ++e) { const uint16_t id = (uint16_t) h_ids[e]; std::fwrite(&id, 2, 1, route_trace); }
        }
        const bool pf_mine = !win_no_prefetch && pf_is_ready(li);   // this layer's guessed experts are in the ring: their entries are not the CPU's
        const bool gpu_act = dev_quant(li);
        // the merge flags of the glue path travel with the rows: one upload
        int32_t* const miss = ov.glue ? reinterpret_cast<int32_t*>(cpu_out + (size_t) n_ent * N) : h_miss;
        igpu_entries.clear();
        int n_miss;
        if (ov.glue) n_miss = build_jobs_glue(li, T, gpu_act, miss);
        else n_miss = build_jobs_classic(li, T, gpu_act, jobs, job_fmt, miss, true, &igpu_entries);
        if (pf_mine) {   // the guesses served their layer: count the hits, then their slots are -1 again
            for (int e = 0; e < n_ent; ++e)
                if (H.slot_of[(size_t) h_ids[e]] >= L.pf_base) ++pf_hits;
            pf_entries += n_ent;
            for (const int id : pf_issued[pfi(li)])
                if (id >= 0) H.slot_of[(size_t) id] = -1;
        }
        if (ov.verify && (ov.glue || gpu_act)) verify_cpu_path(li, T, gpu_act, miss);
        const int diverted = (int) igpu_entries.size();
        hy_cpu += n_miss - diverted;
        hy_igpu += diverted;
        hy_gpu += n_ent - n_miss;
        if (n_miss == 0) {   // every entry is the GPU's: nothing to upload, the next layer's guess can start at once
            if (!win_no_prefetch) pf_issue(li);
            return;
        }
        if (igpu) igpu->submit(li, igpu_entries.data(), (int) igpu_entries.size());
        if (L.hblobs == nullptr && L.rp_g == nullptr)
            for (const C::ExpertJobMulti& j : jobs) {   // the experts' three ranges, read in parallel while the pool starts
                const size_t x = (size_t) (j.blob - L.src_g) / L.src_gsz;
                willneed(L.src_g + x * L.src_gsz, L.src_gsz);
                willneed(L.src_u + x * L.src_gsz, L.src_gsz);
                willneed(L.src_d + x * L.src_dsz, L.src_dsz);
            }
        if (ov.stats) {
            hy_prep_ms += ms_since(t0);
            hy_jobs += (long long) jobs.size();
        }
        if (!jobs.empty()) pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        if (pf_mine) pf_observe(li);
        if (igpu) igpu->wait();
        const auto te = ov.stats ? Clock::now() : t0;
        if (ov.glue) {
            CK(cudaMemcpyAsync(ecpu, cpu_out, ((size_t) n_ent * N + (size_t) n_ent) * 4, cudaMemcpyHostToDevice, st));
            k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, reinterpret_cast<const int32_t*>(ecpu + (size_t) n_ent * N), N);
        } else {
            CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
            k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
        }
        if (!win_no_prefetch) pf_issue(li);   // only now: the copy engine must be free when the CPU rows above go to the card, they are on the critical path
        if (ov.stats) ov_enq_ms += ms_since(te);
#else
        (void) li;
        (void) T;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    size_t rebal_start = 0;
    void rebalance(int max_swaps) {
        static const bool off = std::getenv("STRATA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming || (strict && !strict_gpu)) return;
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        static const char* swaps_env = std::getenv("STRATA_Q36_REBAL_SWAPS");
        const int swaps_cap = swaps_env ? std::atoi(swaps_env) : (m->q4 ? kQ4RebalanceSwaps : 0);   // the periodic rebalance only; the after-prompt budget keeps its own value
        if (swaps_cap > 0 && max_swaps == kPeriodicSwaps) left = swaps_cap;
        const size_t first_layer = rebal_start;
        for (size_t step = 0; step < hy.size() && left > 0; ++step) {
            const size_t li = (first_layer + step) % hy.size();
            rebal_start = (li + 1) % hy.size();   // the next call starts after the last layer served: late layers are not starved
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = L.n_slots;
            if (S <= 0 || S >= ne) continue;
            if (strict && !strict_on_gpu(li)) continue;   // the layer keeps every expert on the CPU
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top S, lowest score first: the slots to give away
            std::vector<int> victims;
            for (int s = 0; s < S; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < S && left > 0; ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int y = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) y] >= H.score[(size_t) x]) { vi = victims.size(); break; }
                    // y must not be in the top S itself
                    ++vi;
                    H.slot_of[(size_t) y] = -1;
                    H.slot_of[(size_t) x] = s;
                    H.exp_in_slot[(size_t) s] = x;
                    upload_expert(L, x, L.blobs + (size_t) s * L.stride, st);
                    --left;
                    ++hy_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            for (double& v : H.score) v *= 0.5;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
    }

    void shrink_att(size_t floats) {
        CK(cudaDeviceSynchronize());
        if (lend) {
            kAttScoreFloats = floats;
            lent_replace(att_s, kAttScoreFloats / m->g.n_head_kv * sizeof(float));
            lent_replace(att_p16, kAttScoreFloats / m->g.n_head_kv * sizeof(__half));
        } else {
            CK(cudaFree(att_s));
            CK(cudaFree(att_p16));
            kAttScoreFloats = floats;
            att_s = dalloc(kAttScoreFloats / m->g.n_head_kv);
            att_p16 = dalloc_t<__half>(kAttScoreFloats / m->g.n_head_kv);
        }
        CK(cudaDeviceSynchronize());
    }
    void reset_graphs() {
        for (GSet& gset : gsets) {
            for (cudaGraphExec_t* g : {&gset.g1, &gset.gm1})
                if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
            for (auto& g : gset.gv)
                if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        }
        for (auto& kv : row_graphs)
            if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        row_graphs.clear();
    }

    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) { body(); return; }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(gx, st));
    }

    // ---- pictures (--vision).  A request with pictures hands the engine its rows (the encoder's, in prompt order), the
    // cell -> row map of its <|image_pad|> cells and the M-RoPE table of its prompt cells; the cells below the prompt
    // length take their rotary positions from the table, the text after it continues at cell + delta (what the pictures
    // did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    bool img_active = false;
    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row, const std::vector<int32_t>& mrope,
                    int64_t n_prompt, int32_t delta) {
        const size_t need = rows.size();
        if (need > img_cap) {
            CK(cudaDeviceSynchronize());
            if (d_img) CK(cudaFree(d_img));
            CK(cudaMalloc((void**) &d_img, need * 4));
            img_cap = need;
        }
        CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
        img_map = cell_row;
        img_prompt_cells = n_prompt;
        img_active = true;
        set_delta(delta);
    }
    void clear_images() {
        img_map.clear();
        img_active = false;
        img_prompt_cells = 0;
        mtab_now = nullptr;
        map_on = false;
        set_delta(0);
    }
    /// A forward over the cells [c0, c0 + T): the picture rows of its cells, and the table when it is a prompt's.
    void chunk_pictures(int64_t c0, int T) {
        mtab_now = nullptr;
        map_on = false;
        if (!img_active) return;
        if (c0 < img_prompt_cells) mtab_now = d_mtab;
        bool any = false;
        for (int j = 0; j < T; ++j) {
            const int64_t c = c0 + j;
            const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
            h_map[j] = v;
            any = any || v >= 0;
        }
        if (any) {
            CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            map_on = true;
        }
    }

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done) runs
    /// after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk_) {
        const int N = (int) m->g.n_embd;
        join_commit();
        kv_ensure(pos + n + 8);
        auto on_chunk = [&](int64_t done) -> bool {   // a callback returning void never cancels
            if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                on_chunk_(done);
                return true;
            } else {
                return on_chunk_(done);
            }
        };
        if (n == 1) {
            OvMark step_mark;
            if (ov.stats) step_mark = ov_mark();
            CK(cudaStreamSynchronize(st));   // the pinned staging is free again
            if (q4) q4_ple_fill(toks, 1);
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, 1);
            rows_deferred = true;
            // a prompt cell of a picture request (its rotary position is in the table, its row a picture's) runs eagerly
            if (mtab_now || map_on) forward(1, pos, 1, false, false);
            else graph_run(gs().g1, [&] { forward(1, pos, 1, use_graph, false); });
            mtab_now = nullptr;
            map_on = false;
            rows_deferred = false;
            CK(cudaMemcpyAsync(hlast, hseed(), sw() * 4, cudaMemcpyDeviceToDevice, st));
            if (q4) q4_ple_commit(toks, 1);
            pos += 1;
            after_rows(1);
            if (ov.stats) ov_report("decode", step_mark);
            on_chunk(1);
            return 1;
        }
        struct LendGuard {
            Engine* e;
            ~LendGuard() { if (e->lend) e->lend_map(false); }
        } lend_guard{this};
        if (lend) lend_map(true);
        for (int64_t i = 0; i < n; i += tmax) {
            const int T = (int) std::min<int64_t>(tmax, n - i);
            CK(cudaStreamSynchronize(st));
            if (q4) q4_ple_fill(toks + i, T);
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_pictures(pos, T);
            forward(T, pos, i + T == n ? 1 : 0, false, false);
            if (q4) q4_ple_commit(toks + i, T);
            if (m->has_mtp && mtp_d > 0) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(mtp_seed(), hlast, sw() * 4, cudaMemcpyDeviceToDevice, st));
                if (T > 1)
                    CK(cudaMemcpyAsync(mtp_seed() + sw(), hseed(), (size_t) (T - 1) * sw() * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(T, pos, mtp_seed(), false, false);
            }
            CK(cudaMemcpyAsync(hlast, hseed() + (size_t) (T - 1) * sw(), sw() * 4, cudaMemcpyDeviceToDevice, st));
            pos += T;
            CK(cudaStreamSynchronize(st));
            mtab_now = nullptr;
            map_on = false;
            if (!on_chunk(i + T)) {
                if (m->hybrid) rebalance(hybrid_swaps_after_prompt);
                return i + T;
            }
        }
        if (m->hybrid) rebalance(hybrid_swaps_after_prompt);
        return n;
    }

    // ---- batch rows: one decode window for the next token of several sessions
    struct Row { int slot; int32_t tok; };
    long long win_count = 0;
    std::map<int, cudaGraphExec_t> row_graphs;   // by (rows, groups, kind): graphs of the batch windows
    /// A slot's rows of one window: `n` consecutive cells from the session's position (1: the next token; 2: also an MTP
    /// proposal the window verifies).
    struct Group { int slot; int n; int32_t tok[2]; };
    int32_t rows_pick[kVerify] = {};
    int rows_G_last = 0;   // groups of the window run last (commit_rows takes their keep counts)

    void run_graph_key(int key, const std::function<void()>& body) {
        if (!use_graph) { body(); return; }
        graph_run(row_graphs[key], body);
    }

    void win_load(const WinView& w) {
        x = w.x; h = w.h; eparts = w.eparts; sy = w.sy; sgate = w.sgate; logits_r = w.logits_r; ewts = w.ewts;
        hmain = w.hmain; logits = w.logits; cpu_out = w.cpu_out; h_h = w.h_h;
        ids = w.ids; pick = w.pick; tok = w.tok; d_rcell = w.d_rcell; d_rslot = w.d_rslot; d_rdelta = w.d_rdelta;
        d_gslot = w.d_gslot; d_grow0 = w.d_grow0; d_gcnt = w.d_gcnt; h_ids = w.h_ids; h_miss = w.h_miss;
        ev_route = w.ev_route;
        rows_G = w.rows_G;
        win_row0 = w.row0;
        win_no_prefetch = w.no_prefetch;
    }
    /// The engine's own buffers as the first window's view (`groups` groups, rows from row 0).
    WinView win_first(int groups) const {
        return {x, h, eparts, sy, sgate, logits_r, ewts, hmain, logits, cpu_out, h_h,
                ids, pick, tok, d_rcell, d_rslot, d_rdelta, d_gslot, d_grow0, d_gcnt, h_ids, h_miss,
                ev_route, groups, 0, false};
    }
    /// The second window's view: the same buffers from row `row0` on, its own row tables and routing event.
    WinView win_second(const WinView& a, int row0, int groups) {
        const size_t N = (size_t) m->g.n_embd, Kp = (size_t) m->top_k, V = (size_t) m->g.n_vocab, R = (size_t) row0;
        const size_t ne1 = (size_t) m->g.n_expert + 1;
        if (tok_w2 == nullptr) {
            tok_w2 = dalloc_t<int32_t>(kVerify);
            d_rcell_w2 = dalloc_t<int32_t>(kVerify);
            d_rslot_w2 = dalloc_t<int32_t>(kVerify);
            d_rdelta_w2 = dalloc_t<int32_t>(kVerify);
            d_gslot_w2 = dalloc_t<int32_t>(kVerify);
            d_grow0_w2 = dalloc_t<int32_t>(kVerify);
            d_gcnt_w2 = dalloc_t<int32_t>(kVerify);
            CK(cudaHostAlloc((void**) &hrow_w2, 128 * sizeof(int32_t), cudaHostAllocDefault));
            CK(cudaEventCreateWithFlags(&ev_route_w2, cudaEventDisableTiming));
        }
        return {a.x + R * N, a.h + R * N, a.eparts + R * Kp * N, a.sy + R * N, a.sgate + R, a.logits_r + R * ne1, a.ewts + R * Kp,
                a.hmain + R * N, a.logits + R * V, a.cpu_out + R * Kp * N, a.h_h + R * N,
                a.ids + R * Kp, a.pick + R, tok_w2, d_rcell_w2, d_rslot_w2, d_rdelta_w2, d_gslot_w2, d_grow0_w2, d_gcnt_w2,
                a.h_ids + R * Kp, a.h_miss + R * Kp, ev_route_w2, groups, row0, true};
    }
    /// Whether a window of G groups and T rows can run as two interleaved windows: every main layer takes the hybrid rows path,
    /// nothing is captured in a graph, and the CPU rows and their merge flags travel apart (not the overlap glue layout).
    bool can_interleave(int G, int T) const {
        return interleave && G >= 2 && T <= kVerify && m->hybrid && main_hybrid && !use_graph && T <= hybrid_t && T <= kGemmT &&
               !ov.any() && !ov.verify && !igpu && !verify_k;
    }
    /// forward() for two windows at once, layer by layer. Window a holds rows [0, TA) of the buffers, window b the TB rows after
    /// them. The queue order keeps each window's layer_back next to its layer_front of the following layer (the quantized input
    /// that moe_end leaves in xq is read before the other window writes xq), and gives the GPU the other window's layer_front
    /// to run while the host computes a window's experts:
    ///   back(a, l) [CPU: a's experts | GPU: front(b, l)], front(a, l + 1), back(b, l) [CPU: b's experts | GPU: a's merge and front(a, l + 1)], front(b, l + 1)
    void forward_pair(const WinView& a, const WinView& b, int TA, int TB, int64_t p0, bool verify) {
        const int N = (int) m->g.n_embd;
        const size_t n_layers = m->layers.size();
        LayerTail tail_a, tail_b;
        const auto embed = [&](const WinView& w, int T) {
            win_load(w);
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
            k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);
        };
        const auto front = [&](const WinView& w, int T, size_t l, LayerTail& tail) {
            win_load(w);
            tail = layer_front(m->layers[l], l, T, p0, pos0, false, verify);
        };
        const auto back = [&](const WinView& w, int T, size_t l, const LayerTail& tail) {
            win_load(w);
            const bool last = l + 1 == n_layers;
            layer_back(l, T, tail, last ? m->out_norm : m->layers[l + 1].attn_norm, last ? hmain : h);
        };
        embed(a, TA);
        front(a, TA, 0, tail_a);
        embed(b, TB);
        front(b, TB, 0, tail_b);
        for (size_t l = 0; l < n_layers; ++l) {
            back(a, TA, l, tail_a);
            if (l + 1 < n_layers) front(a, TA, l + 1, tail_a);
            back(b, TB, l, tail_b);
            if (l + 1 < n_layers) front(b, TB, l + 1, tail_b);
        }
        win_load(a);
        head_rows(hmain, TA + TB, logits, pick);   // b's rows follow a's in hmain, logits and pick
        if (interleaved_windows++ == 0)
            std::fprintf(stderr, "strata-q36: interleaved batch windows: two windows alternate layer by layer (the first one of %d and %d rows)\n", TA, TB);
    }

    /// One window over the groups' rows.  `verify`: a verify window - the GDN state is read, not written (commit_rows writes
    /// it for the kept rows) and the sessions' positions stay.  The greedy picks end up in rows_pick (one per row), every
    /// row's logits in `logits`.  Without verify the sessions' positions advance by their rows.
    void run_rows(const Group* gr, int G, bool verify) {
        join_commit();
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));   // the pinned staging is free again
        int64_t pmax = 0;
        int T = 0;
        for (int g = 0; g < G; ++g) {
            const Sess& ss = sess[(size_t) gr[g].slot];
            hrow[40 + g] = gr[g].slot;
            hrow[48 + g] = T;
            hrow[56 + g] = gr[g].n;
            for (int j = 0; j < gr[g].n; ++j) {
                hrow[T] = gr[g].tok[j];
                hrow[8 + T] = (int32_t) (ss.pos + j);
                hrow[16 + T] = gr[g].slot;
                hrow[24 + T] = ss.rdelta;
                ++T;
            }
            pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
        }
        CK(cudaMemcpyAsync(tok, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = G;
        rows_deferred = true;
        if (can_interleave(G, T)) {
            // the first half of the groups is window a (the tables above already hold its rows first), the rest window b with
            // its own tables: the same rows, numbered from its first row
            const int GA = (G + 1) / 2, GB = G - GA;
            const int TA = hrow[48 + GA], TB = T - TA;
            const WinView a = win_first(GA);
            const WinView b = win_second(a, TA, GB);
            for (int r = 0; r < TB; ++r) {
                hrow_w2[r] = hrow[TA + r];
                hrow_w2[8 + r] = hrow[8 + TA + r];
                hrow_w2[16 + r] = hrow[16 + TA + r];
                hrow_w2[24 + r] = hrow[24 + TA + r];
            }
            for (int g = 0; g < GB; ++g) {
                hrow_w2[40 + g] = hrow[40 + GA + g];
                hrow_w2[48 + g] = hrow[48 + GA + g] - TA;
                hrow_w2[56 + g] = hrow[56 + GA + g];
            }
            CK(cudaMemcpyAsync(b.tok, hrow_w2, (size_t) TB * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(b.d_rcell, hrow_w2 + 8, (size_t) TB * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(b.d_rslot, hrow_w2 + 16, (size_t) TB * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(b.d_rdelta, hrow_w2 + 24, (size_t) TB * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(b.d_gslot, hrow_w2 + 40, (size_t) GB * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(b.d_grow0, hrow_w2 + 48, (size_t) GB * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(b.d_gcnt, hrow_w2 + 56, (size_t) GB * 4, cudaMemcpyHostToDevice, st));
            forward_pair(a, b, TA, TB, pmax, verify);
            rows_G = G;   // (forward_pair left window a's view loaded: the engine's own buffers; the groups are all of them again)
        } else {
            run_graph_key((verify ? 1000 : 0) + G * 10 + (T - G), [&] { forward(T, pmax, T, use_graph, verify); });
        }
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) rows_pick[r] = hrow[32 + r];
        if (!verify)
            for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
        pos = sess[(size_t) cur].pos;
        rows_G_last = G;
        if (m->hybrid) {
            count_rows(T);
            if (++win_count % kRebalanceEvery == 0) rebalance(kPeriodicSwaps);
        }
    }
    /// One window for the next token of each of the rows' sessions (no proposals): the greedy picks in rows_pick.
    void step_rows(const Row* rows, int nb) {
        Group gr[kVerify];
        for (int r = 0; r < nb; ++r) gr[r] = {rows[r].slot, 1, {rows[r].tok, 0}};
        run_rows(gr, nb, false);
    }
    /// After run_rows(.., verify = true): the GDN state of group g takes its first keep[g] rows (the conv history and the
    /// recurrence run again over the rows' kept inputs, as commit() does) and the session advances by keep[g].
    void commit_rows(const Group* gr, const int* keep, int G) {
        join_commit();
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        sess[(size_t) cur].pos = pos;
        for (int i = 0; i < G; ++i) hrow[56 + i] = keep[i];   // (hrow's slot / first-row words are the window's, unchanged)
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        rows_mode = true;
        rows_G = G;
        run_graph_key(2000 + G, [&] {
            for (size_t l = 0; l < m->layers.size(); ++l) {
                const Layer& L = m->layers[l];
                if (L.attn) continue;
                k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                             d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                                                m->eps, nullptr, HK, HV, 1, true, d_S_tab + l * n_sess,
                                                                d_gslot, d_grow0, d_gcnt);
            }
        });
        rows_mode = false;
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
        pos = sess[(size_t) cur].pos;
    }

    /// The MTP block over rows of several sessions: row r reads token tok at cell `cell` of session `slot` and the seed
    /// hidden at `seed` (device, n_embd floats); its draft - the block's greedy pick after that row - ends up in
    /// mtp_pick[r], and the block's K / V cells are written.
    struct MtpRow { int slot; int32_t tok; int64_t cell; const float* seed; };
    int32_t mtp_pick[kVerify] = {};
    float* logits_mr = nullptr;
    int32_t* pick_mr = nullptr;
    void mtp_rows(const MtpRow* rows, int T) {
        join_commit();
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (!logits_mr) {
            logits_mr = dalloc((size_t) kVerify * g.n_vocab);
            pick_mr = dalloc_t<int32_t>(kVerify);
        }
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));
        int64_t pmax = 0;
        for (int r = 0; r < T; ++r) {
            hrow[r] = rows[r].tok;
            hrow[8 + r] = (int32_t) rows[r].cell;
            hrow[16 + r] = rows[r].slot;
            hrow[24 + r] = sess[(size_t) rows[r].slot].rdelta;
            pmax = std::max<int64_t>(pmax, rows[r].cell);
            CK(cudaMemcpyAsync(mtp_seed() + (size_t) r * N, rows[r].seed, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(tok_m, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = T;
        rows_deferred = true;
        run_graph_key(3000 + T, [&] {
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
            k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);                 // [e | ...]
            k_rms_ld<<<T, kThreads, 0, st>>>(mtp_seed(), N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
            mm(m->eh_proj, mtp_cat, x, T);
            k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
            layer(m->mtp, m->layers.size(), T, pmax, pos0_m, use_graph, false, m->mtp_shnorm, hmtp);
            mm(m->head, hmtp, logits_mr, T);
            k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, (int) g.n_vocab, pick_mr, amv, ami, false);
            k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
        });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick_mr, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) mtp_pick[r] = hrow[32 + r];
    }
    /// Row r's logits of the last step_rows, on the host.
    void host_logits_row(int r, std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * m->g.n_vocab, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    /// Session dst takes session src's state: the recurrent state, the cache's first src.pos cells, the position, the
    /// pictures' offset (for a conversation read in one session that continues in another).
    void copy_session(int src, int dst) {
        if (src == dst) return;
        join_commit();
        sess[(size_t) cur].pos = pos;
        const auto& g = m->g;
        const Sess& a = sess[(size_t) src];
        Sess& b = sess[(size_t) dst];
        const size_t C = (size_t) g.ssm_conv_channels;
        const size_t cell_bytes = kv_row_bytes(g.head_dim, kv_q8);
        const size_t row = (size_t) ctx * cell_bytes;
        for (size_t l = 0; l < a.conv.size(); ++l) {
            if (a.conv[l]) {
                CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
            if (a.kc[l] && a.pos > 0) {
                CK(cudaMemcpy2DAsync(b.kc[l], row, a.kc[l], row, (size_t) a.pos * cell_bytes, (size_t) g.n_head_kv,
                                     cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpy2DAsync(b.vc[l], row, a.vc[l], row, (size_t) a.pos * cell_bytes, (size_t) g.n_head_kv,
                                     cudaMemcpyDeviceToDevice, st));
            }
        }
        CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
        b.pos = a.pos;
        b.rdelta = a.rdelta;
        b.live = a.live;
        b.imgs = a.imgs;
        if (dst == cur) load_cur();
    }
    int hybrid_swaps_after_prompt = 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return q4 ? mtp_seedq : moe_out; }

    /// One speculative step with D MTP drafts (greedy): `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    /// `cancel`: a stop asked for before the state moves keeps only x (the caller then emits no draft), so that a request
    /// stopped mid-answer leaves the state at the tokens it has shown: a conversation that continues from them (the server's
    /// hand-over of a stopped request to a batch slot) reuses it instead of reading them again.
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                  const std::atomic<bool>* cancel = nullptr, const std::vector<int32_t>* ext = nullptr,
                  const std::function<int(const float*, int, const std::vector<int32_t>&, int32_t*)>* judge = nullptr) {
        const int N = (int) m->g.n_embd;
        OvMark step_mark;
        if (ov.stats) step_mark = ov_mark();
        kv_ensure(pos + 16);
        if (main_hybrid) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        CK(cudaStreamSynchronize(st));
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
        for (int i = 0; i < (int) fix.size(); ++i) hpin[16 + i] = fix[(size_t) i];
        hpin[16 + fix.size()] = x_tok;
        hpin[1] = (int32_t) (pos - (int64_t) fix.size());
        CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        float* seeds = mtp_seed();
        if (!fix.empty())
            CK(cudaMemcpyAsync(seeds, hseed(), fix.size() * sw() * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(seeds + fix.size() * sw(), hlast, sw() * 4, cudaMemcpyDeviceToDevice, st));
        forward_mtp(T0, pos - (int64_t) fix.size(), seeds, D > 0, false);
        drafts.assign((size_t) D, 0);
        // STRATA_Q36_CHAIN_DEV=1: the next draft's token goes from the device pick to the device input (no trip to the host between the
        // drafts) and the picks come back once, before the verify window; not with a token list, whose picks are indices.
        const bool chain_dev = chain_device && head_sub_off() && D > 1 && D <= 7;
        if (D > 0) {
            CK(cudaMemcpyAsync(chain_dev ? hpin + 52 : hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            if (!chain_dev) {
                CK(cudaStreamSynchronize(st));
                drafts[0] = draft_token(hpin[2]);
            }
        }
        // STRATA_Q36_NGRAM: the context repeats an earlier stretch, so its continuation is the draft list (the first MTP call above has
        // run: the block's K/V of the redone rows must be kept); the verify window decides, so the text is unchanged
        const bool use_ext = ext != nullptr && !ext->empty() && D > 0 && (int) ext->size() <= kVerify - 1;
        if (use_ext) {
            if (chain_device && head_sub_off() && D > 1) CK(cudaStreamSynchronize(st));
            D = (int) ext->size();
            drafts = *ext;
        }
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        for (int d = 1; !use_ext && d < D; ++d) {   // chained: (the block's own output, the last draft) at the next position
            if (chain_dev) {
                hpin[44 + d] = (int32_t) (pos + d);
                CK(cudaMemcpyAsync(tok_m, pick_m, 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 44 + d, 4, cudaMemcpyHostToDevice, st));
            } else {
                hpin[0] = drafts[(size_t) d - 1];
                hpin[1] = (int32_t) (pos + d);
                CK(cudaMemcpyAsync(tok_m, hpin, 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            }
            if (q4) CK(cudaMemcpyAsync(seeds, xrm + (size_t) last_row * sw(), sw() * 4, cudaMemcpyDeviceToDevice, st));
            else CK(cudaMemcpyAsync(seeds, hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            last_row = 0;
            if (mtp_graph) graph_run(gs().gm1, [&] { forward_mtp(1, pos + d, seeds, true, use_graph); });
            else forward_mtp(1, pos + d, seeds, true, false);
            if (chain_dev) {
                CK(cudaMemcpyAsync(hpin + 52 + d, pick_m, 4, cudaMemcpyDeviceToHost, st));
            } else {
                CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                drafts[(size_t) d] = draft_token(hpin[2]);
            }
        }
        if (chain_dev && !use_ext) {
            CK(cudaStreamSynchronize(st));
            for (int d = 0; d < D; ++d) drafts[(size_t) d] = hpin[52 + d];
        }
        // the verify window
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        if (q4) q4_ple_fill(hpin + 16, T);
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        join_commit();
        rows_deferred = true;
        const bool pruned = head2 && judge == nullptr && T <= kVerify;
        graph_run(gs().gv[T], [&] { forward(T, pos, pruned ? 0 : T, use_graph, true); });
        rows_deferred = false;
        if (pruned) head_rows_pruned(hmain, T, logits, pick);
        CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        int a = 0;
        if (judge != nullptr) {   // speculative sampling: the caller's rejection rule over the window's logits, all T rows
            std::vector<float> all((size_t) T * (size_t) m->g.n_vocab);
            CK(cudaMemcpyAsync(all.data(), logits, all.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            a = (*judge)(all.data(), T, drafts, hpin + 2);
        } else {
            while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
        }
        if (cancel != nullptr && cancel->load()) a = 0;
        for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        if (ov.commit) commit_overlapped(a + 1);
        else commit(a + 1);
        CK(cudaMemcpyAsync(hlast, hseed() + (size_t) a * sw(), sw() * 4, cudaMemcpyDeviceToDevice, st));
        if (q4) q4_ple_commit(hpin + 16, a + 1);
        pos += a + 1;
        after_rows(a + 1);
        if (ov.stats) {
            char what[48];
            std::snprintf(what, sizeof what, "spec D=%d kept=%d", D, a + 1);
            ov_report(what, step_mark);
        }
        return a;
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        warming = true;
        const int32_t filler = 198;   // a newline: any token works
        std::vector<int32_t> toks((size_t) tmax, filler);
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
        if (tmax > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
        }
        CK(cudaStreamSynchronize(st));
        warming = false;
        for (Hy& H : hy) std::fill(H.score.begin(), H.score.end(), 0.0);
        rebal_start = 0;
        hy_cpu = hy_gpu = hy_igpu = hy_swaps = 0;
        pf_hits = pf_entries = pf_late_total = 0;
        pf_seen = pf_late = pf_calm = 0;
        std::fill(pf_ready.begin(), pf_ready.end(), 0);
        hy_cpu_ms = hy_wait_ms = hy_prep_ms = 0;
        hy_jobs = 0;
        if (igpu) igpu->reset_stats();
        igpu_seen = {};
        igpu_seen_pool_ms = 0;
        pool->ms_multi_gu = pool->ms_multi_q = pool->ms_multi_down = 0;
        reset();
        std::fprintf(stderr, "strata-q36: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        CK(cudaMemcpyAsync(hpin + 2, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[2];
    }
    void host_logits(std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

// ------------------------------------------------------------------------------------------------ expert placement
constexpr size_t kIgpuMaxEntries = 8;   // a call of 8 entries takes 2.3 ms on the Iris Xe, 16 take 5 ms: more would stall the layer

/// STRATA_IGPU_EXPERTS: the iGPU holds a fixed share of every hybrid layer's routed experts.  It stays off, with one
/// stderr line, when the build, the device or the formats do not allow it.
void attach_igpu(Engine& E, const std::vector<Layer*>& all, int rows) {
    namespace I = strata::kernels::igpu;
    const char* want = std::getenv("STRATA_IGPU_EXPERTS");
    if (want == nullptr || *want == '\0' || std::strcmp(want, "0") == 0) return;
    const auto& g = E.m->g;
    const double share = I::share_from_env();
    if (share <= 0.0) {
        std::fprintf(stderr, "strata-q36: STRATA_IGPU_EXPERTS=%s is not a share between 0 and 1: the iGPU stays off\n", want);
        return;
    }
    const auto t0 = Clock::now();
    I::Options opt;
    opt.n_embd = g.n_embd;
    opt.n_ff = g.n_ff;
    opt.n_expert = g.n_expert;
    opt.share = share;
    opt.max_entries = std::min(rows * (int) E.m->top_k, opt.max_entries);
    if (const char* dev = std::getenv("STRATA_IGPU_DEVICE")) opt.device = dev;
    std::vector<I::ExpertSource> sources(all.size());
    for (size_t li = 0; li < all.size(); ++li) {
        const Layer& L = *all[li];
        if (L.n_slots >= (int) g.n_expert || L.L.tail_off != 0) continue;   // a scale tail after the blob is applied by the pool's kernels only
        sources[li] = {L.L.gu_type, L.L.d_type, L.src_g, L.src_u, L.src_d, L.src_gsz, L.src_dsz, L.n_slots};
    }
    std::string err;
    E.igpu = I::ExpertShare::create(opt, sources, err);
    if (!E.igpu) {
        std::fprintf(stderr, "strata-q36: the iGPU stays off: %s\n", err.c_str());
        return;
    }
    E.igpu_stats = std::getenv("STRATA_IGPU_STATS") != nullptr;
    E.igpu_cap = kIgpuMaxEntries;
    if (const char* cap = std::getenv("STRATA_IGPU_MAX_ENTRIES")) E.igpu_cap = (size_t) std::max(1, std::atoi(cap));
    std::fprintf(stderr, "strata-q36: iGPU experts: %d of %lld per layer (%.0f%%), %.2f GiB, on %s, ready in %.1f s\n",
                 E.igpu->experts_per_layer(), (long long) g.n_expert, 100.0 * E.igpu->experts_per_layer() / (double) g.n_expert,
                 (double) E.igpu->resident_bytes() / (1 << 30), E.igpu->device_name().c_str(), ms_since(t0) / 1000.0);
}

/// STRATA_IQ3S_4BIT=1: repacks the IQ3_S gate and up matrices of every layer into 4-bit codes for the CPU kernel (about 2.0 GiB more than the
/// GGUF's own bytes, in anonymous memory); the GGUF's bytes stay for the GPU.  Only the mapped-experts path reads the copies.
void repack_iq3s_gate_up(Model& m, int cpu_share_experts) {
    const char* want = std::getenv("STRATA_IQ3S_4BIT");
    if (want == nullptr || want[0] != '1') return;
    namespace C = strata::kernels::cpu;
    if (!C::cpu_avx512_ok()) {
        std::fprintf(stderr, "strata-q36: STRATA_IQ3S_4BIT needs AVX-512; the gate/up matrices stay IQ3_S\n");
        return;
    }
    const auto t0 = Clock::now();
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    constexpr size_t kIq3sBlock = 110, k4BitBlock = 136;
    std::atomic<size_t> next{0};
    std::atomic<size_t> done_layers{0};
    const size_t ne = (size_t) m.g.n_expert;
    const bool drop_pages = std::getenv("STRATA_IQ3S_4BIT_DROP") != nullptr && std::string(std::getenv("STRATA_IQ3S_4BIT_DROP")) != "0";
    // The CPU path of these layers reads the repacked gate/up copies and a copy of the down matrices from page-locked memory: the kernel
    // can neither swap it out nor evict it, so a busy desktop cannot take its pages back and slow decode down. All of it is allocated here,
    // before any copy; when the memory is not there the start ends with a message instead of running on pages that may be swapped out.
    size_t pinned_bytes = 0;
    for (Layer* layer : all) {
        Layer& L = *layer;
        if (L.L.gu_type != 21 || L.src_g == nullptr || L.src_u == nullptr || L.src_d == nullptr || L.src_gsz % kIq3sBlock != 0) continue;
        const size_t bytes = L.src_gsz / kIq3sBlock * k4BitBlock;
        uint8_t *g = nullptr, *u = nullptr, *d = nullptr;
        const bool ok = cudaHostAlloc((void**) &g, bytes * ne, cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc((void**) &u, bytes * ne, cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc((void**) &d, L.src_dsz * ne, cudaHostAllocDefault) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            std::fprintf(stderr, "strata-q36: cannot start: %.1f GiB of the experts' memory were page-locked and the next %.1f GiB could not be: "
                         "not enough free memory (close programs and start again)\n", pinned_bytes / 1073741824.0,
                         (2 * bytes + L.src_dsz) * ne / 1073741824.0);
            std::exit(1);
        }
        L.rp_g = g;
        L.rp_u = u;
        L.rp_d = d;
        L.rp_gsz = bytes;
        pinned_bytes += (2 * bytes + L.src_dsz) * ne;
    }
    auto worker = [&] {
        for (size_t i = next++; i < all.size(); i = next++) {
            Layer& L = *all[i];
            if (L.rp_g == nullptr) continue;
            const size_t blocks = L.src_gsz / kIq3sBlock;
            for (size_t e = 0; e < ne; ++e) {
                C::iq3s_repack_to_4bit(L.src_g + e * L.src_gsz, L.rp_g + e * L.rp_gsz, blocks);
                C::iq3s_repack_to_4bit(L.src_u + e * L.src_gsz, L.rp_u + e * L.rp_gsz, blocks);
            }
            std::memcpy(L.rp_d, L.src_d, L.src_dsz * ne);
            ++done_layers;
            if (drop_pages) {   // pages that nothing reads any more leave the page cache: every expert's down matrix (the pinned copy serves every
                                // reader) and the gate/up of the experts a prompt chunk gives to the CPU (the pinned 4-bit copies serve them);
                                // the gate/up of the other experts stay cached, a prompt chunk streams them to the card from the file
                const size_t first_cpu = ne - (size_t) cpu_share_experts;
                for (int r = 0; r < 3; ++r) {
                    const size_t per_expert = r < 2 ? L.src_gsz : L.src_dsz, from = r < 2 ? first_cpu : 0;
                    if (from >= ne) continue;
                    const int fd = ::open(L.src_path[r].c_str(), O_RDONLY);
                    if (fd < 0) continue;
                    ::posix_fadvise(fd, (off_t) (L.src_off[r] + from * per_expert), (off_t) ((ne - from) * per_expert), POSIX_FADV_DONTNEED);
                    ::close(fd);
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < 3; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    std::fprintf(stderr, "strata-q36: %zu layers' gate/up repacked from IQ3_S into 4-bit codes in %.1f s (the CPU path of the mapped experts uses them); "
                 "%.1f GiB of expert memory (the repacked gate/up and a copy of the down matrices) is page-locked and cannot be swapped out\n",
                 done_layers.load(), ms_since(t0) / 1000.0, pinned_bytes / 1073741824.0);
}

/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.
/// STRATA_Q36_STRICT, after the placement and the repack: the experts in VRAM slots and the prefetch guesses stay when every hybrid
/// layer has strict GPU kernels for its formats, the CPU runs the kernels they reproduce and the device quantizer writes the host
/// quantizer's bytes. Otherwise the slots are emptied and the prefetch is off, so the CPU computes every expert.
void setup_strict(Model& m, Engine& E) {
    if (!E.strict || !m.hybrid) return;
    namespace C = strata::kernels::cpu;
    const char* why = nullptr;
    size_t n_gpu = 0, n_cpu = 0;
    E.strict_cpu_layer.assign(E.hy.size(), 0);
#if defined(STRATA_Q36_CPU_POOL)
    if (!E.strict_gpu_wanted) why = "STRATA_Q36_STRICT=cpu";
    else if (E.igpu) why = "the integrated GPU computes experts with its own arithmetic";
    for (size_t li = 0; why == nullptr && li < E.hy.size(); ++li) {
        if (!E.lhy(li)) continue;
        const Layer& L = E.layer_at((int) li);
        const C::NativeFmt& f = E.hy[li].fmt;
        // a layer with other formats (the file keeps a few layers' down matrices in Q6_K) stays on the CPU alone
        const bool gpu = K::native_expert_strict_supported(L.L) && C::native_strict_supported(f, Engine::layer_odd4(L)) &&
                         E.probe_dev_quant(f) && E.probe_dev_quant(f, true);
        E.strict_cpu_layer[li] = !gpu;
        ++(gpu ? n_gpu : n_cpu);
    }
    if (why == nullptr && n_gpu == 0) why = "no layer has IQ3_S gate/up and IQ4_XS down on the AVX-512 kernels (STRATA_IQ_VBMI=1)";
#else
    why = "this build has no CPU expert pool";
#endif
    const auto empty_slots = [&](size_t li) {
        Engine::Hy& H = E.hy[li];
        if (H.slot_of_d == nullptr) return;
        std::fill(H.slot_of.begin(), H.slot_of.end(), -1);
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), H.slot_of.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        (li < m.layers.size() ? m.layers[li] : m.mtp).pf_base = -1;   // and no prefetch guess for it
    };
    if (why == nullptr) {
        if (E.d_acts == nullptr) CK(cudaMalloc(&E.d_acts, (size_t) E.tmax * C::kNativeActBytes));
        for (size_t li = 0; li < E.hy.size(); ++li)
            if (E.strict_cpu_layer[li]) empty_slots(li);
        C::set_strict_swiglu(true);
        E.strict_gpu = true;
        std::fprintf(stderr, "strata-q36: strict mode: in %zu layers the experts in VRAM slots and the guessed experts use the CPU kernels' "
                     "arithmetic, so an expert gives the same bits wherever it is computed; %zu layers with other formats keep every "
                     "expert on the CPU\n", n_gpu, n_cpu);
        return;
    }
    E.pf_n = 0;
    std::fill(E.strict_cpu_layer.begin(), E.strict_cpu_layer.end(), 1);
    for (size_t li = 0; li < E.hy.size(); ++li) empty_slots(li);
    std::fprintf(stderr, "strata-q36: strict mode: every routed expert on the CPU, no resident experts and no prefetch (%s)\n", why);
}

bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0, max_stride = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
        max_stride = std::max(max_stride, L->stride);
    }
    const size_t stage_bytes = (size_t) std::max(1, std::min<int>(E.mmq_group, (int) ne)) * max_stride + kMmqTail;
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    // the lazy K/V cache grows into the room the tier leaves, so a fixed margin of 300 MiB is enough on top of it (--vram-reserve still wins)
    const size_t base_reserve = E.kv_lazy && !E.vram_reserve_set ? (size_t) 300 << 20 : (size_t) E.vram_reserve_mib << 20;
    const size_t reserve = base_reserve + (E.kv_lazy ? E.kv_tier_bytes() : 0);
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  STRATA_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += std::get<2>(pk);
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    const size_t slack = ((size_t) 512 << 20) + (E.kAttScoreFloats - ((size_t) 16 << 20)) * 3;   // reserve + scores
    const bool mtp_cpu_ok = m.has_mtp && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr;
    if (slots <= 0 && vram_gib < 0 && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        std::getenv("STRATA_Q36_KEEP_PACKED") == nullptr) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
        }
        m.packed.clear();
        E.reset_graphs();
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (STRATA_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  STRATA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (Layer& L : m.layers) total_main += L.stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t att_save = (E.kAttScoreFloats - ((size_t) 16 << 20)) * 3;   // att_s (4 B) + att_p16 (2 B), each for one of the 2 K / V heads
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (!E.vram_reserve_set && total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(cudaMemGetInfo(&fr, &tot));
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "strata-q36: the experts nearly fit: the attention scores buffer at 64 MB and the VRAM "
                         "reserve at 256 MiB (instead of 768) so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n");
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            blob.assign(L->L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "strata-q36: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        attach_igpu(E, all, 1);
        return true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.use_mmq ? E.tmax : E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    const size_t staging = E.use_mmq && E.main_hybrid ? 2 * stage_bytes : 0;
    size_t slot_bytes = budget2 > staging ? budget2 - staging : 0;
    if (slot_bytes + staging + ((size_t) 256 << 20) > fr) slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
    // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
    int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
    if (mtp_only) {   // the main layers all, the MTP block what is left
        const size_t left = budget2 > total_main ? budget2 - total_main : 0;
        S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
    }
    // --expert-prefetch with resident slots: each main layer's blobs get pf_n guess slots after its resident ones, paid
    // for out of the resident slots (no resident slots left: the layers share a small ring instead, see below)
    int pf_extra = 0;
    const int S_without_pf = S;   // given back when the arena turns out not to be pinned
    bool pf_planned = false;
    if (E.pf_n > 0 && !mtp_only && !experts_mapped && !E.ov.any() && !E.ov.stats && !E.ov.verify &&
        std::getenv("STRATA_IGPU_EXPERTS") == nullptr && ne <= 256 && E.pf_n < (int) ne) {
        pf_planned = true;
        if (S > E.pf_n) {
            S -= E.pf_n;
            pf_extra = E.pf_n;
        } else {
            S = 0;
        }
    }
    {   // what the hybrid mode allocates next (the staging pair, the CPU part's outputs, the slots) against the VRAM the
        // sessions and the context left: said with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        size_t need = staging + Tn * Kn * Nn * 4 + Tn * Kn * 4;
        for (Layer* L : all) {
            if (mtp_only && L != &m.mtp) need += L->stride * (size_t) ne + kMmqTail;
            else need += (S > 0 ? (size_t) (S + (L != &m.mtp ? pf_extra : 0)) * L->stride + kMmqTail : 0);
        }
        if (need > fr) {
            err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((need >> 20)) +
                  " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (slots > 0 ? ", or fewer --expert-slots" : "");
            return false;
        }
    }
    // host memory: experts pinned - every expert in a copy, pinned where the driver allows it (the prompt's stream and
    // the slot copies read it); experts mapped - no copy, the CPU pool and the copies read the mapped GGUF in place
    const bool mapped = experts_mapped;
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kMmqTail;
    uint8_t* arena = nullptr;
    bool pinned = false;
    if (!mapped) {
        pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
        if (!pinned) {
            (void) cudaGetLastError();
            arena = (uint8_t*) std::malloc(host);
            if (!arena) {
                err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
                return false;
            }
        }
    }
    if (pf_planned && !pinned) {   // no prefetch without a pinned arena: the resident slots stay as they were
        S = S_without_pf;
        pf_extra = 0;
    }
    size_t off = 0;
    E.hy.resize(all.size());
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kMmqTail));
            std::vector<uint8_t> blob(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            L.n_slots = (int) ne;
            continue;
        }
        if (!mapped) {
            L.hblobs = arena + off;
            off += L.stride * (size_t) ne + kMmqTail;
            std::memset(L.hblobs, 0, L.stride * (size_t) ne + kMmqTail);
            for (int64_t e = 0; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) e * L.stride);
        }
        L.n_slots = S;
        if (S > 0) {
            const int extra = &L != &m.mtp ? pf_extra : 0;   // guess slots after the resident ones
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) (S + extra) + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) (S + extra) + kMmqTail));
            if (extra > 0) L.pf_base = S;
            for (int s = 0; s < S; ++s) E.upload_expert(L, s, L.blobs + (size_t) s * L.stride, E.st);
            CK(cudaStreamSynchronize(E.st));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) {
            H.slot_of[(size_t) s] = s;
            H.exp_in_slot[(size_t) s] = s;
        }
        H.score.assign((size_t) ne, 0.0);
        CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    attach_igpu(E, all, mtp_only ? E.tmax : E.hybrid_t);
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    const size_t merge_flag_bytes = E.ov.glue ? T * Kp * 4 : 0;   // the merge flags after the CPU rows: one upload
    CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4 + merge_flag_bytes, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    const size_t cpu_path_rows = mtp_only ? T : std::min<size_t>(T, (size_t) E.hybrid_t);   // rows a layer sends through the CPU path
    CK(cudaMalloc(&E.ecpu, cpu_path_rows * Kp * N * 4 + (E.ov.glue ? cpu_path_rows * Kp * 4 : 0)));
    CK(cudaMalloc(&E.d_miss, cpu_path_rows * Kp * 4));
    E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
    if (E.ov.quant) {
        CK(cudaMalloc(&E.d_acts, cpu_path_rows * C::kNativeActBytes));
        CK(cudaHostAlloc((void**) &E.h_acts, cpu_path_rows * C::kNativeActBytes, cudaHostAllocDefault));
        E.hy_dev_quant.assign(E.hy.size(), 0);
        size_t n_hybrid = 0, n_dev = 0;
        for (size_t li = 0; li < E.hy.size(); ++li) {
            if (!E.lhy(li)) continue;
            ++n_hybrid;
            if (E.probe_dev_quant(E.hy[li].fmt)) {
                E.hy_dev_quant[li] = 1;
                ++n_dev;
            }
        }
        std::fprintf(stderr, "strata-q36: overlap quant: the CPU path's activations of %zu of %zu hybrid layers are quantized "
                     "on the GPU\n", n_dev, n_hybrid);
    }
    if (E.ov.any() || E.ov.stats || E.ov.verify)
        std::fprintf(stderr, "strata-q36: overlap switches:%s%s%s%s%s\n", E.ov.quant ? " quant" : "", E.ov.glue ? " glue" : "",
                     E.ov.commit ? " commit" : "", E.ov.stats ? " stats" : "", E.ov.verify ? " verify" : "");
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
    if (staging) {
        CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            if (E.lend) {
                E.lent_alloc(E.stage[b], stage_bytes);
            } else {
                CK(cudaMalloc(&E.stage[b], stage_bytes));
                CK(cudaMemset(E.stage[b], 0, stage_bytes));
            }
            CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
        if (mapped && stream_io != 0) {   // the reader thread and its pinned buffers: three groups ahead
            size_t part_cap = 0;
            for (Layer* L : all) part_cap = std::max(part_cap, (size_t) E.mmq_group * std::max(L->src_gsz, L->src_dsz));
            E.reader = std::make_unique<ExpertReader>(part_cap, stream_io == 1);
            for (cudaEvent_t& ev : E.ev_h2d) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        }
    }
    if (E.pf_n > 0) {   // --expert-prefetch: the ring, its stream and the guess buffers (see Engine::pf_predict)
        size_t ring_stride = 0;
        for (const Layer& L : m.layers) ring_stride = std::max(ring_stride, L.stride);
        const size_t ring_bytes = (size_t) E.pf_n * ring_stride + kMmqTail;
        size_t fr_now = 0, tot_now = 0;
        CK(cudaMemGetInfo(&fr_now, &tot_now));
        const char* why = nullptr;
        if (mapped) why = "the experts are mapped from the GGUF, whose pages cannot be page-locked: a copy from them blocks the host "
                               "(use --experts pinned)";
        else if (!pinned) why = "the pinned arena could not be allocated";
        else if (mtp_only) why = "only the MTP block is hybrid";
        else if (E.ov.any() || E.ov.stats || E.ov.verify) why = "an overlap switch is on";
        else if (std::getenv("STRATA_IGPU_EXPERTS") != nullptr) why = "the iGPU share is on";
        else if (ne > 256 || E.pf_n >= (int) ne) why = "the expert count is not what the guess kernels take";
        else if (S == 0 && fr_now < (size_t) E.pf_rings() * ring_bytes + ((size_t) 64 << 20)) why = "not enough VRAM left for the ring";
        else if (S > 0 && pf_extra == 0) why = "the guess slots were not set aside";
        if (why != nullptr) {
            std::fprintf(stderr, "strata-q36: --expert-prefetch off: %s\n", why);
            E.pf_n = 0;
        } else {
            if (S == 0) {   // no resident slots: two rings (three with PF_LEAD=2) shared by the layers of each ring index
                for (int p = 0; p < E.pf_rings(); ++p) {
                    CK(cudaMalloc(&E.pf_ring[p], ring_bytes));
                    CK(cudaMemset(E.pf_ring[p], 0, ring_bytes));
                }
                for (size_t li = 0; li < m.layers.size(); ++li) {
                    m.layers[li].blobs = E.pf_ring[E.pfi(li)];
                    m.layers[li].pf_base = 0;
                }
            }
            CK(cudaStreamCreateWithFlags(&E.pf_st, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&E.pf_pred_ev, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&E.pf_rows_ev, cudaEventDisableTiming));
            for (int p = 0; p < E.pf_rings(); ++p) CK(cudaEventCreateWithFlags(&E.pf_done[p], cudaEventDisableTiming));
            E.pf_use = E.pf_n;
            CK(cudaMalloc(&E.pf_logits, (size_t) Engine::kGemmT * (size_t) ne * 4));
            for (int p = 0; p < E.pf_rings(); ++p) CK(cudaMalloc(&E.pf_ids_d[p], (size_t) E.pf_n * 4));
            E.pf_ready.assign(m.layers.size() + 2, 0);
            CK(cudaHostAlloc((void**) &E.pf_ids_h, (size_t) E.pf_n * 4, cudaHostAllocDefault));
            if (S == 0)
                std::fprintf(stderr, "strata-q36: expert prefetch: %d guessed experts per layer cross PCIe ahead of the router "
                             "(ring 2 x %.1f MiB of VRAM)\n", E.pf_n, (double) ring_bytes / (1 << 20));
            else
                std::fprintf(stderr, "strata-q36: expert prefetch: %d guessed experts per layer cross PCIe ahead of the router "
                             "(%d guess slots per layer after the %d resident ones)\n", E.pf_n, pf_extra, S);
        }
    }
    E.pool = std::make_unique<C::ExpertPool>(threads);
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr, "strata-q36: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "strata-q36: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB %s, the "
                 "rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB staging); "
                 "%.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 mapped ? "read in place from the mapped GGUF (page cache)"
                        : pinned ? "in pinned host memory" : "in pageable host memory",
                 E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0), (double) staging / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ sampling
struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

/// The distribution sample() draws from (penalties, top-k, min-p and top-p applied, normalised): ids and their probabilities.
void target_distribution(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::vector<int>& idx, std::vector<double>& p) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    idx.resize(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    p.assign(idx.size(), 0.0);
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    const double temp = s.temperature > 0.f ? s.temperature : 1.0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / temp));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    idx.resize(keep);
    p.resize(keep);
    double tot = 0;
    for (double v : p) tot += v;
    for (double& v : p) v /= tot;
}

/// Speculative sampling for drafts picked by argmax (a point mass): draft i is kept with the probability the target distribution gives
/// it; on a rejection the next token is drawn from that distribution with the draft removed; when every draft is kept the window's last
/// row gives a further token.  The tokens come out with exactly the distribution plain sampling has.  Returns the number kept and
/// writes picks[0 .. kept].
int judge_sampled(const float* all, int rows, const std::vector<int32_t>& drafts, int32_t* picks, size_t vocab, const Sampling& smp,
                  std::vector<int32_t> hist, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<int> idx;
    std::vector<double> p;
    const int D = (int) drafts.size();
    for (int i = 0; i < rows; ++i) {
        std::vector<float> row(all + (size_t) i * vocab, all + (size_t) (i + 1) * vocab);
        target_distribution(row, smp, hist, idx, p);
        if (i < D) {
            size_t at = idx.size();
            for (size_t j = 0; j < idx.size(); ++j)
                if (idx[j] == drafts[(size_t) i]) at = j;
            const double keep_p = at < idx.size() ? p[at] : 0.0;
            if (unit(rng) < keep_p) {
                picks[i] = drafts[(size_t) i];
                hist.push_back(drafts[(size_t) i]);
                continue;
            }
            if (at < idx.size()) p[at] = 0.0;   // the residual: the draft's mass removed, the rest renormalised by the draw below
        }
        double tot = 0;
        for (double v : p) tot += v;
        double r = unit(rng) * tot;
        int tok = idx.back();
        for (size_t j = 0; j < idx.size(); ++j)
            if ((r -= p[j]) <= 0) { tok = idx[j]; break; }
        picks[i] = tok;
        return i;
    }
    return rows - 1;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ pictures
constexpr int32_t kImagePad = 248056;   // <|image_pad|>

/// The continuation (at most `max_len` tokens) that followed the latest earlier occurrence of the last `min_match` tokens of `hist`, or
/// nothing.  Only the last `kNgramWindow` tokens are searched, so a long context costs the same as a short one.
constexpr size_t kNgramWindow = 8192;
std::vector<int32_t> ngram_continuation(const std::vector<int32_t>& hist, int min_match, int max_len) {
    std::vector<int32_t> out;
    const size_t n = hist.size();
    if (min_match <= 0 || n < (size_t) min_match + 1) return out;
    const size_t lo = n > kNgramWindow ? n - kNgramWindow : 0;
    const int32_t* tail = hist.data() + n - (size_t) min_match;
    for (size_t at = n - (size_t) min_match; at-- > lo;) {   // `at` is where an earlier copy of the tail would start
        if (hist[at] != tail[0]) continue;
        if (std::memcmp(hist.data() + at, tail, (size_t) min_match * 4) != 0) continue;
        const size_t next = at + (size_t) min_match;
        for (size_t i = next; i < n && (int) out.size() < max_len; ++i) out.push_back(hist[i]);
        break;
    }
    return out;
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

/// Reads a strata-vision file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt
/// order) and lays the pictures over the prompt's <|image_pad|> runs.  Positions as mtmd's: text counts up by one; a
/// picture's cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).  "" or
/// the error.  `keys`: the server's key for each picture (img_keys=), else the embeddings' hash.
std::string build_images(const std::string& path, const std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, ImgReq& r) {
    struct Img { int64_t n, nx, ny; size_t off; };
    std::vector<Img> imgs;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string ve;
    while (ve.empty()) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 || (int64_t) hdr[2] * hdr[3] != hdr[1] ||
            hdr[4] != (int32_t) n_embd) {
            ve = "bad embeddings file (expected strata-vision records of width " + std::to_string((long long) n_embd) + ")";
            break;
        }
        const size_t off = r.rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
        r.rows.resize(off + cnt);
        if (std::fread(r.rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
    }
    std::fclose(f);
    if (!ve.empty()) return ve;
    const int64_t n = (int64_t) ids.size();
    r.cell_row.assign((size_t) n, -1);
    r.mrope.assign((size_t) n * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        r.mrope[(size_t) c * 3] = (int32_t) t;
        r.mrope[(size_t) c * 3 + 1] = (int32_t) h;
        r.mrope[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0;
    size_t k = 0;
    while (i < n) {
        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= imgs.size()) return "the prompt has more images than the embeddings file";
        const Img& im = imgs[k++];
        uint64_t h;
        {   // what the conversation cache compares: a picture is its grid and its key (or its embeddings)
            const int64_t grid[3] = {im.n, im.nx, im.ny};
            h = fnv1a(grid, sizeof grid);
            if (keys.size() == imgs.size()) h = fnv1a(&keys[k - 1], sizeof(uint64_t), h);
            else h = fnv1a(r.rows.data() + im.off, (size_t) im.n * (size_t) n_embd * sizeof(float), h);
        }
        r.imgs.push_back({i, im.n, h});
        for (int64_t j = 0; j < im.n; ++j)
            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                return "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                       " rows but fewer <|image_pad|> tokens";
        for (int64_t j = 0; j < im.n; ++j) {
            const int64_t y = j / im.nx, x = j % im.nx;
            put(i + j, p, p + y, p + x);
            r.cell_row[(size_t) (i + j)] = (int32_t) ((im.off / (size_t) n_embd) + (size_t) j);
        }
        i += im.n;
        p += std::max(im.nx, im.ny);
    }
    if (k != imgs.size()) return "the embeddings file has more images than the prompt";
    if (n > 0 && ids[(size_t) (n - 1)] == kImagePad) return "the prompt cannot end in an image";
    r.delta = (int32_t) (p - n);
    return "";
}

// ------------------------------------------------------------------------------------------------ serve
/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
    int32_t draft = 0;            // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
};

/// The engine protocol (serve/server.py).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into that slot's
/// session - the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one
/// window for every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the
/// control lines.
struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;
    // decode windows of the other slots between two chunks of a prompt read: STRATA_Q36_READ_WINDOWS (default 1; a chunk
    // takes ~0.15 s at 512 tokens, a window ~0.012 s: more windows give the decoding slots more of the time a read takes)
    int read_windows = 1;

    explicit Serve(Engine& e) : E(e), slots((size_t) e.n_sess) {
        if (const char* v = std::getenv("STRATA_Q36_READ_WINDOWS")) read_windows = std::max(0, std::min(64, std::atoi(v)));
    }

    /// BSTOP / BYIELD lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // (a read here does not give way: the server then goes on)
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One decode window with MTP proposals (--batch-mtp): every active slot's next token, and for up to kVerify - S of the
    /// slots (the greedy ones, in turn) also the proposal its MTP block made: the window verifies both at once.  A slot whose
    /// proposal the main model confirms moves two tokens in the window.  The proposals for the next window come right after
    /// it, from the hidden states the window just produced (the first one of a slot from the state its prompt left).
    int mtp_turn = 0;
    void window_mtp() {
        poll_control();
        const int N = (int) E.m->g.n_embd;
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        // who verifies a proposal this window: the greedy slots in turn, as many as fit beside one row per slot
        const int room = Engine::kVerify - S;
        std::vector<char> cand((size_t) S, 0);
        int nc = 0;
        for (int k = 0; k < S && nc < room; ++k) {
            const int i = (mtp_turn + k) % S;
            if (!slots[(size_t) act[(size_t) i]].smp.needs_logits()) { cand[(size_t) i] = 1; ++nc; }
        }
        ++mtp_turn;
        // a candidate without a proposal gets its first one from the state its last row left
        std::vector<Engine::MtpRow> first;
        std::vector<int> first_of;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots[(size_t) act[(size_t) i]];
            if (cand[(size_t) i] && !sl.draft_ready) {
                Engine::Sess& ss = E.sess[(size_t) act[(size_t) i]];
                first.push_back({act[(size_t) i], sl.x, ss.pos, ss.hlast});
                first_of.push_back(i);
            }
        }
        if (!first.empty()) {
            E.mtp_rows(first.data(), (int) first.size());
            for (size_t k = 0; k < first.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) first_of[k]]];
                sl.draft = E.mtp_pick[k];
                sl.draft_ready = true;
            }
        }
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S);
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            gr[(size_t) i] = {act[(size_t) i], cand[(size_t) i] ? 2 : 1, {sl.x, sl.draft}};
            row0[(size_t) i] = T;
            T += gr[(size_t) i].n;
        }
        E.run_rows(gr.data(), S, true);
        // the picks: emit, decide how many rows each slot keeps
        std::vector<int> keep((size_t) S, 1);
        std::vector<int32_t> last((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int n = gr[(size_t) i].n, r0 = row0[(size_t) i];
            int y0 = E.rows_pick[r0];
            if (sl.smp.needs_logits()) {
                E.host_logits_row(r0, lg);
                y0 = sample(lg, sl.smp, sl.hist, sl.rng);
            }
            bool two = n == 2 && y0 == sl.draft && !is_eos(y0) && !sl.stop && sl.produced + 2 <= sl.max_new &&
                       ss.pos + 3 <= E.ctx;   // (ss.pos: the position of the slot's next token: the window did not move it)
            if (n == 2) { ++sl.offered; if (two) ++sl.accepted; }
            const int rows_kept = two ? 2 : 1;
            keep[(size_t) i] = rows_kept;
            const int32_t fed[2] = {sl.x, sl.draft};
            bool done = false;
            int y = y0;
            for (int j = 0; j < rows_kept; ++j) {
                if (j == 1) y = E.rows_pick[r0 + 1];
                ss.live.push_back(fed[j]);
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : ss.pos + j + 2 > E.ctx ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "strata batch: slot %d: %lld of %lld MTP proposals accepted\n", b, sl.accepted,
                                     sl.offered);
                    sl.active = false;
                    ss.active = false;
                    --n_active;
                    done = true;
                    break;
                }
            }
            last[(size_t) i] = y;
            alive[(size_t) i] = !done;
            if (!done) sl.x = y;
        }
        E.commit_rows(gr.data(), keep.data(), S);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals
        std::vector<Engine::MtpRow> nx;
        std::vector<int> nx_of, nx_last;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[(size_t) i];
            CK(cudaMemcpyAsync(ss.hlast, E.hmain + (size_t) (r0 + keep[(size_t) i] - 1) * N, (size_t) N * 4,
                               cudaMemcpyDeviceToDevice, E.st));
            Slot& sl = slots[(size_t) b];
            sl.draft_ready = false;
            if (!alive[(size_t) i] || !cand[(size_t) i]) continue;
            const int64_t p_new = ss.pos;   // commit_rows moved it: the cell of the token the next window feeds
            if (keep[(size_t) i] == 2) {
                nx.push_back({b, sl.draft, p_new - 1, E.hmain + (size_t) r0 * N});
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) (r0 + 1) * N});
                nx_last.push_back((int) nx.size() - 1);
            } else {
                nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) r0 * N});
                nx_last.push_back((int) nx.size() - 1);
            }
            nx_of.push_back(i);
        }
        std::fflush(stdout);
        if (!nx.empty()) {
            // (more rows than the window holds: the proposals come in two calls)
            for (size_t at = 0, k = 0; at < nx.size();) {
                size_t take = std::min<size_t>(nx.size() - at, Engine::kVerify);
                while (take > 0 && at + take < nx.size() && nx[at + take].slot == nx[at + take - 1].slot) --take;   // a slot's rows together
                E.mtp_rows(nx.data() + at, (int) take);
                for (; k < nx_last.size() && (size_t) nx_last[k] < at + take; ++k) {
                    Slot& sl = slots[(size_t) act[(size_t) nx_of[k]]];
                    sl.draft = E.mtp_pick[(size_t) nx_last[k] - at];
                    sl.draft_ready = true;
                }
                at += take;
            }
        }
    }

    /// One decode window over every active slot: one token each.
    void window() {
        poll_control();
        if (E.bmtp && E.mtp_d > 0) {   // proposals need a row to spare and a slot that decodes greedily
            int act = 0, greedy = 0;
            for (const Slot& sl : slots)
                if (sl.active) { ++act; greedy += !sl.smp.needs_logits(); }
            if (greedy > 0 && Engine::kVerify - act > 0) { window_mtp(); return; }
        }
        window_plain();
    }

    /// One token of every active slot, no proposals.
    void window_plain() {
        std::vector<Engine::Row> rows;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) rows.push_back({b, slots[(size_t) b].x});
        if (rows.empty()) return;
        E.step_rows(rows.data(), (int) rows.size());
        const size_t Nb = (size_t) E.m->g.n_embd * 4;
        for (size_t r = 0; r < rows.size(); ++r) {
            const int b = rows[r].slot;
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            if (E.bmtp)   // (the hidden state a later first proposal starts from)
                CK(cudaMemcpyAsync(ss.hlast, E.hmain + r * (size_t) E.m->g.n_embd, Nb, cudaMemcpyDeviceToDevice, E.st));
            sl.draft_ready = false;
            ss.live.push_back(sl.x);
            int y;
            if (sl.smp.needs_logits()) {
                E.host_logits_row((int) r, lg);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = E.rows_pick[r];
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : ss.pos + 1 > E.ctx ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
    }

    /// The length of session ss's held tokens when they are a proper start of `ids` with the same pictures, else 0.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        const size_t L = ss.live.size();
        if (L == 0 || L >= ids.size() || !std::equal(ss.live.begin(), ss.live.end(), ids.begin())) return 0;
        std::vector<ImgKey> in_live;
        for (const ImgKey& k : imgs) {
            if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
            else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
        }
        return in_live == ss.imgs ? L : 0;
    }

    /// The session a request alone takes: the one holding the longest start of its prompt, else an empty one, else the
    /// least recently used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = match_len(ss, ids, imgs);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void request(const std::string& line) {
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        if (!adm && !geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? (geni ? 6 : 5) : (geni ? 5 : 4));
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return;
            }
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<uint64_t> img_keys;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "img_keys") {
                const char* q = v;
                img_keys.clear();
                while (*q) {
                    char* qe = nullptr;
                    const unsigned long long x = std::strtoull(q, &qe, 16);
                    if (qe == q) { img_keys.clear(); break; }
                    img_keys.push_back((uint64_t) x);
                    q = *qe == ',' ? qe + 1 : qe;
                    if (*qe != ',' && *qe != '\0') { img_keys.clear(); break; }
                }
            }
        }
        std::string emb;
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        if (geni && !E.vision) {
            std::printf("ERR this engine was started without --vision\n");
            std::fflush(stdout);
            return;
        }
        if ((int64_t) ids.size() + max_new > E.ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        ImgReq ir;
        if (geni) {
            const std::string ve = build_images(emb, ids, E.m->g.n_embd, img_keys, ir);
            if (!ve.empty()) { std::printf("ERR %s\n", ve.c_str()); std::fflush(stdout); return; }
        }
        stop.store(false);
        // ---- the session: the held state continues when the request extends it (the recurrent state cannot step back)
        const int s = adm ? slot : pick_session(ids, ir.imgs);
        Engine::Sess& ss = E.sess[(size_t) s];
        size_t reuse = match_len(ss, ids, ir.imgs);
        if (adm) {   // another session holding more of this prompt (the conversation was read alone): copy its state
            int src = -1;
            size_t best = reuse;
            for (int i = 0; i < E.n_sess; ++i) {
                if (i == s || E.sess[(size_t) i].active) continue;
                const size_t l = match_len(E.sess[(size_t) i], ids, ir.imgs);
                if (l > best) { best = l; src = i; }
            }
            if (src >= 0) {
                E.copy_session(src, s);
                reuse = best;
            }
        }
        E.select(s);
        // a stored checkpoint may hold more of this prompt than the session does
        if (!adm && !geni && E.ckpt_max > 0) {
            Engine::Ckpt* best = nullptr;
            for (Engine::Ckpt& c : E.ckpts)
                if (c.toks.size() > reuse && c.toks.size() < ids.size() && (best == nullptr || c.toks.size() > best->toks.size()) &&
                    std::equal(c.toks.begin(), c.toks.end(), ids.begin()))
                    best = &c;
            if (best != nullptr) {
                E.ckpt_restore(*best);
                reuse = best->toks.size();
                ss.live.assign(ids.begin(), ids.begin() + (long) reuse);
                ss.imgs.clear();
            }
        }
        if (reuse == 0) {
            E.reset();
            ss.live.clear();
            ss.imgs.clear();
        }
        if (geni) E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) ids.size(), ir.delta);
        else E.clear_images();
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        // the start of the last turn: the second to last token that opens a turn (the last one opens the answer)
        int64_t ck = -1;
        if (E.ckpt_max > 0 && E.ckpt_token >= 0 && !geni && !adm) {
            int64_t last = -1;
            for (size_t i = 0; i < ids.size(); ++i)
                if (ids[i] == E.ckpt_token) {
                    ck = last;
                    last = (int64_t) i;
                }
        }
        // the end of the last turn's shared part, and a little before it: a system prompt that ends in something that
        // differs between conversations (a working directory) still shares everything up to the second point
        std::vector<size_t> cuts;
        if (ck > 0)
            for (int64_t c : {ck - 64, ck}) {
                bool stored = false;
                for (const Engine::Ckpt& k : E.ckpts)
                    if ((int64_t) k.toks.size() == c && std::equal(k.toks.begin(), k.toks.end(), ids.begin())) stored = true;
                if (!stored && c > (int64_t) reuse && c < (int64_t) ids.size()) cuts.push_back((size_t) c);
            }
        auto read = [&](size_t from, size_t to) -> int64_t {
            return E.process(ids.data() + from, (int64_t) (to - from), [&, from](int64_t done_part) -> bool {
                const int64_t done = (int64_t) (from - reuse) + done_part;
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                            (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
                std::fflush(stdout);
                if (n_active > 0 && done < fresh) {
                    poll_control();
                    // the slots decoding go on between a read's chunks (the last chunk's
                    for (int w = 0; w < read_windows && n_active > 0; ++w) window();   // logits must stay for the first token)
                } else {
                    poll_control();
                }
                if (stop.load() && done < fresh) { cancelled = true; return false; }
                return true;
            });
        };
        int64_t got = 0;
        size_t at = reuse;
        for (size_t cut : cuts) {
            const int64_t part = read(at, cut);
            got += part;
            if (cancelled || part != (int64_t) (cut - at)) break;
            E.ckpt_save(std::vector<int32_t>(ids.begin(), ids.begin() + (long) cut));
            at = cut;
        }
        if (!cancelled && at == reuse + (size_t) got) got += read(at, ids.size());
        ss.live.insert(ss.live.end(), ids.begin() + (long) reuse, ids.begin() + (long) reuse + (long) got);
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double prompt_ms = ms_since(t0);
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist = ids;
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // greedy requests alone with the MTP block: speculative steps of mtp_d drafts (verified, so the text is the greedy
        // text); sampled ones, and requests beside others, one token at a time
        // STRATA_Q36_NGRAM=<match length>[,<max drafts>]: drafts from an earlier copy of the context's last tokens (see ngram_continuation)
        static const int ngram_min = [] { const char* e = std::getenv("STRATA_Q36_NGRAM"); return e != nullptr ? std::max(0, std::atoi(e)) : 0; }();
        static const int ngram_max = [] {
            const char* e = std::getenv("STRATA_Q36_NGRAM");
            const char* comma = e != nullptr ? std::strchr(e, ',') : nullptr;
            return comma != nullptr ? std::max(1, std::min(6, std::atoi(comma + 1))) : 4;
        }();
        // STRATA_Q36_SPEC_SAMPLING=1: requests with a temperature or penalties use the drafts too, with the rejection rule of judge_sampled
        static const bool spec_sampling = std::getenv("STRATA_Q36_SPEC_SAMPLING") != nullptr && std::string(std::getenv("STRATA_Q36_SPEC_SAMPLING")) != "0";
        bool carry = false;   // the next token came out of a sampled speculative step: it is not drawn again from the logits
        const bool spec = E.mtp_d > 0 && (!smp.needs_logits() || spec_sampling) && !adm;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = smp.needs_logits() ? -1 : E.greedy();
        if (adm) {
            if (smp.needs_logits()) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : E.pos + 1 > E.ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                sl = Slot{};
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                ss.active = true;
                ++n_active;
            }
            std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            std::fprintf(stderr, "strata batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        for (;;) {
            if (smp.needs_logits() && !carry) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            carry = false;
            auto emit = [&](int t) {   // false: the answer ends here
                std::printf("T %d\n", t);
                std::fflush(stdout);
                ++produced;
                hist.push_back(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (n_active > 0) window();
            if (spec && n_active == 0 && E.pos + E.mtp_d + 1 <= E.ctx) {
                const int depth = E.mtp_depth();
                std::vector<int32_t> ngram;
                if (ngram_min > 0 && E.pos + 8 <= E.ctx) {
                    std::vector<int32_t> hist(ss.live);
                    hist.push_back(nx);
                    ngram = ngram_continuation(hist, ngram_min, ngram_max);
                    if ((int) ngram.size() <= depth) ngram.clear();   // not longer than the MTP drafts: they stay
                }
                std::function<int(const float*, int, const std::vector<int32_t>&, int32_t*)> judge;
                if (smp.needs_logits())
                    judge = [&](const float* all, int rows, const std::vector<int32_t>& d, int32_t* out) {
                        return judge_sampled(all, rows, d, out, (size_t) E.m->g.n_vocab, smp, hist, rng);
                    };
                const int a = E.spec_step(nx, fix, depth, drafts, picks, &stop, ngram.empty() ? nullptr : &ngram, judge ? &judge : nullptr);
                E.mtp_note(a, depth);
                offered += depth;
                accepted += a;
                // the state now holds x and every accepted draft, whether or not the answer ends inside them (an end of
                // answer, max_new): the held tokens say so, so a later request that continues this conversation matches them
                // (a prompt that has the same tokens next reuses the state, any other reads from the start) and never reads
                // a token twice
                ss.live.push_back(nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                nx = picks[a];
                carry = smp.needs_logits();
                continue;
            }
            if (E.pos + 1 > E.ctx) break;
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            ss.live.push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = E.greedy();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
        std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish);
    }

    int run() {
        if (E.n_sess > 1) std::printf("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        std::printf("READY %d stop\n", E.ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended)
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
            if (n_active > 0) window();
        }
    }
};

int serve(Engine& E) {
    Serve sv(E);
    return sv.run();
}

}  // namespace

int strata::qwen35::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, emb_file, cases_file;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1, att_scores_m = 0, mmq_group_arg = 0, ckpt_arg = 0, ckpt_token_arg = -1, cpu_experts_arg = 0, expert_prefetch_arg = -1, vram_reserve_arg = -1;
    std::string ckpt_dir_arg;
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false, ctx_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-q36: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") { ctx = std::atoi(next().c_str()); ctx_given = true; }
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--cases") cases_file = next();   // a file of "prompt ids|forced ids" lines, each run from a fresh state; the logits of every case go to --dump-full-logits one after the other
        else if (a == "--emb") emb_file = next();   // --tokens with pictures: a strata-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "strata-q36: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--vision") vision = true;                                  // pictures (GENI): the encoder is strata-vision's
        else if (a == "--batch" || a == "--slots") batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--vram-reserve") vram_reserve_arg = std::atoi(next().c_str());   // MiB the expert placement leaves free (default 768)
        else if (a == "--expert-prefetch") expert_prefetch_arg = std::atoi(next().c_str());   // guessed experts per layer copied ahead (needs --experts pinned)
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (a == "--embd") {   // where the token-embedding table lives
            const std::string v = next();
            if (v != "host" && v != "gpu") { std::fprintf(stderr, "strata-q36: --embd takes host or gpu\n"); return 2; }
            embd_on_host = v == "host";
        }
        else if (a == "--kv") {   // the K / V cache format
            const std::string v = next();
            if (v != "q8" && v != "f16") { std::fprintf(stderr, "strata-q36: --kv takes q8 or f16\n"); return 2; }
            kv_q8 = v == "q8";
        }
        else if (a == "--mmq-group") mmq_group_arg = std::atoi(next().c_str());   // experts per streamed prompt group
        else if (a == "--prefetch") {   // experts mapped: read the experts' ranges ahead of the copy or the CPU job
            const std::string v = next();
            if (v != "on" && v != "off") { std::fprintf(stderr, "strata-q36: --prefetch takes on or off\n"); return 2; }
            prefetch_experts = v == "on";
        }
        else if (a == "--stream-io") {   // how a streamed prompt group is read from the file
            const std::string v = next();
            if (v != "direct" && v != "buffered" && v != "off") { std::fprintf(stderr, "strata-q36: --stream-io takes direct, buffered or off\n"); return 2; }
            stream_io = v == "direct" ? 1 : v == "buffered" ? 2 : 0;
        }
        else if (a == "--cpu-experts") cpu_experts_arg = std::atoi(next().c_str());   // experts per layer of a streamed chunk that the CPU computes
        else if (a == "--ckpt") ckpt_arg = std::atoi(next().c_str());                  // checkpoints kept for new conversations with a shared prefix
        else if (a == "--ckpt-token") ckpt_token_arg = std::atoi(next().c_str());
        else if (a == "--ckpt-dir") ckpt_dir_arg = next();                             // keep the checkpoints between runs here      // the chat template's turn-start token
        else if (a == "--att-scores") att_scores_m = std::atoi(next().c_str());   // the prompt attention's score buffer, M floats
        else if (a == "--experts") {   // where the hybrid mode's CPU share and slot copies read the experts from
            const std::string v = next();
            if (v != "mapped" && v != "pinned") { std::fprintf(stderr, "strata-q36: --experts takes mapped or pinned\n"); return 2; }
            experts_mapped = v == "mapped";
        }
        else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-q36: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --cases FILE --dump-full-logits F | "
                         "--bench-pp N --bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-q36: --model is required\n"); return 2; }
#if !defined(_WIN32)
    // LAZY: a kernel is loaded when it is first launched.  EAGER would put every kernel of this binary and of cuBLAS in
    // VRAM at start, hundreds of MB that a 4 GB card needs for context and experts (the warm-up runs every path once).
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
    // No packed Q8_0 decode copy of the dense weights (a second copy of them in VRAM); STRATA_Q8_PACKED=1 brings it back.
    setenv("STRATA_Q8_PACKED", "0", 0);
    setenv("STRATA_MMQ_KQ", "1", 0);      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
#else
    if (std::getenv("STRATA_MMQ_KQ") == nullptr) _putenv_s("STRATA_MMQ_KQ", "1");
    if (std::getenv("STRATA_Q8_PACKED") == nullptr) _putenv_s("STRATA_Q8_PACKED", "0");
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) _putenv_s("CUDA_MODULE_LOADING", "LAZY");
#endif
    if (mtp_d < 0 || mtp_d > 7) { std::fprintf(stderr, "strata-q36: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (chunk < 0 || chunk > 4096 || ctx < 256) { std::fprintf(stderr, "strata-q36: bad --chunk / --max-context\n"); return 2; }
    Model m;
    std::string err;
    try {
        if (!load(model, m, err, mtp_d > 0)) { std::fprintf(stderr, "strata-q36: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: %s\n", e.what());
        return 1;
    }
    if (m.q4) {
        // what the qwen4exp path does not carry yet is refused by name, not run half-way
        auto env_on = [](const char* name) { const char* v = std::getenv(name); return v != nullptr && v[0] != '\0' && std::string(v) != "0"; };
        std::vector<std::string> refuse;
        if (batch > 1) refuse.push_back("--batch (several sessions)");
        if (vision) refuse.push_back("--vision");
        if (ckpt_arg > 0 || !ckpt_dir_arg.empty()) refuse.push_back("--ckpt / --ckpt-dir");
        if (expert_prefetch_arg > 0 || env_on("STRATA_Q36_EXPERT_PREFETCH")) refuse.push_back("--expert-prefetch");
        for (const char* name : {"STRATA_Q36_INTERLEAVE", "STRATA_IGPU_EXPERTS", "STRATA_Q36_STRICT", "STRATA_Q36_LEND", "STRATA_Q36_KV_LAZY"})
            if (env_on(name)) refuse.push_back(name);
        if (!ctx_given) ctx = 8192;
        if (!refuse.empty()) {
            for (const std::string& r : refuse) std::fprintf(stderr, "strata-q36: qwen4exp does not support %s yet\n", r.c_str());
            return 2;
        }
    }
    Engine E;
    E.use_graph = graph;
    if (chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        const size_t fr_raw = fr;   // before the packed Q8_0 copies count as given back
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += std::get<2>(pk);
        fr += packed;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30);
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * (double) (1ull << 30));
        chunk = fits ? 512 : 2048;
        const double GiB = (double) (1ull << 30);
        if (fits && expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
            // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
            // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
            // With several slots a long prompt would hold the other slots' windows for a whole chunk: 1024 at most there.
            // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
            // every expert and the 0.77 GiB reserve, or place_experts gives the packed decode copies back - slower decode - or goes hybrid)
            const int ns = std::max(1, batch);
            const double kv_one = 45056.0, kv_shared = 5120.0;   // per cell: a session's K / V, and the fp16 copies the prompt attention keeps
            const double sess_extra = std::max(0.0, (double) ctx * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
            const int cap = ns > 1 ? 1024 : 4096;
            for (int c : {4096, 2048, 1024})
                if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {   // (no give-back of the packed decode copies for a bigger chunk)
                    chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("STRATA_Q36_CHUNK")) chunk = std::max(256, std::min(4096, std::atoi(cv)));   // force a chunk (512: the old default)
        if (std::getenv("STRATA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "strata-q36: chunk rule: free %.2f GiB (raw %.2f, with %.2f packed), main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, fr_raw / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0, chunk);
    }
    if (att_scores_m > 0) E.kAttScoreFloats = (size_t) att_scores_m << 20;
    E.ckpt_max = std::max(0, std::min(ckpt_arg, 16));
    E.cpu_experts = std::max(0, cpu_experts_arg);
    if (expert_prefetch_arg < 0)   // no flag: the environment decides; an explicit 0 stays off
        if (const char* pf_env = std::getenv("STRATA_Q36_EXPERT_PREFETCH")) expert_prefetch_arg = std::atoi(pf_env);
    const char* strict_env = std::getenv("STRATA_Q36_STRICT");
    E.strict = strict_env != nullptr && std::string(strict_env) != "0";
    E.strict_gpu_wanted = E.strict && std::string(strict_env) != "cpu";
    if (const char* il = std::getenv("STRATA_Q36_INTERLEAVE")) E.interleave = std::string(il) != "0";
    E.pf_n = E.strict && !E.strict_gpu_wanted ? 0 : std::max(0, std::min(expert_prefetch_arg, 8));
    if (const char* lead = std::getenv("STRATA_Q36_PF_LEAD")) E.pf_lead = std::atoi(lead) == 2 ? 2 : 1;
    if (vram_reserve_arg >= 0) {
        E.vram_reserve_mib = vram_reserve_arg;
        E.vram_reserve_set = true;
    }
    E.ckpt_token = ckpt_token_arg;
    if (mmq_group_arg > 0) E.mmq_group = mmq_group_arg;
    E.lend = std::getenv("STRATA_Q36_LEND") != nullptr && std::string(std::getenv("STRATA_Q36_LEND")) != "0";
    if (const char* lazy = std::getenv("STRATA_Q36_KV_LAZY")) {
        E.kv_lazy = lazy[0] != '0' && batch <= 1;
        if (const char* tier = std::getenv("STRATA_Q36_KV_TIER")) E.kv_tier = std::max<long long>(256, std::atoll(tier));
        if (E.kv_lazy) std::fprintf(stderr, "strata-q36: lazy K/V cache: pages follow the position, the experts' slots leave room for %lld cells\n", (long long) E.kv_tier);
    }
    E.init(m, ctx, chunk, batch, vision);
    if (!place_experts(m, E, expert_vram, cpu_threads, hybrid_rows, expert_slots, err)) {
        std::fprintf(stderr, "strata-q36: %s\n", err.c_str());
        return 1;
    }
    repack_iq3s_gate_up(m, E.cpu_expert_count());
    setup_strict(m, E);
    E.ckpt_dir = ckpt_dir_arg;
    {
        // the model file and the engine build and cache format
        std::error_code ec;
        const auto size = (uint64_t) std::filesystem::file_size(model, ec);
        const auto when = (int64_t) std::filesystem::last_write_time(model, ec).time_since_epoch().count();
        const std::string build = std::string(__DATE__) + __TIME__;
        uint64_t h = E.fnv(&size, sizeof size);
        h = E.fnv(&when, sizeof when, h);
        h = E.fnv(build.data(), build.size(), h);
        const char* experts_used = std::getenv(strata::core::kExpertsUsedEnv);
        if (experts_used != nullptr && *experts_used != '\0') h = E.fnv(&m.top_k, sizeof m.top_k, h);   // a state made with fewer experts must not load into a run with another count
        const int64_t shape[5] = {kv_q8 ? 1 : 0, m.g.head_dim, m.g.n_head_kv, m.g.n_layers, (int64_t) E.ctx};
        E.ckpt_sig = E.fnv(shape, sizeof shape, h);
    }
    E.ckpt_load_all();
    struct Report {
        Engine& E;
        ~Report() {
            if (E.verify_k) std::fprintf(stderr, "strata-q36 VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.ov.verify)
                std::fprintf(stderr, "strata-q36 VERIFY_OVERLAP: %lld comparisons, %lld mismatches\n", E.ov_v_calls, E.ov_v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "strata-q36 VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu + E.hy_igpu;
            std::fprintf(stderr, "strata-q36: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
            if (E.pf_n > 0)
                std::fprintf(stderr, "strata-q36: expert prefetch: %lld of %lld entries of the layers that had a guess were computed "
                             "from the ring (%.1f%%); %lld layers were late, %d of %d guesses in use at the end\n", E.pf_hits,
                             E.pf_entries, E.pf_entries ? 100.0 * (double) E.pf_hits / (double) E.pf_entries : 0.0,
                             E.pf_late_total, E.pf_use, E.pf_n);
            std::fprintf(stderr, "strata-q36: CPU path ms: router wait %.0f, job building %.0f, gate/up %.0f, quantize %.0f, "
                         "down %.0f; %lld expert weight sets read\n", E.hy_wait_ms, E.hy_prep_ms, E.pool->ms_multi_gu, E.pool->ms_multi_q,
                         E.pool->ms_multi_down, E.hy_jobs);
            if (E.igpu) {
                const strata::kernels::igpu::Stats s = E.igpu->stats();
                std::fprintf(stderr, "strata-q36: iGPU experts: %lld batch entries in %lld calls, %.0f ms on the worker, the CPU "
                             "side waited %.0f ms for it\n", s.entries, s.calls, s.compute_ms, s.wait_ms);
            }
        }
    } report{E};
    if (const char* tr = std::getenv("STRATA_ROUTE_TRACE")) route_trace = std::fopen(tr, "wb");
    E.reset();
    E.mtp_d = m.has_mtp ? mtp_d : 0;
    if (const char* w = std::getenv("STRATA_Q36_WARM")) E.warm_kib = (size_t) std::max(0, std::atoi(w));
    E.chain_device = std::getenv("STRATA_Q36_CHAIN_DEV") != nullptr && std::string(std::getenv("STRATA_Q36_CHAIN_DEV")) != "0";
    if (const char* a = std::getenv("STRATA_Q36_ATTN_AHEAD")) E.attn_ahead = std::atoi(a) == 16 ? 16 : 8;
    E.head2_init();
    E.mtp_adapt = std::getenv("STRATA_Q36_MTP_ADAPT") != nullptr && std::string(std::getenv("STRATA_Q36_MTP_ADAPT")) != "0";
    if (E.mtp_adapt && E.mtp_d > 1) std::fprintf(stderr, "strata-q36: adaptive draft depth: one draft after a step whose first draft failed\n");
    if (draft_vocab < 0 && std::getenv("STRATA_Q36_DRAFT_VOCAB") != nullptr) draft_vocab = std::atoi(std::getenv("STRATA_Q36_DRAFT_VOCAB"));
    E.draft_n = std::max(0, draft_vocab);
    E.bmtp = (batch_mtp || (std::getenv("STRATA_BATCH_MTP") != nullptr && std::string(std::getenv("STRATA_BATCH_MTP")) != "0")) && E.n_sess > 1 && E.mtp_d > 0;
    if (batch_mtp && !E.bmtp) std::fprintf(stderr, "strata-q36: --batch-mtp needs --batch N (2 or more) and --mtp N: ignored\n");
    if (warm) E.warmup();
    if (serve_mode) return serve(E);
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
        }
        return 0;
    }
    if (!cases_file.empty()) {
        std::ifstream in(cases_file);
        if (!in || dump_full.empty() || dump_full == cases_file) { std::fprintf(stderr, "strata-q36: --cases needs a readable file and a different --dump-full-logits file\n"); return 2; }
        FILE* out = std::fopen(dump_full.c_str(), "wb");
        if (out == nullptr) { std::fprintf(stderr, "strata-q36: cannot write %s\n", dump_full.c_str()); return 2; }
        bool write_ok = true;
        std::vector<float> lg;
        std::string line;
        int done = 0;
        while (std::getline(in, line)) {
            const size_t bar = line.find('|');
            const std::vector<int32_t> case_prompt = parse_ids(line.substr(0, bar).c_str());
            const std::vector<int32_t> case_forced = bar == std::string::npos ? std::vector<int32_t>() : parse_ids(line.substr(bar + 1).c_str());
            if (case_prompt.empty()) continue;
            if ((int64_t) (case_prompt.size() + case_forced.size() + 1) > E.ctx) {
                std::fprintf(stderr, "strata-q36: case %d does not fit the context (%d)\n", done + 1, E.ctx);
                std::fclose(out);
                return 2;
            }
            E.reset();
            E.process(case_prompt.data(), (int64_t) case_prompt.size(), [](int64_t) {});
            const size_t steps = case_forced.size() + 1;
            for (size_t i = 0; i < steps; ++i) {
                E.greedy();
                E.host_logits(lg);
                write_ok = std::fwrite(lg.data(), 4, lg.size(), out) == lg.size() && write_ok;
                if (i + 1 == steps) break;
                const int32_t next_token = case_forced[i];
                E.process(&next_token, 1, [](int64_t) {});
            }
            std::fprintf(stderr, "strata-q36: case %d: %zu prompt tokens, %zu positions\n", ++done, case_prompt.size(), steps);
        }
        write_ok = std::fclose(out) == 0 && write_ok;
        if (!write_ok) { std::fprintf(stderr, "strata-q36: writing %s failed\n", dump_full.c_str()); return 1; }
        return 0;
    }
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "strata-q36: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    if (!emb_file.empty()) {
        if (!vision) { std::fprintf(stderr, "strata-q36: --emb needs --vision\n"); return 2; }
        ImgReq ir;
        const std::string ve = build_images(emb_file, prompt, m.g.n_embd, {}, ir);
        if (!ve.empty()) { std::fprintf(stderr, "strata-q36: %s\n", ve.c_str()); return 2; }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "strata-q36: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            const int depth = E.mtp_depth();
            const int a = E.spec_step(nx, fix, depth, drafts, picks);
            E.mtp_note(a, depth);
            offered += depth;
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}
