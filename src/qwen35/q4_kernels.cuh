// Kernels of the Qwen4-35B-A3B path (GGUF architecture qwen4exp): the gated residual of four streams and the
// n-gram embedding module.  Included inside the engine's anonymous namespace, after block_sum / silu / sigm.
//
// The residual of a token is hc streams of n floats, stream-major: xr[(t * hc + s) * n + i].
#pragma once

/// xr[t][s] = x[t] for every stream: the residual starts as hc copies of the embedding.
__global__ void k_q4_init(const float* x, float* xr, int n, int hc) {
    const float* xt = x + (size_t) blockIdx.x * n;
    float* rt = xr + (size_t) blockIdx.x * hc * n;
    for (int s = 0; s < hc; ++s)
        for (int i = threadIdx.x; i < n; i += blockDim.x) rt[(size_t) s * n + i] = xt[i];
}

/// Grouped RMS norm: out[t][s][i] = rms(x[t][s]) * gamma[s * n + i], one block per (stream, token); in place is allowed.
__global__ void k_q4_norm(const float* x, const float* gamma, float* out, int n, int hc, float eps) {
    __shared__ float sh[kThreads];
    const size_t row = (size_t) blockIdx.y * hc + blockIdx.x;
    const float* xr = x + row * n;
    float* yr = out + row * n;
    const float* g = gamma + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * g[i];
}

/// The two parts of the down projection: lo = silu(v / hc) for the first `lr` columns of a row of `ld` values,
/// inj = v / hc for the last `hc` (none when hc is 0).
__global__ void k_q4_lo(const float* v, int ld, float* lo, float* inj, int lr, int hc, float scale, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (lr + hc) * T) return;
    const int t = i / (lr + hc), j = i % (lr + hc);
    const float a = v[(size_t) t * ld + j] * scale;
    if (j < lr) lo[(size_t) t * lr + j] = a / (1.0f + expf(-a));
    else inj[(size_t) t * hc + (j - lr)] = a;
}

/// out[t][i] = (1 / hc) sum over the streams of xn[t][s][i] * sigmoid(gate[t][s][i]): the block's input.
__global__ void k_q4_mix(const float* xn, const float* gate, float* out, int n, int hc) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) {
            const size_t k = (t * hc + s) * n + i;
            acc += xn[k] * (1.0f / (1.0f + expf(-gate[k])));
        }
        out[t * n + i] = acc / (float) hc;
    }
}

/// xr[t][s][i] += y[t][i] * 2 * sigmoid(inj[t][s]): the block's output back into every stream.
__global__ void k_q4_combine(float* xr, const float* y, const float* inj, int n, int hc) {
    const size_t t = blockIdx.x;
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f / (1.0f + expf(-inj[t * hc + s]));
        for (int i = threadIdx.x; i < n; i += blockDim.x) xr[(t * hc + s) * n + i] += y[t * n + i] * w;
    }
}

/// k_q4_combine followed by k_q4_norm of the same rows: one block per (stream, token), the sums run in the same order as in the two kernels.
__global__ void k_q4_combine_norm(float* xr, const float* y, const float* inj, const float* gamma, float* out, int n, int hc, float eps) {
    __shared__ float sh[kThreads];
    const size_t t = blockIdx.y;
    const int stream = blockIdx.x;
    const size_t row = t * hc + stream;
    const float w = 2.0f / (1.0f + expf(-inj[t * hc + stream]));
    float* xrow = xr + row * n;
    const float* g = gamma + (size_t) stream * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        xrow[i] += y[t * n + i] * w;
        s += xrow[i] * xrow[i];
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[row * n + i] = xrow[i] * r * g[i];
}

/// The MoE block's output of one token (k_moe_out without the residual add): out = sum_k w_k part_k + sigmoid(sgate) * shared.
__global__ void k_q4_moe_sum(float* out, const float* parts, const int32_t* prow, const float* wts, int K_, const float* shared,
                             const float* sgate, int sg_stride, int n) {
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    if (threadIdx.x < K_) pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        out[(size_t) t * n + i] = acc;
    }
}

/// The n-gram module's gate per (token, stream): sigmoid(sgn(s) sqrt(max(|s|, 1e-6))) with s = key . query / sqrt(n).
__global__ void k_q4_ple_gate(const float* key, const float* query, float* gate, int n, int hc) {
    __shared__ float sh[kThreads];
    const size_t row = (size_t) blockIdx.y * hc + blockIdx.x;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += key[row * n + i] * query[row * n + i];
    s = block_sum(s, sh);
    if (threadIdx.x != 0) return;
    s /= sqrtf((float) n);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
    gate[row] = 1.0f / (1.0f + expf(-sgn * mag));
}

/// gated[t][s][i] = value[t][i] * gate[t][s]: the value row of a token broadcast over the streams.
__global__ void k_q4_ple_gated(const float* value, const float* gate, float* gated, int n, int hc) {
    const size_t t = blockIdx.x;
    for (int s = 0; s < hc; ++s) {
        const float g = gate[t * hc + s];
        for (int i = threadIdx.x; i < n; i += blockDim.x) gated[(t * hc + s) * n + i] = value[t * n + i] * g;
    }
}

/// The depthwise causal convolution of the n-gram module, taps `dil` tokens apart, then SiLU:
///   out[t][c] = silu(sum_k w[c][k] * X[t - (kern - 1 - k) * dil][c]),  X = the (kern - 1) * dil rows of `hist`, then `cur`.
__global__ void k_q4_ple_conv(const float* hist, const float* cur, const float* w, float* out, int T, int C, int kern, int dil) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) T * C) return;
    const int t = (int) (idx / C), c = (int) (idx % C);
    const int rows = (kern - 1) * dil;
    float acc = 0.f;
    for (int k = 0; k < kern; ++k) {
        const int j = t - (kern - 1 - k) * dil;   // a row of `cur` when >= 0, else of `hist` (rows - |j|)
        const float v = j >= 0 ? cur[(size_t) j * C + c] : hist[(size_t) (rows + j) * C + c];
        acc += w[(size_t) c * kern + k] * v;
    }
    out[idx] = acc / (1.0f + expf(-acc));
}

/// xr += gated + conv: the module's two parts added to every stream (n is the length of both: T * hc * n values).
__global__ void k_q4_ple_add(float* xr, const float* gated, const float* conv, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) xr[i] += gated[i] + conv[i];
}

/// The history after `keep` more rows: new[r] = S[keep + r] where S is `rows` rows of `hist` followed by the rows of `cur`.
__global__ void k_q4_ple_hist(const float* hist, const float* cur, float* out, int keep, int C, int rows) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) rows * C) return;
    const int r = (int) (idx / C), c = (int) (idx % C);
    const int j = keep + r;
    out[idx] = j < rows ? hist[(size_t) j * C + c] : cur[(size_t) (j - rows) * C + c];
}

/// The MTP block's input rows of stream `s`: row t = [e[t] | h[t][s]], each of n values (2 n per row).
__global__ void k_q4_cat(const float* e, const float* h, float* out, int n, int hc, int s) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[t * 2 * n + i] = e[t * n + i];
        out[t * 2 * n + n + i] = h[(t * hc + s) * n + i];
    }
}

/// xr[t][s] = y[t]: one stream's rows written into the residual.
__global__ void k_q4_put(const float* y, float* xr, int n, int hc, int s) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[(t * hc + s) * n + i] = y[t * n + i];
}

// ------------------------------------------------------------------------------------------------ sparse attention
// A full-attention layer of qwen4exp scores blocks of `kp` cells with an indexer and attends to the best `top` blocks plus the
// cells of the unfinished block.  For a query of rank r: nv = (r + 1) / kp finished blocks are visible, n_tail = (r + 1) % kp
// cells (r, r - 1, ...) form the tail.  A block's key is the mean of its raw indexer keys, RMS-normed and rotated to the rank of
// its first cell; the score is the sum over the indexer heads of relu(q . key), over sqrt(head width).  With nv <= top every
// block is taken, so the attention is the dense one.  Everything reads the first rank from a device scalar (graph-safe).

/// NEOX rotation of the first n_rot values of a row of `n` (the engine's text positions): pairs (i, i + n_rot / 2).
__device__ __forceinline__ float q4_rope(const float* buf, int i, int n_rot, float pos, float base) {
    const int half = n_rot / 2;
    if (i >= n_rot) return buf[i];
    const int p = i < half ? i : i - half;
    const float theta = pos * powf(base, -2.0f * (float) p / (float) n_rot);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    return i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
}

/// The raw indexer keys of T rows into the cache rows of their cells.
__global__ void k_q4_ik_store(const float* k, __half* ik, const int32_t* pos0, int id) {
    const size_t cell = (size_t) *pos0 + blockIdx.x;
    for (int i = threadIdx.x; i < id; i += blockDim.x) ik[cell * id + i] = __float2half(k[(size_t) blockIdx.x * id + i]);
}

/// The pooled keys of the blocks that the T rows from *pos0 finish: block b = *pos0 / kp + blockIdx.x, finished when its last
/// cell is among the rows.  block of `id` threads.
__global__ void k_q4_pool(const __half* ik, __half* ipool, const float* nw, const int32_t* pos0, int T, int id, int kp, float eps,
                          float base, int n_rot) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int b = *pos0 / kp + blockIdx.x;
    if (kp * b + kp - 1 > *pos0 + T - 1) return;
    const int i = threadIdx.x;
    float v = 0.f;
    if (i < id) {
        for (int j = 0; j < kp; ++j) v += __half2float(ik[(size_t) (kp * b + j) * id + i]);
        v /= (float) kp;
    }
    const float s = block_sum(v * v, sh);
    const float r = rsqrtf(s / (float) id + eps);
    if (i < id) buf[i] = v * r * nw[i];
    __syncthreads();
    if (i < id) ipool[(size_t) b * id + i] = __float2half(q4_rope(buf, i, n_rot, (float) (kp * b), base));
}

/// The indexer queries of T rows: per head an RMS norm with its weights and the rotation to the row's rank.  grid (heads, T).
__global__ void k_q4_iq_prep(const float* q, const float* nw, float* out, const int32_t* pos0, int id, float eps, float base,
                             int n_rot) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const size_t row = (size_t) blockIdx.y * gridDim.x + blockIdx.x;
    const int i = threadIdx.x;
    const float v = i < id ? q[row * id + i] : 0.f;
    const float s = block_sum(v * v, sh);
    const float r = rsqrtf(s / (float) id + eps);
    if (i < id) buf[i] = v * r * nw[i];
    __syncthreads();
    if (i < id) out[row * id + i] = q4_rope(buf, i, n_rot, (float) (*pos0 + blockIdx.y), base);
}

/// Scores of the visible blocks of every row that has more than `top` of them.  grid (ceil(n_blocks / 128), T), block 128.
__global__ void k_q4_iscore(const float* q, const __half* ipool, float* score, const int32_t* pos0, int ih, int id, int kp, int top,
                            int n_blocks) {
    __shared__ float qs[8 * 128];
    const int t = blockIdx.y, b = blockIdx.x * 128 + threadIdx.x;
    const int nv = (*pos0 + t + 1) / kp;
    if (nv <= top) return;
    for (int i = threadIdx.x; i < ih * id; i += blockDim.x) qs[i] = q[(size_t) t * ih * id + i];
    __syncthreads();
    if (b >= nv) return;
    float key[128];
    for (int i = 0; i < id; ++i) key[i] = __half2float(ipool[(size_t) b * id + i]);
    float sum = 0.f;
    for (int h = 0; h < ih; ++h) {
        float d = 0.f;
        for (int i = 0; i < id; ++i) d += qs[h * id + i] * key[i];
        sum += fmaxf(d, 0.f);
    }
    score[(size_t) t * n_blocks + b] = sum / sqrtf((float) id);
}

/// An exclusive prefix sum over a block of 1024 threads; `sh` holds 32 ints, the total is returned in `total`.
__device__ __forceinline__ int q4_scan(int v, int* sh, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = sh[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        sh[lane] = w;
    }
    __syncthreads();
    const int before = warp > 0 ? sh[warp - 1] : 0;
    total = sh[31];
    const int ex = before + x - v;
    __syncthreads();
    return ex;
}

/// The blocks each row attends to: all of them (ascending) when it sees at most `top`, else the `top` best scores, ascending
/// (ties: the lower block first).  sel[t][0 .. top) = block ids, -1 after the last.  grid T, block 1024.
__global__ void k_q4_itop(const float* score, int32_t* sel, const int32_t* pos0, int kp, int top, int n_blocks) {
    __shared__ int sh[32];
    __shared__ int cnt_sh;
    const int t = blockIdx.x;
    const int nv = (*pos0 + t + 1) / kp;
    int32_t* out = sel + (size_t) t * top;
    if (nv <= top) {
        for (int i = threadIdx.x; i < top; i += blockDim.x) out[i] = i < nv ? i : -1;
        return;
    }
    const float* sc = score + (size_t) t * n_blocks;
    unsigned thr = 0;   // the top-th largest value, found bit by bit (the scores are not negative: their bits order like the floats)
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned cand = thr | (1u << bit);
        int c = 0;
        for (int b = threadIdx.x; b < nv; b += blockDim.x) c += __float_as_uint(sc[b]) >= cand;
        int total;
        q4_scan(c, sh, total);
        if (total >= top) thr = cand;
    }
    int gt = 0;
    for (int b = threadIdx.x; b < nv; b += blockDim.x) gt += __float_as_uint(sc[b]) > thr;
    int gt_total;
    q4_scan(gt, sh, gt_total);
    const int eq_take = top - gt_total;
    int written = 0, eq_seen = 0;
    for (int b0 = 0; b0 < nv; b0 += blockDim.x) {
        const int b = b0 + threadIdx.x;
        const unsigned u = b < nv ? __float_as_uint(sc[b]) : 0u;
        const int is_gt = b < nv && u > thr, is_eq = b < nv && u == thr;
        int eq_total;
        const int eq_before = q4_scan(is_eq, sh, eq_total);
        const int take = is_gt || (is_eq && eq_seen + eq_before < eq_take);
        int take_total;
        const int pos = q4_scan(take, sh, take_total);
        if (take) out[written + pos] = b;
        written += take_total;
        eq_seen += eq_total;
    }
    for (int i = written + threadIdx.x; i < top; i += blockDim.x) out[i] = -1;
}

/// The attention of one K / V head's query heads over the selected cells (online softmax over tiles of 256 cells), times the
/// sigmoid gate.  grid (T, HKV), block 256 (one thread per head dimension), head width 256.
__global__ void k_q4_sattn(const float* q, const float* gate, const uint8_t* kc, const uint8_t* vc, const int32_t* sel,
                           const int32_t* pos0, int H, int HKV, int ctx, float scale, bool q8, int top, int kp, float* att) {
    constexpr int HD = 256, G = 8;
    __shared__ float qs[G][HD], sc[G][256], sh[kThreads];
    __shared__ int cells[256];
    const int t = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    const int r = *pos0 + t;
    const int nv = (r + 1) / kp, n_tail = (r + 1) % kp, nsel = nv < top ? nv : top;
    const int total = nsel * kp + n_tail;
    const size_t row = kv_row_bytes(HD, q8);
    for (int g = 0; g < G; ++g) qs[g][d] = q[((size_t) t * H + (size_t) kvh * G + g) * HD + d] * scale;
    float acc[G], mx[G], sum[G];
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.f;
        mx[g] = -INFINITY;
        sum[g] = 0.f;
    }
    __syncthreads();
    for (int t0 = 0; t0 < total; t0 += 256) {
        const int j = t0 + d;
        int cell = -1;
        if (j < nsel * kp) cell = sel[(size_t) t * top + j / kp] * kp + j % kp;
        else if (j < total) cell = r - (j - nsel * kp);
        cells[d] = cell;
        float s[G];
        for (int g = 0; g < G; ++g) s[g] = 0.f;
        if (cell >= 0) {
            const uint8_t* krow = kc + ((size_t) kvh * ctx + cell) * row;
            for (int i = 0; i < HD; ++i) {
                const float kv = kv_load(krow, i, q8);
                for (int g = 0; g < G; ++g) s[g] += qs[g][i] * kv;
            }
        }
        for (int g = 0; g < G; ++g) sc[g][d] = cell >= 0 ? s[g] : -INFINITY;
        __syncthreads();
        for (int g = 0; g < G; ++g) {
            const float tile_max = block_max(sc[g][d], sh);
            const float new_max = fmaxf(mx[g], tile_max);
            const float corr = mx[g] == -INFINITY ? 0.f : expf(mx[g] - new_max);
            const float p = sc[g][d] == -INFINITY ? 0.f : expf(sc[g][d] - new_max);
            sc[g][d] = p;
            const float tile_sum = block_sum(p, sh);
            sum[g] = sum[g] * corr + tile_sum;
            acc[g] *= corr;
            mx[g] = new_max;
        }
        __syncthreads();
        for (int jj = 0; jj < 256; ++jj) {
            const int c = cells[jj];
            if (c < 0) continue;
            const float v = kv_load(vc + ((size_t) kvh * ctx + c) * row, d, q8);
            for (int g = 0; g < G; ++g) acc[g] += sc[g][jj] * v;
        }
        __syncthreads();
    }
    for (int g = 0; g < G; ++g) {
        const size_t o = ((size_t) t * H + (size_t) kvh * G + g) * HD + d;
        att[o] = acc[g] / sum[g] * (1.0f / (1.0f + expf(-gate[o])));
    }
}
