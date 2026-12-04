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
