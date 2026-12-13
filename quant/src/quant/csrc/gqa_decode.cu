// Split-KV GQA batch-1 attention decode kernel over a fixed-capacity static KV cache.
// Reads live KV length directly from a GPU 1-element int64 tensor so CUDA Graph replays
// observe growing sequence lengths without changing cache tensor addresses or passing padding masks.
// Templates both head_dim and GQA group_size so accumulator/query fragments stay in registers.
#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kSplits = 32;
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;

template <typename scalar_t, int V>
struct alignas(sizeof(scalar_t) * V) VecPack {
    scalar_t vals[V];
};

template <typename scalar_t, int D, int G>
__global__ void gqa_splitk_stage1_generic(
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k_cache,
    const scalar_t* __restrict__ v_cache,
    const int64_t* __restrict__ live_len_ptr,
    float* __restrict__ partial_ml,
    float* __restrict__ partial_o,
    int64_t capacity,
    float scale) {
    constexpr int V = D / 32;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int q_base = kv_head * G;

    int64_t live_len = *live_len_ptr;
    if (live_len < 0) live_len = 0;
    if (live_len > capacity) live_len = capacity;

    const int64_t per_split = (live_len + kSplits - 1) / kSplits;
    const int64_t t_start = static_cast<int64_t>(split) * per_split;
    const int64_t t_end = min(t_start + per_split, live_len);

    float q_reg[G][V];
    float m_w[G];
    float l_w[G];
    float o_w[G][V];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const auto qp = *reinterpret_cast<const VecPack<scalar_t, V>*>(
            q + (q_base + g) * D + lane * V);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            q_reg[g][v] = static_cast<float>(qp.vals[v]);
            o_w[g][v] = 0.0f;
        }
        m_w[g] = -std::numeric_limits<float>::infinity();
        l_w[g] = 0.0f;
    }

    const scalar_t* k_head = k_cache + static_cast<int64_t>(kv_head) * capacity * D;
    const scalar_t* v_head = v_cache + static_cast<int64_t>(kv_head) * capacity * D;
    const float scale_log2 = scale * kLog2E;

    for (int64_t t = t_start + warp; t < t_end; t += kWarps) {
        const auto kp = *reinterpret_cast<const VecPack<scalar_t, V>*>(k_head + t * D + lane * V);
        const auto vp = *reinterpret_cast<const VecPack<scalar_t, V>*>(v_head + t * D + lane * V);
        float k_val[V], v_val[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            k_val[v] = static_cast<float>(kp.vals[v]);
            v_val[v] = static_cast<float>(vp.vals[v]);
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int v = 0; v < V; ++v) dot += q_reg[g][v] * k_val[v];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, off);
            }
            const float score = dot * scale_log2;
            const float m_old = m_w[g];
            const float m_new = fmaxf(m_old, score);
            const float alpha = (l_w[g] > 0.0f) ? exp2f(m_old - m_new) : 0.0f;
            const float beta = exp2f(score - m_new);
            m_w[g] = m_new;
            l_w[g] = l_w[g] * alpha + beta;
            #pragma unroll
            for (int v = 0; v < V; ++v) o_w[g][v] = o_w[g][v] * alpha + beta * v_val[v];
        }
    }

    __shared__ float smem_m[kWarps];
    __shared__ float smem_l[kWarps];
    __shared__ float smem_o[kWarps][D];

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            smem_m[warp] = m_w[g] * kLn2;
            smem_l[warp] = l_w[g];
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) smem_o[warp][lane * V + v] = o_w[g][v];
        __syncthreads();

        if (warp == 0) {
            float m_blk = -std::numeric_limits<float>::infinity();
            for (int w = 0; w < kWarps; ++w) {
                if (smem_l[w] > 0.0f) m_blk = fmaxf(m_blk, smem_m[w]);
            }
            float l_blk = 0.0f;
            float w_scale[kWarps];
            for (int w = 0; w < kWarps; ++w) {
                if (smem_l[w] > 0.0f) {
                    const float ws = expf(smem_m[w] - m_blk);
                    w_scale[w] = ws;
                    l_blk += smem_l[w] * ws;
                } else {
                    w_scale[w] = 0.0f;
                }
            }
            float o_blk[V];
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                float acc = 0.0f;
                for (int w = 0; w < kWarps; ++w) acc += w_scale[w] * smem_o[w][lane * V + v];
                o_blk[v] = acc;
            }
            const int64_t idx = static_cast<int64_t>(q_base + g) * kSplits + split;
            if (lane == 0) {
                partial_ml[idx * 2] = m_blk;
                partial_ml[idx * 2 + 1] = l_blk;
            }
            float* dst = partial_o + idx * D + lane * V;
            #pragma unroll
            for (int v = 0; v < V; ++v) dst[v] = o_blk[v];
        }
        __syncthreads();
    }
}

// Fast 128-dim path: 16 threads per KV token (V = 8 -> single 128-bit LDG.E.128 load!),
// compile-time G keeps q_reg and o_w strictly in registers.
template <typename scalar_t, int G>
__global__ void gqa_splitk_stage1_d128(
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k_cache,
    const scalar_t* __restrict__ v_cache,
    const int64_t* __restrict__ live_len_ptr,
    float* __restrict__ partial_ml,
    float* __restrict__ partial_o,
    int64_t capacity,
    float scale) {
    constexpr int D = 128;
    constexpr int V = 8;
    constexpr int kSubWarps = kThreads / 16;  // 16 sub-warps per block
    const int tid = threadIdx.x;
    const int sub = tid >> 4;
    const int sub_lane = tid & 15;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int q_base = kv_head * G;

    int64_t live_len = *live_len_ptr;
    if (live_len < 0) live_len = 0;
    if (live_len > capacity) live_len = capacity;

    const int64_t per_split = (live_len + kSplits - 1) / kSplits;
    const int64_t t_start = static_cast<int64_t>(split) * per_split;
    const int64_t t_end = min(t_start + per_split, live_len);

    float q_reg[G][V];
    float m_w[G];
    float l_w[G];
    float o_w[G][V];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const auto qp = *reinterpret_cast<const VecPack<scalar_t, V>*>(
            q + (q_base + g) * D + sub_lane * V);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            q_reg[g][v] = static_cast<float>(qp.vals[v]);
            o_w[g][v] = 0.0f;
        }
        m_w[g] = -std::numeric_limits<float>::infinity();
        l_w[g] = 0.0f;
    }

    const scalar_t* k_head = k_cache + static_cast<int64_t>(kv_head) * capacity * D;
    const scalar_t* v_head = v_cache + static_cast<int64_t>(kv_head) * capacity * D;
    const float scale_log2 = scale * kLog2E;
    const unsigned sub_mask = (sub & 1) ? 0xffff0000u : 0x0000ffffu;

    for (int64_t t = t_start + sub; t < t_end; t += kSubWarps) {
        const auto kp = *reinterpret_cast<const VecPack<scalar_t, V>*>(k_head + t * D + sub_lane * V);
        const auto vp = *reinterpret_cast<const VecPack<scalar_t, V>*>(v_head + t * D + sub_lane * V);
        float k_val[V], v_val[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            k_val[v] = static_cast<float>(kp.vals[v]);
            v_val[v] = static_cast<float>(vp.vals[v]);
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int v = 0; v < V; ++v) dot += q_reg[g][v] * k_val[v];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(sub_mask, dot, off, 16);
            }
            const float score = dot * scale_log2;
            const float m_old = m_w[g];
            const float m_new = fmaxf(m_old, score);
            const float alpha = (l_w[g] > 0.0f) ? exp2f(m_old - m_new) : 0.0f;
            const float beta = exp2f(score - m_new);
            m_w[g] = m_new;
            l_w[g] = l_w[g] * alpha + beta;
            #pragma unroll
            for (int v = 0; v < V; ++v) o_w[g][v] = o_w[g][v] * alpha + beta * v_val[v];
        }
    }

    __shared__ float smem_m[kSubWarps];
    __shared__ float smem_l[kSubWarps];
    __shared__ float smem_o[kSubWarps][D];

    const int lane = tid & 31;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (sub_lane == 0) {
            smem_m[sub] = m_w[g] * kLn2;
            smem_l[sub] = l_w[g];
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) smem_o[sub][sub_lane * V + v] = o_w[g][v];
        __syncthreads();

        if (tid < 32) {
            float m_blk = -std::numeric_limits<float>::infinity();
            for (int s = 0; s < kSubWarps; ++s) {
                if (smem_l[s] > 0.0f) m_blk = fmaxf(m_blk, smem_m[s]);
            }
            float l_blk = 0.0f;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int s = 0; s < kSubWarps; ++s) {
                if (smem_l[s] > 0.0f) {
                    const float ws = expf(smem_m[s] - m_blk);
                    l_blk += smem_l[s] * ws;
                    acc0 += ws * smem_o[s][lane * 4 + 0];
                    acc1 += ws * smem_o[s][lane * 4 + 1];
                    acc2 += ws * smem_o[s][lane * 4 + 2];
                    acc3 += ws * smem_o[s][lane * 4 + 3];
                }
            }
            const int64_t idx = static_cast<int64_t>(q_base + g) * kSplits + split;
            if (lane == 0) {
                partial_ml[idx * 2] = m_blk;
                partial_ml[idx * 2 + 1] = l_blk;
            }
            float* dst = partial_o + idx * D + lane * 4;
            dst[0] = acc0;
            dst[1] = acc1;
            dst[2] = acc2;
            dst[3] = acc3;
        }
        __syncthreads();
    }
}

template <typename scalar_t, int D>
__global__ void gqa_splitk_stage2_kernel(
    const float* __restrict__ partial_ml,
    const float* __restrict__ partial_o,
    scalar_t* __restrict__ out,
    int64_t h_q) {
    constexpr int V = D / 32;
    const int head = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x;
    if (head >= h_q) return;

    const int64_t base = static_cast<int64_t>(head) * kSplits;
    float m_tot = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < kSplits; ++s) {
        const float l_s = partial_ml[(base + s) * 2 + 1];
        if (l_s > 0.0f) m_tot = fmaxf(m_tot, partial_ml[(base + s) * 2]);
    }
    float l_tot = 0.0f;
    float o_tot[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) o_tot[v] = 0.0f;

    for (int s = 0; s < kSplits; ++s) {
        const float l_s = partial_ml[(base + s) * 2 + 1];
        if (l_s > 0.0f) {
            const float w = expf(partial_ml[(base + s) * 2] - m_tot);
            l_tot += l_s * w;
            const float* src = partial_o + (base + s) * D + lane * V;
            #pragma unroll
            for (int v = 0; v < V; ++v) o_tot[v] += w * src[v];
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    VecPack<scalar_t, V> pack;
    #pragma unroll
    for (int v = 0; v < V; ++v) pack.vals[v] = static_cast<scalar_t>(o_tot[v] * inv_l);
    *reinterpret_cast<VecPack<scalar_t, V>*>(out + static_cast<int64_t>(head) * D + lane * V) = pack;
}

template <typename scalar_t, int D, int G>
void launch_typed_group(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                        const torch::Tensor& live_len, torch::Tensor& partial_ml, torch::Tensor& partial_o,
                        torch::Tensor& out, int64_t h_q, int64_t h_kv, int64_t capacity, float scale,
                        cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>(h_kv), static_cast<unsigned int>(kSplits));
    if constexpr (D == 128) {
        gqa_splitk_stage1_d128<scalar_t, G><<<grid, kThreads, 0, stream>>>(
            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
            live_len.data_ptr<int64_t>(), partial_ml.data_ptr<float>(), partial_o.data_ptr<float>(),
            capacity, scale);
    } else {
        gqa_splitk_stage1_generic<scalar_t, D, G><<<grid, kThreads, 0, stream>>>(
            q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
            live_len.data_ptr<int64_t>(), partial_ml.data_ptr<float>(), partial_o.data_ptr<float>(),
            capacity, scale);
    }
    gqa_splitk_stage2_kernel<scalar_t, D><<<static_cast<unsigned int>(h_q), 32, 0, stream>>>(
        partial_ml.data_ptr<float>(), partial_o.data_ptr<float>(), out.data_ptr<scalar_t>(), h_q);
}

template <typename scalar_t, int D>
void launch_splitk(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                   const torch::Tensor& live_len, torch::Tensor& partial_ml, torch::Tensor& partial_o,
                   torch::Tensor& out, int64_t h_q, int64_t h_kv, int64_t capacity, float scale,
                   cudaStream_t stream) {
    const int64_t group = h_q / h_kv;
    switch (group) {
        case 1: launch_typed_group<scalar_t, D, 1>(q, k, v, live_len, partial_ml, partial_o, out, h_q, h_kv, capacity, scale, stream); break;
        case 2: launch_typed_group<scalar_t, D, 2>(q, k, v, live_len, partial_ml, partial_o, out, h_q, h_kv, capacity, scale, stream); break;
        case 4: launch_typed_group<scalar_t, D, 4>(q, k, v, live_len, partial_ml, partial_o, out, h_q, h_kv, capacity, scale, stream); break;
        default:
            TORCH_CHECK(false, "unsupported GQA group size ", group, " (expected 1, 2, or 4)");
    }
}

}  // namespace

torch::Tensor gqa_decode_attention(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& live_len,
    double scale) {
    TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() && live_len.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(q.device() == k_cache.device() && q.device() == v_cache.device() && q.device() == live_len.device(),
                "all inputs must reside on the same CUDA device");
    TORCH_CHECK(q.scalar_type() == torch::kHalf || q.scalar_type() == torch::kBFloat16,
                "q must be float16 or bfloat16");
    TORCH_CHECK(k_cache.scalar_type() == q.scalar_type() && v_cache.scalar_type() == q.scalar_type(),
                "k_cache and v_cache must match q dtype");
    TORCH_CHECK(live_len.scalar_type() == torch::kLong && live_len.numel() == 1 && live_len.is_contiguous(),
                "live_len must be a contiguous 1-element int64 CUDA tensor");
    TORCH_CHECK(q.dim() == 4 && k_cache.dim() == 4 && v_cache.dim() == 4, "expected 4D tensors");
    TORCH_CHECK(q.size(0) == 1 && k_cache.size(0) == 1 && v_cache.size(0) == 1 && q.size(2) == 1,
                "batch size and query sequence length must be 1");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous(),
                "q, k_cache, and v_cache must be contiguous");
    const int64_t h_q = q.size(1);
    const int64_t h_kv = k_cache.size(1);
    const int64_t capacity = k_cache.size(2);
    const int64_t head_dim = q.size(3);
    TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "k_cache and v_cache shapes must match");
    TORCH_CHECK(k_cache.size(3) == head_dim, "cache head dimension must match q");
    TORCH_CHECK(capacity > 0, "cache capacity must be positive");
    TORCH_CHECK(h_kv > 0 && h_q >= h_kv && h_q % h_kv == 0, "h_q must be a multiple of h_kv");
    TORCH_CHECK(head_dim == 32 || head_dim == 64 || head_dim == 128 || head_dim == 256,
                "head_dim must be 32, 64, 128, or 256, got ", head_dim);
    // Each vectorized input load uses D / 32 elements, or eight for the D=128 specialization.
    const auto alignment = (head_dim == 128 ? 8 : head_dim / 32) * q.element_size();
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % alignment == 0 &&
                reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % alignment == 0 &&
                reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % alignment == 0,
                "q, k_cache, and v_cache must be aligned to ", alignment, " bytes");

    const c10::cuda::CUDAGuard guard(q.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto out = torch::empty({1, 1, h_q, head_dim}, q.options());
    auto partial_ml = torch::empty({h_q, kSplits, 2}, q.options().dtype(torch::kFloat));
    auto partial_o = torch::empty({h_q, kSplits, head_dim}, q.options().dtype(torch::kFloat));
    const float fscale = static_cast<float>(scale);

    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "gqa_decode_attention", [&] {
        switch (head_dim) {
            case 32:
                launch_splitk<scalar_t, 32>(q, k_cache, v_cache, live_len, partial_ml, partial_o, out,
                                            h_q, h_kv, capacity, fscale, stream);
                break;
            case 64:
                launch_splitk<scalar_t, 64>(q, k_cache, v_cache, live_len, partial_ml, partial_o, out,
                                            h_q, h_kv, capacity, fscale, stream);
                break;
            case 128:
                launch_splitk<scalar_t, 128>(q, k_cache, v_cache, live_len, partial_ml, partial_o, out,
                                             h_q, h_kv, capacity, fscale, stream);
                break;
            case 256:
                launch_splitk<scalar_t, 256>(q, k_cache, v_cache, live_len, partial_ml, partial_o, out,
                                             h_q, h_kv, capacity, fscale, stream);
                break;
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gqa_decode_attention", &gqa_decode_attention,
          "Graph-safe Split-KV GQA batch-1 decode attention reading live_len from a CUDA int64 tensor",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("live_len"), py::arg("scale"));
}
