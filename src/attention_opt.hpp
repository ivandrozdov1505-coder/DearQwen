#pragma once
#include "math.hpp"
#include "threadpool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace dq_opt {

inline void f32_to_f16_row(const float* src, uint16_t* dst, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + j));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + j + 4));
        vst1q_u16(dst + j, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
    }
    for (; j < n; ++j) dst[j] = f32_to_f16(src[j]);
#else
    for (int j = 0; j < n; ++j) dst[j] = f32_to_f16(src[j]);
#endif
}

inline void rope_apply_ptr(float* x, const float* rope_cos, const float* rope_sin,
                           int rot, int position) {
    int half = rot / 2;
    if (half <= 0) return;
    const float* c = rope_cos + size_t(position) * size_t(half);
    const float* s = rope_sin + size_t(position) * size_t(half);
    for (int j = 0; j < half; ++j) {
        float a = x[j], b = x[j + half];
        x[j] = a * c[j] - b * s[j];
        x[j + half] = a * s[j] + b * c[j];
    }
}

// Multi-query dot product against one FP16 key vector: loads/converts K once.
inline void dot_f16_group(const float* q_base, int q_stride, int g_count,
                          const uint16_t* kp, int B, float inv_sqrt_b, float* out_scores) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (g_count == 8) {
        const float* q0 = q_base + 0 * size_t(q_stride);
        const float* q1 = q_base + 1 * size_t(q_stride);
        const float* q2 = q_base + 2 * size_t(q_stride);
        const float* q3 = q_base + 3 * size_t(q_stride);
        const float* q4 = q_base + 4 * size_t(q_stride);
        const float* q5 = q_base + 5 * size_t(q_stride);
        const float* q6 = q_base + 6 * size_t(q_stride);
        const float* q7 = q_base + 7 * size_t(q_stride);
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
        float32x4_t a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
        float32x4_t a4 = vdupq_n_f32(0.f), a5 = vdupq_n_f32(0.f);
        float32x4_t a6 = vdupq_n_f32(0.f), a7 = vdupq_n_f32(0.f);
        int j = 0;
        for (; j + 8 <= B; j += 8) {
            float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(kp + j));
            float32x4_t klo = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t khi = vcvt_high_f32_f16(h);
            a0 = vfmaq_f32(a0, vld1q_f32(q0 + j), klo);
            a0 = vfmaq_f32(a0, vld1q_f32(q0 + j + 4), khi);
            a1 = vfmaq_f32(a1, vld1q_f32(q1 + j), klo);
            a1 = vfmaq_f32(a1, vld1q_f32(q1 + j + 4), khi);
            a2 = vfmaq_f32(a2, vld1q_f32(q2 + j), klo);
            a2 = vfmaq_f32(a2, vld1q_f32(q2 + j + 4), khi);
            a3 = vfmaq_f32(a3, vld1q_f32(q3 + j), klo);
            a3 = vfmaq_f32(a3, vld1q_f32(q3 + j + 4), khi);
            a4 = vfmaq_f32(a4, vld1q_f32(q4 + j), klo);
            a4 = vfmaq_f32(a4, vld1q_f32(q4 + j + 4), khi);
            a5 = vfmaq_f32(a5, vld1q_f32(q5 + j), klo);
            a5 = vfmaq_f32(a5, vld1q_f32(q5 + j + 4), khi);
            a6 = vfmaq_f32(a6, vld1q_f32(q6 + j), klo);
            a6 = vfmaq_f32(a6, vld1q_f32(q6 + j + 4), khi);
            a7 = vfmaq_f32(a7, vld1q_f32(q7 + j), klo);
            a7 = vfmaq_f32(a7, vld1q_f32(q7 + j + 4), khi);
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        float s4 = vaddvq_f32(a4), s5 = vaddvq_f32(a5);
        float s6 = vaddvq_f32(a6), s7 = vaddvq_f32(a7);
        for (; j < B; ++j) {
            float kv = f16_to_f32(kp[j]);
            s0 += q0[j] * kv;
            s1 += q1[j] * kv;
            s2 += q2[j] * kv;
            s3 += q3[j] * kv;
            s4 += q4[j] * kv;
            s5 += q5[j] * kv;
            s6 += q6[j] * kv;
            s7 += q7[j] * kv;
        }
        out_scores[0] = s0 * inv_sqrt_b;
        out_scores[1] = s1 * inv_sqrt_b;
        out_scores[2] = s2 * inv_sqrt_b;
        out_scores[3] = s3 * inv_sqrt_b;
        out_scores[4] = s4 * inv_sqrt_b;
        out_scores[5] = s5 * inv_sqrt_b;
        out_scores[6] = s6 * inv_sqrt_b;
        out_scores[7] = s7 * inv_sqrt_b;
        return;
    }
    for (int h = 0; h < g_count; ++h) out_scores[h] = 0.f;
    float32x4_t acc[16];
    for (int h = 0; h < g_count; ++h) acc[h] = vdupq_n_f32(0.f);
    int j = 0;
    for (; j + 8 <= B; j += 8) {
        float16x8_t h16 = vreinterpretq_f16_u16(vld1q_u16(kp + j));
        float32x4_t klo = vcvt_f32_f16(vget_low_f16(h16));
        float32x4_t khi = vcvt_high_f32_f16(h16);
        for (int h = 0; h < g_count; ++h) {
            const float* qh = q_base + size_t(h) * size_t(q_stride) + j;
            acc[h] = vfmaq_f32(acc[h], vld1q_f32(qh), klo);
            acc[h] = vfmaq_f32(acc[h], vld1q_f32(qh + 4), khi);
        }
    }
    for (int h = 0; h < g_count; ++h) out_scores[h] = vaddvq_f32(acc[h]);
    for (; j < B; ++j) {
        float kv = f16_to_f32(kp[j]);
        for (int h = 0; h < g_count; ++h) {
            out_scores[h] += q_base[size_t(h) * size_t(q_stride) + j] * kv;
        }
    }
    for (int h = 0; h < g_count; ++h) out_scores[h] *= inv_sqrt_b;
#else
    if (g_count == 8) {
        const float* q0 = q_base + 0 * size_t(q_stride);
        const float* q1 = q_base + 1 * size_t(q_stride);
        const float* q2 = q_base + 2 * size_t(q_stride);
        const float* q3 = q_base + 3 * size_t(q_stride);
        const float* q4 = q_base + 4 * size_t(q_stride);
        const float* q5 = q_base + 5 * size_t(q_stride);
        const float* q6 = q_base + 6 * size_t(q_stride);
        const float* q7 = q_base + 7 * size_t(q_stride);
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
        for (int j = 0; j < B; ++j) {
            float kv = f16_to_f32(kp[j]);
            s0 += q0[j] * kv;
            s1 += q1[j] * kv;
            s2 += q2[j] * kv;
            s3 += q3[j] * kv;
            s4 += q4[j] * kv;
            s5 += q5[j] * kv;
            s6 += q6[j] * kv;
            s7 += q7[j] * kv;
        }
        out_scores[0] = s0 * inv_sqrt_b;
        out_scores[1] = s1 * inv_sqrt_b;
        out_scores[2] = s2 * inv_sqrt_b;
        out_scores[3] = s3 * inv_sqrt_b;
        out_scores[4] = s4 * inv_sqrt_b;
        out_scores[5] = s5 * inv_sqrt_b;
        out_scores[6] = s6 * inv_sqrt_b;
        out_scores[7] = s7 * inv_sqrt_b;
        return;
    }
    for (int h = 0; h < g_count; ++h) out_scores[h] = 0.f;
    for (int j = 0; j < B; ++j) {
        float kv = f16_to_f32(kp[j]);
        for (int h = 0; h < g_count; ++h) {
            out_scores[h] += q_base[size_t(h) * size_t(q_stride) + j] * kv;
        }
    }
    for (int h = 0; h < g_count; ++h) out_scores[h] *= inv_sqrt_b;
#endif
}

// Multi-query axpy against one FP16 value vector: loads/converts V once.
inline void axpy_f16_group(float* acc_base, int acc_stride, int g_count,
                           const float* probs, const uint16_t* vp, int B) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (g_count == 8) {
        float* o0 = acc_base + 0 * size_t(acc_stride);
        float* o1 = acc_base + 1 * size_t(acc_stride);
        float* o2 = acc_base + 2 * size_t(acc_stride);
        float* o3 = acc_base + 3 * size_t(acc_stride);
        float* o4 = acc_base + 4 * size_t(acc_stride);
        float* o5 = acc_base + 5 * size_t(acc_stride);
        float* o6 = acc_base + 6 * size_t(acc_stride);
        float* o7 = acc_base + 7 * size_t(acc_stride);
        float32x4_t p0 = vdupq_n_f32(probs[0]), p1 = vdupq_n_f32(probs[1]);
        float32x4_t p2 = vdupq_n_f32(probs[2]), p3 = vdupq_n_f32(probs[3]);
        float32x4_t p4 = vdupq_n_f32(probs[4]), p5 = vdupq_n_f32(probs[5]);
        float32x4_t p6 = vdupq_n_f32(probs[6]), p7 = vdupq_n_f32(probs[7]);
        int j = 0;
        for (; j + 8 <= B; j += 8) {
            float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(vp + j));
            float32x4_t vlo = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t vhi = vcvt_high_f32_f16(h);
            vst1q_f32(o0 + j, vfmaq_f32(vld1q_f32(o0 + j), p0, vlo));
            vst1q_f32(o0 + j + 4, vfmaq_f32(vld1q_f32(o0 + j + 4), p0, vhi));
            vst1q_f32(o1 + j, vfmaq_f32(vld1q_f32(o1 + j), p1, vlo));
            vst1q_f32(o1 + j + 4, vfmaq_f32(vld1q_f32(o1 + j + 4), p1, vhi));
            vst1q_f32(o2 + j, vfmaq_f32(vld1q_f32(o2 + j), p2, vlo));
            vst1q_f32(o2 + j + 4, vfmaq_f32(vld1q_f32(o2 + j + 4), p2, vhi));
            vst1q_f32(o3 + j, vfmaq_f32(vld1q_f32(o3 + j), p3, vlo));
            vst1q_f32(o3 + j + 4, vfmaq_f32(vld1q_f32(o3 + j + 4), p3, vhi));
            vst1q_f32(o4 + j, vfmaq_f32(vld1q_f32(o4 + j), p4, vlo));
            vst1q_f32(o4 + j + 4, vfmaq_f32(vld1q_f32(o4 + j + 4), p4, vhi));
            vst1q_f32(o5 + j, vfmaq_f32(vld1q_f32(o5 + j), p5, vlo));
            vst1q_f32(o5 + j + 4, vfmaq_f32(vld1q_f32(o5 + j + 4), p5, vhi));
            vst1q_f32(o6 + j, vfmaq_f32(vld1q_f32(o6 + j), p6, vlo));
            vst1q_f32(o6 + j + 4, vfmaq_f32(vld1q_f32(o6 + j + 4), p6, vhi));
            vst1q_f32(o7 + j, vfmaq_f32(vld1q_f32(o7 + j), p7, vlo));
            vst1q_f32(o7 + j + 4, vfmaq_f32(vld1q_f32(o7 + j + 4), p7, vhi));
        }
        for (; j < B; ++j) {
            float vf = f16_to_f32(vp[j]);
            o0[j] += probs[0] * vf;
            o1[j] += probs[1] * vf;
            o2[j] += probs[2] * vf;
            o3[j] += probs[3] * vf;
            o4[j] += probs[4] * vf;
            o5[j] += probs[5] * vf;
            o6[j] += probs[6] * vf;
            o7[j] += probs[7] * vf;
        }
        return;
    }
    int j = 0;
    for (; j + 8 <= B; j += 8) {
        float16x8_t h16 = vreinterpretq_f16_u16(vld1q_u16(vp + j));
        float32x4_t vlo = vcvt_f32_f16(vget_low_f16(h16));
        float32x4_t vhi = vcvt_high_f32_f16(h16);
        for (int h = 0; h < g_count; ++h) {
            float32x4_t pv = vdupq_n_f32(probs[h]);
            float* oh = acc_base + size_t(h) * size_t(acc_stride) + j;
            vst1q_f32(oh, vfmaq_f32(vld1q_f32(oh), pv, vlo));
            vst1q_f32(oh + 4, vfmaq_f32(vld1q_f32(oh + 4), pv, vhi));
        }
    }
    for (; j < B; ++j) {
        float vf = f16_to_f32(vp[j]);
        for (int h = 0; h < g_count; ++h) {
            acc_base[size_t(h) * size_t(acc_stride) + j] += probs[h] * vf;
        }
    }
#else
    if (g_count == 8) {
        float* o0 = acc_base + 0 * size_t(acc_stride);
        float* o1 = acc_base + 1 * size_t(acc_stride);
        float* o2 = acc_base + 2 * size_t(acc_stride);
        float* o3 = acc_base + 3 * size_t(acc_stride);
        float* o4 = acc_base + 4 * size_t(acc_stride);
        float* o5 = acc_base + 5 * size_t(acc_stride);
        float* o6 = acc_base + 6 * size_t(acc_stride);
        float* o7 = acc_base + 7 * size_t(acc_stride);
        const float p0 = probs[0], p1 = probs[1], p2 = probs[2], p3 = probs[3];
        const float p4 = probs[4], p5 = probs[5], p6 = probs[6], p7 = probs[7];
        for (int j = 0; j < B; ++j) {
            float vf = f16_to_f32(vp[j]);
            o0[j] += p0 * vf;
            o1[j] += p1 * vf;
            o2[j] += p2 * vf;
            o3[j] += p3 * vf;
            o4[j] += p4 * vf;
            o5[j] += p5 * vf;
            o6[j] += p6 * vf;
            o7[j] += p7 * vf;
        }
        return;
    }
    for (int j = 0; j < B; ++j) {
        float vf = f16_to_f32(vp[j]);
        for (int h = 0; h < g_count; ++h) {
            acc_base[size_t(h) * size_t(acc_stride) + j] += probs[h] * vf;
        }
    }
#endif
}

} // namespace dq_opt

// Preallocated head-major FP16 KV cache: [kv_head][max_ctx][head_dim].
// Zero heap allocations during generation; contiguous per KV head.
struct KvCacheF16 {
    int max_ctx = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int cur_len = 0;
    std::vector<uint16_t> keys;
    std::vector<uint16_t> values;

    void init(int max_ctx_, int F, int B) {
        check(max_ctx_ >= 0 && F >= 0 && B >= 0, "KvCacheF16 dimensions");
        max_ctx = max_ctx_;
        kv_heads = F;
        head_dim = B;
        cur_len = 0;
        const size_t total = size_t(kv_heads) * size_t(max_ctx) * size_t(head_dim);
        keys.resize(total);
        values.resize(total);
    }

    void clear() {
        cur_len = 0;
    }

    void truncate(int new_len) {
        if (new_len < 0) new_len = 0;
        if (new_len < cur_len) cur_len = new_len;
    }

    // k and v are laid out as [kv_heads][head_dim].
    void append(const float* k, const float* v) {
        check(cur_len < max_ctx, "KvCacheF16 overflow");
        const size_t stride_h = size_t(max_ctx) * size_t(head_dim);
        const size_t off_pos = size_t(cur_len) * size_t(head_dim);
        for (int h = 0; h < kv_heads; ++h) {
            const size_t dst_off = size_t(h) * stride_h + off_pos;
            const size_t src_off = size_t(h) * size_t(head_dim);
            dq_opt::f32_to_f16_row(k + src_off, keys.data() + dst_off, head_dim);
            dq_opt::f32_to_f16_row(v + src_off, values.data() + dst_off, head_dim);
        }
        ++cur_len;
    }

    int len() const { return cur_len; }

    size_t bytes() const {
        return (keys.size() + values.size()) * sizeof(uint16_t);
    }

    const uint16_t* key_ptr(int kv_head, int pos) const {
        return keys.data() + (size_t(kv_head) * size_t(max_ctx) + size_t(pos)) * size_t(head_dim);
    }

    const uint16_t* val_ptr(int kv_head, int pos) const {
        return values.data() + (size_t(kv_head) * size_t(max_ctx) + size_t(pos)) * size_t(head_dim);
    }
};

struct QsaSnapshot {
    int compressed_groups = 0;
    float partial[128] = {};
    bool valid = false;
};

// Preallocated scratch and compressed key state for Qwen Sparse Attention (QSA).
struct QsaState {
    static constexpr int WIDTH = 128;
    static constexpr int BUDGET = 512;
    static constexpr int GROUP_SIZE = 4;

    int max_ctx = 0;
    int max_groups = 0;
    int compressed_groups = 0;
    float partial[WIDTH] = {};
    std::vector<float> compressed; // [max_groups * WIDTH]
    std::vector<float> scores;     // [max_groups]
    std::vector<int> groups;       // [max_groups]
    std::vector<int> indices;      // [max_ctx]

    void init(int max_ctx_) {
        check(max_ctx_ >= 0, "QsaState max_ctx");
        max_ctx = max_ctx_;
        max_groups = max_ctx_ / GROUP_SIZE;
        compressed_groups = 0;
        std::fill_n(partial, WIDTH, 0.f);
        compressed.resize(size_t(max_groups) * WIDTH);
        scores.resize(size_t(max_groups));
        groups.resize(size_t(max_groups));
        indices.resize(size_t(max_ctx_ > 0 ? max_ctx_ : 1));
    }

    void clear() {
        compressed_groups = 0;
        std::fill_n(partial, WIDTH, 0.f);
    }

    // Safely rewinds compressed groups to new_pos / 4 and resets partial.
    // Exact on 4-token boundaries and new_pos == 0; use snapshot_to/restore_from
    // to preserve mid-group partial sums exactly.
    void truncate(int new_pos) {
        if (new_pos <= 0) {
            clear();
            return;
        }
        int ng = new_pos / GROUP_SIZE;
        if (ng < compressed_groups) compressed_groups = ng;
        std::fill_n(partial, WIDTH, 0.f);
    }

    void snapshot_to(QsaSnapshot& snap) const {
        snap.compressed_groups = compressed_groups;
        std::memcpy(snap.partial, partial, sizeof(partial));
        snap.valid = true;
    }

    void restore_from(const QsaSnapshot& snap) {
        check(snap.valid && snap.compressed_groups >= 0 && snap.compressed_groups <= max_groups,
              "QsaSnapshot invalid");
        compressed_groups = snap.compressed_groups;
        std::memcpy(partial, snap.partial, sizeof(partial));
    }
};

// FlashAttention-style online-softmax tiled GQA attention.
// Processes all (A / F) query heads sharing each KV head simultaneously per tile of 64
// K/V positions, reading each K/V vector once per group (8x less DRAM traffic for A=16, F=2).
// Expects each query head at q + h * 2 * B to be normalized & RoPE-rotated;
// applies output sigmoid gate sigmoid(q[h * 2 * B + B + j]).
inline void gqa_tiled_attention(const float* q, const KvCacheF16& kv,
                                const int* indices, int nidx,
                                int A, int F, int B,
                                float* out_y, ThreadPool& pool, float inv_sqrt_b) {
    check(A > 0 && F > 0 && B > 0 && A % F == 0, "gqa_tiled_attention dims");
    if (nidx <= 0) {
        std::fill_n(out_y, size_t(A) * size_t(B), 0.f);
        return;
    }

    constexpr int TILE = 64;
    constexpr int MAX_G_CHUNK = 16;
    constexpr int MAX_SPLITS = 4;
    constexpr size_t MAX_SPLIT_FLOATS = 16384; // 64 KiB stack cap for Split-KV partials
    const int G = A / F;
    const int q_stride = 2 * B;

    // Run online-softmax tiled GQA for one KV head over index range [t_begin, t_end)
    // and query head sub-range [h0, h0 + g_count). Writes unnormalized acc, m, l.
    auto run_range = [&](int kv_head, int h0, int g_count,
                         int t_begin, int t_end,
                         float* acc_base, int acc_stride,
                         float* m_out, float* l_out) {
        float m_state[MAX_G_CHUNK];
        float l_state[MAX_G_CHUNK];
        for (int h = 0; h < g_count; ++h) {
            m_state[h] = -std::numeric_limits<float>::infinity();
            l_state[h] = 0.f;
            std::fill_n(acc_base + size_t(h) * size_t(acc_stride), B, 0.f);
        }

        const float* q_base = q + size_t(kv_head * G + h0) * size_t(q_stride);
        float tile_scores[TILE * MAX_G_CHUNK]; // [g_count][TILE]
        float tile_probs[TILE * MAX_G_CHUNK];  // [TILE][g_count] for cache-friendly V pass
        float row_scores[MAX_G_CHUNK];

        for (int t0 = t_begin; t0 < t_end; t0 += TILE) {
            const int tn = std::min(TILE, t_end - t0);
            float tile_max[MAX_G_CHUNK];
            for (int h = 0; h < g_count; ++h) {
                tile_max[h] = -std::numeric_limits<float>::infinity();
            }

            // Pass 1: K tile — each K vector loaded/converted ONCE for all g_count query heads.
            for (int ti = 0; ti < tn; ++ti) {
                const uint16_t* kp = kv.key_ptr(kv_head, indices[t0 + ti]);
                dq_opt::dot_f16_group(q_base, q_stride, g_count, kp, B, inv_sqrt_b, row_scores);
                for (int h = 0; h < g_count; ++h) {
                    float s = row_scores[h];
                    tile_scores[h * TILE + ti] = s;
                    if (s > tile_max[h]) tile_max[h] = s;
                }
            }

            // Online softmax update per query head.
            for (int h = 0; h < g_count; ++h) {
                float m_old = m_state[h];
                float m_new = (l_state[h] > 0.f) ? std::max(m_old, tile_max[h]) : tile_max[h];
                float alpha = (l_state[h] > 0.f) ? std::exp(m_old - m_new) : 0.f;

                float tile_sum = 0.f;
                if (std::isfinite(m_new)) {
                    for (int ti = 0; ti < tn; ++ti) {
                        float p = std::exp(tile_scores[h * TILE + ti] - m_new);
                        tile_probs[ti * MAX_G_CHUNK + h] = p;
                        tile_sum += p;
                    }
                } else {
                    for (int ti = 0; ti < tn; ++ti) {
                        tile_probs[ti * MAX_G_CHUNK + h] = 0.f;
                    }
                }

                float* oh = acc_base + size_t(h) * size_t(acc_stride);
                if (alpha == 0.f) {
                    if (l_state[h] > 0.f) std::fill_n(oh, B, 0.f);
                } else if (alpha != 1.f) {
                    for (int j = 0; j < B; ++j) oh[j] *= alpha;
                }
                l_state[h] = l_state[h] * alpha + tile_sum;
                m_state[h] = m_new;
            }

            // Pass 2: V tile — each V vector loaded/converted ONCE for all g_count query heads.
            for (int ti = 0; ti < tn; ++ti) {
                const uint16_t* vp = kv.val_ptr(kv_head, indices[t0 + ti]);
                dq_opt::axpy_f16_group(acc_base, acc_stride, g_count,
                                       tile_probs + ti * MAX_G_CHUNK, vp, B);
            }
        }

        for (int h = 0; h < g_count; ++h) {
            m_out[h] = m_state[h];
            l_out[h] = l_state[h];
        }
    };

    auto finalize_head = [&](int h, float l_val) {
        const float inv_l = (l_val > 0.f && std::isfinite(l_val)) ? (1.f / l_val) : 0.f;
        const float* gate = q + size_t(h) * size_t(q_stride) + B;
        float* oh = out_y + size_t(h) * size_t(B);
        for (int j = 0; j < B; ++j) {
            oh[j] = oh[j] * inv_l * sigmoid(gate[j]);
        }
    };

    // Determine Split-KV factor when pool has more threads than KV heads (e.g., F=2 on 8 cores).
    int splits = 1;
    if (G <= MAX_G_CHUNK && nidx >= 256 && pool.threads() > F) {
        int want = std::min(MAX_SPLITS, (pool.threads() + F - 1) / F);
        int by_len = nidx / 128;
        int cand = std::min(want, by_len);
        while (cand > 1 && size_t(F) * size_t(cand) * size_t(G) * size_t(B) > MAX_SPLIT_FLOATS) {
            --cand;
        }
        splits = std::max(1, cand);
    }

    if (splits > 1) {
        float part_acc[MAX_SPLIT_FLOATS];
        float part_m[MAX_SPLITS * MAX_G_CHUNK * 8];
        float part_l[MAX_SPLITS * MAX_G_CHUNK * 8];
        // Guard F against fixed part_m/part_l array bound.
        if (F <= 8) {
            const int total_tasks = F * splits;
            const size_t slice_floats = size_t(G) * size_t(B);
            pool.parallel_for(total_tasks, [&](int tb, int te) {
                for (int task = tb; task < te; ++task) {
                    int kv_head = task / splits;
                    int s = task % splits;
                    int t_begin = (nidx * s) / splits;
                    int t_end = (nidx * (s + 1)) / splits;
                    float* acc_ptr = part_acc + size_t(task) * slice_floats;
                    float* m_ptr = part_m + size_t(task) * size_t(G);
                    float* l_ptr = part_l + size_t(task) * size_t(G);
                    if (t_begin >= t_end) {
                        for (int h = 0; h < G; ++h) {
                            m_ptr[h] = -std::numeric_limits<float>::infinity();
                            l_ptr[h] = 0.f;
                        }
                        continue;
                    }
                    run_range(kv_head, 0, G, t_begin, t_end, acc_ptr, B, m_ptr, l_ptr);
                }
            }, 1);

            for (int kv_head = 0; kv_head < F; ++kv_head) {
                for (int h_off = 0; h_off < G; ++h_off) {
                    const int h = kv_head * G + h_off;
                    float* oh = out_y + size_t(h) * size_t(B);
                    float m_global = -std::numeric_limits<float>::infinity();
                    for (int s = 0; s < splits; ++s) {
                        int task = kv_head * splits + s;
                        if (part_l[size_t(task) * size_t(G) + h_off] > 0.f) {
                            m_global = std::max(m_global, part_m[size_t(task) * size_t(G) + h_off]);
                        }
                    }
                    if (!std::isfinite(m_global)) {
                        std::fill_n(oh, B, 0.f);
                        continue;
                    }
                    std::fill_n(oh, B, 0.f);
                    float l_global = 0.f;
                    for (int s = 0; s < splits; ++s) {
                        int task = kv_head * splits + s;
                        float ls = part_l[size_t(task) * size_t(G) + h_off];
                        if (ls <= 0.f) continue;
                        float w = std::exp(part_m[size_t(task) * size_t(G) + h_off] - m_global);
                        l_global += ls * w;
                        const float* src = part_acc + size_t(task) * slice_floats + size_t(h_off) * size_t(B);
                        for (int j = 0; j < B; ++j) oh[j] += src[j] * w;
                    }
                    finalize_head(h, l_global);
                }
            }
            return;
        }
    }

    // Direct zero-merge path: one task per KV head, writing directly into out_y.
    pool.parallel_for(F, [&](int fb, int fe) {
        float m_buf[MAX_G_CHUNK];
        float l_buf[MAX_G_CHUNK];
        for (int kv_head = fb; kv_head < fe; ++kv_head) {
            for (int h0 = 0; h0 < G; h0 += MAX_G_CHUNK) {
                int gc = std::min(MAX_G_CHUNK, G - h0);
                float* oh = out_y + size_t(kv_head * G + h0) * size_t(B);
                run_range(kv_head, h0, gc, 0, nidx, oh, B, m_buf, l_buf);
                for (int h = 0; h < gc; ++h) {
                    finalize_head(kv_head * G + h0 + h, l_buf[h]);
                }
            }
        }
    }, 1);
}

// Zero-allocation QSA key selection matching selectKeys() mathematically.
// Writes selected token indices into qs.indices and returns nidx.
// Does NOT mutate caller's proj_5x128.
inline int qsa_select_keys(QsaState& qs, const float* proj_5x128,
                           const float* q_norm_w, const float* k_norm_w, float norm_offset,
                           const float* rope_cos, const float* rope_sin,
                           int rot, int cur_pos, int context, ThreadPool& pool) {
    constexpr int width = QsaState::WIDTH;
    constexpr int budget = QsaState::BUDGET;
    constexpr int gsz = QsaState::GROUP_SIZE;

    check(cur_pos >= 0, "qsa_select_keys cur_pos");
    if (context <= 2048 || !proj_5x128) {
        const int nidx = cur_pos + 1;
        check(size_t(nidx) <= qs.indices.size(), "QsaState indices overflow");
        std::iota(qs.indices.data(), qs.indices.data() + nidx, 0);
        return nidx;
    }

    check(rot >= 0 && rot <= width && (rot % 2 == 0), "indexer rotation");

    // Accumulate 4-token compressed key partial.
    const float* k_proj = proj_5x128 + 4 * width;
    for (int j = 0; j < width; ++j) qs.partial[j] += k_proj[j] * 0.25f;
    if (cur_pos % gsz == gsz - 1) {
        check(qs.compressed_groups < qs.max_groups, "QsaState compressed overflow");
        normalize(qs.partial, width, k_norm_w, norm_offset);
        dq_opt::rope_apply_ptr(qs.partial, rope_cos, rope_sin, rot, cur_pos - (gsz - 1));
        std::memcpy(qs.compressed.data() + size_t(qs.compressed_groups) * width,
                    qs.partial, size_t(width) * sizeof(float));
        ++qs.compressed_groups;
        std::fill_n(qs.partial, width, 0.f);
    }

    const int count = (cur_pos + 1) / gsz;
    check(count <= qs.compressed_groups && size_t(count) <= qs.groups.size(),
          "QsaState compressed group count mismatch");

    int num_groups = count;
    if (count > budget) {
        // Copy, normalize, and rotate the 4 query heads locally without mutating proj_5x128.
        alignas(16) float q_rot[4 * width];
        for (int i = 0; i < 4; ++i) {
            float* q = q_rot + i * width;
            std::memcpy(q, proj_5x128 + i * width, size_t(width) * sizeof(float));
            normalize(q, width, q_norm_w, norm_offset);
            dq_opt::rope_apply_ptr(q, rope_cos, rope_sin, rot, cur_pos);
        }

        // Single pass over compressed keys: reads each k_g ONCE instead of 4x.
        const float* q0 = q_rot + 0 * width;
        const float* q1 = q_rot + 1 * width;
        const float* q2 = q_rot + 2 * width;
        const float* q3 = q_rot + 3 * width;
        auto score_range = [&](int g_begin, int g_end) {
            for (int g = g_begin; g < g_end; ++g) {
                const float* kg = qs.compressed.data() + size_t(g) * width;
                float s0 = dot(q0, kg, width);
                float s1 = dot(q1, kg, width);
                float s2 = dot(q2, kg, width);
                float s3 = dot(q3, kg, width);
                qs.scores[g] = (s0 > 0.f ? s0 : 0.f) + (s1 > 0.f ? s1 : 0.f) +
                               (s2 > 0.f ? s2 : 0.f) + (s3 > 0.f ? s3 : 0.f);
            }
        };

        if (count > 512 && pool.threads() > 1) {
            int grain = std::max(64, count / (pool.threads() * 4));
            pool.parallel_for(count, score_range, grain);
        } else {
            score_range(0, count);
        }

        std::iota(qs.groups.data(), qs.groups.data() + count, 0);
        std::partial_sort(qs.groups.data(), qs.groups.data() + budget, qs.groups.data() + count,
                          [&](int a, int b) { return qs.scores[a] > qs.scores[b]; });
        std::sort(qs.groups.data(), qs.groups.data() + budget);
        num_groups = budget;
    } else {
        std::iota(qs.groups.data(), qs.groups.data() + count, 0);
    }

    const int tail = (cur_pos + 1) - count * gsz;
    const int nidx = num_groups * gsz + tail;
    check(size_t(nidx) <= qs.indices.size(), "QsaState indices overflow");
    int out_i = 0;
    for (int i = 0; i < num_groups; ++i) {
        const int base = qs.groups[i] * gsz;
        qs.indices[out_i++] = base + 0;
        qs.indices[out_i++] = base + 1;
        qs.indices[out_i++] = base + 2;
        qs.indices[out_i++] = base + 3;
    }
    for (int j = count * gsz; j <= cur_pos; ++j) {
        qs.indices[out_i++] = j;
    }
    return out_i;
}
