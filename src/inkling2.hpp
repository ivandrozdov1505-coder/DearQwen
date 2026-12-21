#pragma once

#include "attention_opt.hpp"
#include "cpu_features.hpp"
#include "math.hpp"
#include "sysmon.hpp"
#include "threadpool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace inkling2 {

// Preallocated head-major FP16 ring buffer for sliding-window attention:
// [kv_head][cap][head_dim], where cap = min(max_ctx, sliding_window).
struct SlidingKvCacheF16 {
    int cap = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int cur_len = 0;
    std::vector<uint16_t> keys;
    std::vector<uint16_t> values;

    void init(int cap_, int F, int B) {
        check(cap_ > 0 && F > 0 && B > 0, "SlidingKvCacheF16 dimensions");
        cap = cap_;
        kv_heads = F;
        head_dim = B;
        cur_len = 0;
        const size_t total = size_t(kv_heads) * size_t(cap) * size_t(head_dim);
        keys.assign(total, 0);
        values.assign(total, 0);
    }

    void clear() { cur_len = 0; }

    void append(const float* k, const float* v) {
        const int slot = cur_len % cap;
        const size_t stride_h = size_t(cap) * size_t(head_dim);
        const size_t off_pos = size_t(slot) * size_t(head_dim);
        for (int h = 0; h < kv_heads; ++h) {
            const size_t dst_off = size_t(h) * stride_h + off_pos;
            const size_t src_off = size_t(h) * size_t(head_dim);
            dq_opt::f32_to_f16_row(k + src_off, keys.data() + dst_off, head_dim);
            dq_opt::f32_to_f16_row(v + src_off, values.data() + dst_off, head_dim);
        }
        ++cur_len;
    }

    const uint16_t* key_ptr(int kv_head, int logical_pos) const {
        const int slot = logical_pos % cap;
        return keys.data() + (size_t(kv_head) * size_t(cap) + size_t(slot)) * size_t(head_dim);
    }

    const uint16_t* val_ptr(int kv_head, int logical_pos) const {
        const int slot = logical_pos % cap;
        return values.data() + (size_t(kv_head) * size_t(cap) + size_t(slot)) * size_t(head_dim);
    }

    size_t bytes() const {
        return (keys.size() + values.size()) * sizeof(uint16_t);
    }
};

struct SlotState {
    bool is_sliding = false;
    KvCacheF16 full_kv;
    SlidingKvCacheF16 sliding_kv;
    std::vector<float> conv_k;         // [F*B*(K-1)]
    std::vector<float> conv_v;         // [F*B*(K-1)]
    std::vector<float> conv_post_attn; // [D*(K-1)]
    std::vector<float> conv_post_mlp;  // [D*(K-1)]

    void clear() {
        if (is_sliding) sliding_kv.clear();
        else full_kv.clear();
        std::fill(conv_k.begin(), conv_k.end(), 0.f);
        std::fill(conv_v.begin(), conv_v.end(), 0.f);
        std::fill(conv_post_attn.begin(), conv_post_attn.end(), 0.f);
        std::fill(conv_post_mlp.begin(), conv_post_mlp.end(), 0.f);
    }

    size_t kv_bytes() const {
        return is_sliding ? sliding_kv.bytes() : full_kv.bytes();
    }
};

struct SlotSnapshot {
    int kv_len = 0;
    bool has_sliding_data = false;
    std::vector<uint16_t> sliding_keys;
    std::vector<uint16_t> sliding_values;
    std::vector<float> conv_k;
    std::vector<float> conv_v;
    std::vector<float> conv_post_attn;
    std::vector<float> conv_post_mlp;
};

struct Snapshot {
    bool valid = false;
    bool sliding_saved = false;
    int pos = 0;
    std::vector<SlotSnapshot> slots;
};

struct Config {
    // 19 ints
    int D = 0;
    int L = 0;
    int loop_start = 0;
    int loop_end = 0;
    int loop_passes = 1;
    int loop_gate_rank = 64;
    int A = 0;
    int F = 0;
    int B = 0;
    int sliding_window = 0;
    int d_rel = 0;
    int rel_extent = 0;
    int log_scaling_n_floor = 8192;
    int n_layers_per_block = 6;
    int conv_kernel = 4;
    int top_k = 0;
    int n_experts = 0;
    int unpadded_vocab = 0;
    int context = 0;
    // 8 floats
    float rms_eps = 1e-6f;
    float log_scaling_alpha = 0.1f;
    float qk_l2_clip = 22.627416997969522f;
    float rel_l2_clip = 8.0f;
    float route_scale = 8.0f;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float final_logit_softcap = 30.0f;
    // L bytes
    std::vector<uint8_t> sliding_mask;
};

inline void unweighted_rmsnorm(float* x, int n, float eps) {
    const float inv = 1.f / std::sqrt(dot(x, x, n) / float(n) + eps);
    for (int j = 0; j < n; ++j) x[j] *= inv;
}

inline void rmsnorm_inplace(float* x, const float* w, int n, float eps) {
    const float inv = 1.f / std::sqrt(dot(x, x, n) / float(n) + eps);
    for (int j = 0; j < n; ++j) x[j] *= w[j] * inv;
}

inline void l2_clip_inplace(float* x, int n, float threshold) {
    const float norm = std::sqrt(dot(x, x, n));
    const float s = threshold / (norm + 1e-6f);
    if (s < 1.f) {
        for (int j = 0; j < n; ++j) x[j] *= s;
    }
}

inline float log_scale_factor(int pos, int n_floor, float alpha) {
    const float ratio = std::max(float(pos + 1) / float(n_floor), 1.0f);
    return 1.0f + alpha * std::log(ratio);
}

inline void scaled_l2_clip_head(float* x, const float* scale_w, int dim, float threshold, float tau) {
    for (int j = 0; j < dim; ++j) x[j] *= scale_w[j];
    l2_clip_inplace(x, dim, threshold);
    if (tau != 1.0f) {
        for (int j = 0; j < dim; ++j) x[j] *= tau;
    }
}

// Static depthwise causal short conv:
//   w layout: [C][K], where w[c*K + 0] is oldest and w[c*K + K-1] is current token.
//   state layout: [C][K-1], holding [t-(K-1), ..., t-1].
//   output = (conv + x) / sqrt(K + 1).
inline void static_sconv_step(const float* w, int C, int K,
                              float* state, const float* x, float* out) {
    const float inv_norm = 1.f / std::sqrt(float(K + 1));
    if (K <= 1) {
        const float w0 = (K == 1) ? w[0] : 0.f;
        for (int c = 0; c < C; ++c) {
            const float wc = (K == 1) ? w[c] : w0;
            out[c] = (x[c] * wc + x[c]) * inv_norm;
        }
        return;
    }
    const int slen = K - 1;
    for (int c = 0; c < C; ++c) {
        const float* wc = w + size_t(c) * size_t(K);
        float* sc = state + size_t(c) * size_t(slen);
        const float xc = x[c];
        float acc = 0.f;
        for (int j = 0; j < slen; ++j) acc += sc[j] * wc[j];
        acc += xc * wc[slen];
        for (int j = 0; j < slen - 1; ++j) sc[j] = sc[j + 1];
        sc[slen - 1] = xc;
        out[c] = (acc + xc) * inv_norm;
    }
}

// Dynamic depthwise causal short conv (full-attention K and V):
//   static_w layout: [K][C], tap lag=0 weights CURRENT token, lag=1..K-1 past tokens.
//   dyn_w layout: [F][K], where dyn_w[h*K + lag] adds to static_w[lag*C + h*B + d].
//   state layout: [C][K-1], holding [t-(K-1), ..., t-1].
//   output = (conv + x) / sqrt(2*K + 1).
inline void dynamic_sconv_step(const float* static_w, const float* dyn_w,
                               int F, int B, int K,
                               float* state, const float* x, float* out) {
    const int C = F * B;
    const float inv_norm = 1.f / std::sqrt(float(2 * K + 1));
    if (K <= 1) {
        for (int h = 0; h < F; ++h) {
            const float dw = (K == 1) ? dyn_w[h] : 0.f;
            for (int d = 0; d < B; ++d) {
                const int c = h * B + d;
                const float wc = (K == 1) ? (static_w[c] + dw) : 0.f;
                out[c] = (x[c] * wc + x[c]) * inv_norm;
            }
        }
        return;
    }
    const int slen = K - 1;
    for (int h = 0; h < F; ++h) {
        const float* dh = dyn_w + size_t(h) * size_t(K);
        for (int d = 0; d < B; ++d) {
            const int c = h * B + d;
            float* sc = state + size_t(c) * size_t(slen);
            const float xc = x[c];
            float acc = xc * (static_w[c] + dh[0]);
            for (int lag = 1; lag < K; ++lag) {
                // state[slen - lag] is the input `lag` steps ago.
                acc += sc[slen - lag] * (static_w[size_t(lag) * size_t(C) + c] + dh[lag]);
            }
            for (int j = 0; j < slen - 1; ++j) sc[j] = sc[j + 1];
            sc[slen - 1] = xc;
            out[c] = (acc + xc) * inv_norm;
        }
    }
}

// Block / Message attention residual:
//   stacks [block_states[0..M-1], partial], unweighted-RMSNorms each (eps=1e-6),
//   attends with `num_queries` learned queries over the normalized stack.
inline void attention_residual(const float* queries, int num_queries,
                               const float* const* block_ptrs, int num_blocks,
                               const float* partial, int D,
                               float* norm_stack, float* score_buf,
                               float* out_base) {
    const int N = num_blocks + 1;
    for (int b = 0; b < num_blocks; ++b) {
        float* dst = norm_stack + size_t(b) * size_t(D);
        std::memcpy(dst, block_ptrs[b], size_t(D) * sizeof(float));
        unweighted_rmsnorm(dst, D, 1e-6f);
    }
    {
        float* dst = norm_stack + size_t(num_blocks) * size_t(D);
        std::memcpy(dst, partial, size_t(D) * sizeof(float));
        unweighted_rmsnorm(dst, D, 1e-6f);
    }
    const float scale = 1.f / std::sqrt(float(D));
    for (int q = 0; q < num_queries; ++q) {
        const float* qp = queries + size_t(q) * size_t(D);
        for (int k = 0; k < N; ++k) {
            score_buf[k] = dot(qp, norm_stack + size_t(k) * size_t(D), D) * scale;
        }
        softmax_inplace(score_buf, N);
        float* op = out_base + size_t(q) * size_t(D);
        std::fill_n(op, D, 0.f);
        for (int k = 0; k < N; ++k) {
            axpy_f32(op, score_buf[k], norm_stack + size_t(k) * size_t(D), D);
        }
    }
}

// Online-softmax tiled GQA attention with per-head relative position bias and attention sink.
// q: [A][B], rel_state: [A][d_rel], rel_proj_t: [extent][d_rel], sinks: [A], out_y: [A][B].
template <typename KvType>
inline void gqa_inkling_attention(const float* q, const KvType& kv,
                                  const float* rel_state, const float* rel_proj_t,
                                  int d_rel, int extent, const float* sinks,
                                  int cur_pos, int kv_start,
                                  int A, int F, int B,
                                  float* out_y, ThreadPool& pool, float inv_sqrt_b) {
    const int nidx = cur_pos - kv_start + 1;
    if (nidx <= 0) {
        std::fill_n(out_y, size_t(A) * size_t(B), 0.f);
        return;
    }

    constexpr int TILE = 64;
    constexpr int MAX_G_CHUNK = 16;
    const int G = A / F;

    auto run_kv_head = [&](int kv_head) {
        for (int h0 = 0; h0 < G; h0 += MAX_G_CHUNK) {
            const int g_count = std::min(MAX_G_CHUNK, G - h0);
            float m_state[MAX_G_CHUNK];
            float l_state[MAX_G_CHUNK];
            float* acc_base = out_y + size_t(kv_head * G + h0) * size_t(B);
            for (int h = 0; h < g_count; ++h) {
                const float sh = sinks[kv_head * G + h0 + h];
                if (std::isfinite(sh)) {
                    m_state[h] = sh;
                    l_state[h] = 1.f;
                } else {
                    m_state[h] = -std::numeric_limits<float>::infinity();
                    l_state[h] = 0.f;
                }
                std::fill_n(acc_base + size_t(h) * size_t(B), B, 0.f);
            }

            const float* q_base = q + size_t(kv_head * G + h0) * size_t(B);
            const float* r_base = rel_state + size_t(kv_head * G + h0) * size_t(d_rel);
            float tile_scores[TILE * MAX_G_CHUNK];
            float tile_probs[TILE * MAX_G_CHUNK];
            float row_scores[MAX_G_CHUNK];

            for (int t0 = kv_start; t0 <= cur_pos; t0 += TILE) {
                const int tn = std::min(TILE, cur_pos - t0 + 1);
                float tile_max[MAX_G_CHUNK];
                for (int h = 0; h < g_count; ++h) {
                    tile_max[h] = -std::numeric_limits<float>::infinity();
                }

                // Pass 1: K tile + relative position bias.
                for (int ti = 0; ti < tn; ++ti) {
                    const int pos_t = t0 + ti;
                    const uint16_t* kp = kv.key_ptr(kv_head, pos_t);
                    dq_opt::dot_f16_group(q_base, B, g_count, kp, B, inv_sqrt_b, row_scores);
                    const int dist = cur_pos - pos_t;
                    if (dist >= 0 && dist < extent) {
                        const float* rp = rel_proj_t + size_t(dist) * size_t(d_rel);
                        for (int h = 0; h < g_count; ++h) {
                            row_scores[h] += dot(r_base + size_t(h) * size_t(d_rel), rp, d_rel);
                        }
                    }
                    for (int h = 0; h < g_count; ++h) {
                        const float s = row_scores[h];
                        tile_scores[h * TILE + ti] = s;
                        if (s > tile_max[h]) tile_max[h] = s;
                    }
                }

                // Online softmax update per query head.
                for (int h = 0; h < g_count; ++h) {
                    const float m_old = m_state[h];
                    const float m_new = (l_state[h] > 0.f) ? std::max(m_old, tile_max[h]) : tile_max[h];
                    const float alpha = (l_state[h] > 0.f) ? std::exp(m_old - m_new) : 0.f;

                    float tile_sum = 0.f;
                    if (std::isfinite(m_new)) {
                        for (int ti = 0; ti < tn; ++ti) {
                            const float d = tile_scores[h * TILE + ti] - m_new;
                            const float p = (d > -88.f) ? std::exp(d) : 0.f;
                            tile_probs[ti * MAX_G_CHUNK + h] = p;
                            tile_sum += p;
                        }
                    } else {
                        for (int ti = 0; ti < tn; ++ti) tile_probs[ti * MAX_G_CHUNK + h] = 0.f;
                    }

                    float* oh = acc_base + size_t(h) * size_t(B);
                    if (alpha == 0.f) {
                        if (l_state[h] > 0.f) std::fill_n(oh, B, 0.f);
                    } else if (alpha != 1.f) {
                        for (int j = 0; j < B; ++j) oh[j] *= alpha;
                    }
                    l_state[h] = l_state[h] * alpha + tile_sum;
                    m_state[h] = m_new;
                }

                // Pass 2: V tile.
                for (int ti = 0; ti < tn; ++ti) {
                    const uint16_t* vp = kv.val_ptr(kv_head, t0 + ti);
                    dq_opt::axpy_f16_group(acc_base, B, g_count,
                                           tile_probs + ti * MAX_G_CHUNK, vp, B);
                }
            }

            for (int h = 0; h < g_count; ++h) {
                const float inv_l = (l_state[h] > 0.f && std::isfinite(l_state[h])) ? (1.f / l_state[h]) : 0.f;
                float* oh = acc_base + size_t(h) * size_t(B);
                for (int j = 0; j < B; ++j) oh[j] *= inv_l;
            }
        }
    };

    if (pool.threads() > 1 && F > 1 && nidx >= 16) {
        pool.parallel_for(F, [&](int fb, int fe) {
            for (int kv_head = fb; kv_head < fe; ++kv_head) run_kv_head(kv_head);
        }, 1);
    } else {
        for (int kv_head = 0; kv_head < F; ++kv_head) run_kv_head(kv_head);
    }
}

struct PrefillScratch {
    V H_buf, pre_loop_h;
    std::vector<V> block_bufs, pre_loop_bs, prev_bs;
    V prev_h;
    V q_hs, k_hs, v_hs, mlp_hs;
    V q_in, k_in, v_in, mlp_in;
    V msg_all; // [M * 4 * D]
    V attn_out, conv_out, mlp_out;
    V Q, Kbuf, Vbuf, Rbuf, Sbuf, Gbuf, Y_attn;
    V k_dyn, v_dyn;
    V router;
    V ExX, ExG, ExU, ExGU, ExY, ExAllY;
    std::vector<std::vector<std::pair<int, float>>> by_expert;
    std::vector<int> active_experts;
    std::vector<size_t> exp_off;
    std::vector<const float*> ptr_scratch;

    void ensure(int M, int D, int A, int F, int B, int d_rel, int K, int n_experts, int max_blocks) {
        auto grow = [](V& v, size_t n) {
            if (v.size() < n) v.resize(n);
        };
        const size_t MD = size_t(M) * size_t(D);
        grow(H_buf, MD);
        grow(pre_loop_h, MD);
        grow(prev_h, MD);
        if (int(block_bufs.size()) < max_blocks) block_bufs.resize(max_blocks);
        if (int(pre_loop_bs.size()) < max_blocks) pre_loop_bs.resize(max_blocks);
        if (int(prev_bs.size()) < max_blocks) prev_bs.resize(max_blocks);
        for (int b = 0; b < max_blocks; ++b) {
            grow(block_bufs[b], MD);
            grow(pre_loop_bs[b], MD);
            grow(prev_bs[b], MD);
        }
        grow(q_hs, MD);
        grow(k_hs, MD);
        grow(v_hs, MD);
        grow(mlp_hs, MD);
        grow(q_in, MD);
        grow(k_in, MD);
        grow(v_in, MD);
        grow(mlp_in, MD);
        grow(msg_all, size_t(M) * 4 * size_t(D));
        grow(attn_out, MD);
        grow(conv_out, MD);
        grow(mlp_out, MD);
        grow(Q, size_t(M) * size_t(A) * size_t(B));
        grow(Kbuf, size_t(M) * size_t(F) * size_t(B));
        grow(Vbuf, size_t(M) * size_t(F) * size_t(B));
        grow(Rbuf, size_t(M) * size_t(A) * size_t(d_rel));
        grow(Sbuf, size_t(M) * size_t(A));
        grow(Gbuf, size_t(M) * size_t(A) * size_t(B));
        grow(Y_attn, size_t(M) * size_t(A) * size_t(B));
        grow(k_dyn, size_t(M) * size_t(F) * size_t(K));
        grow(v_dyn, size_t(M) * size_t(F) * size_t(K));
        grow(router, size_t(M) * size_t(n_experts));
        if (int(by_expert.size()) < n_experts) by_expert.resize(n_experts);
        ptr_scratch.resize(size_t(max_blocks + 2));
    }
};

struct InklingEngine {
    Config cfg;
    int num_loop_layers = 0;
    int num_slots = 0;
    int max_blocks = 0;
    int pos = 0;
    int cpuThreads = 1;
    int prefillChunk = 64;
    bool use_fast_sdot = true;
    uint64_t rng_state = 0x123456789ABCDEF0ull;
    uint64_t mem_pressure_events = 0;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;

    std::map<S, Matrix> tensors;
    std::map<S, V> vec_cache;
    std::vector<V> rel_proj_t;       // per layer [extent * d_rel]
    std::vector<V> post_attn_conv_w; // per layer [D * K]
    std::vector<V> post_mlp_conv_w;  // per layer [D * K]
    std::vector<V> k_sconv_w;        // sliding: [F*B*K]; full: [K * F*B]
    std::vector<V> v_sconv_w;        // sliding: [F*B*K]; full: [K * F*B]
    V message_queries;               // [num_loop_layers * 4 * D]
    std::vector<uint8_t> layer_has_fused_gu;
    std::vector<int> layer_inter_dim;
    int vocab_rows = 0;
    int active_vocab = 0;

    std::vector<SlotState> slots;
    Snapshot snap;
    ThreadPool pool;

    // Step scratch buffers
    V s_h, s_pre_loop_h, s_prev_h, s_res, s_new_h;
    std::vector<V> s_block_states, s_pre_loop_bs, s_prev_bs;
    std::vector<const float*> s_bs_ptrs;
    V s_norm_stack, s_res_scores;
    V s_attn_in_3, s_msg_4;
    V s_q_hs, s_k_hs, s_v_hs, s_mlp_hs;
    V s_mg_cat, s_mg_g, s_mg_f, s_mg_m;
    V s_q, s_k, s_v, s_k_conv, s_v_conv, s_k_dyn, s_v_dyn;
    V s_rel, s_sink, s_attn_y, s_gate, s_attn_out, s_conv_out, s_mlp_out;
    V s_router, s_scores, s_biased, s_weights, s_logits;
    V s_exp_outs;
    std::vector<int> s_order;
    QuantizedVec qv_a, qv_b, qv_c;
    PrefillScratch pf;

    static S env_str(const char* name) {
#if defined(_MSC_VER)
        char* buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&buf, &len, name) != 0 || !buf) return "";
        S val(buf);
        std::free(buf);
        return val;
#else
        const char* v = std::getenv(name);
        return v ? S(v) : "";
#endif
    }

    InklingEngine(const int* ic, const float* fc, const uint8_t* sliding_mask) : pool(1) {
        check(ic != nullptr && fc != nullptr && sliding_mask != nullptr, "null inkling config");
        cfg.D = ic[0];
        cfg.L = ic[1];
        cfg.loop_start = ic[2];
        cfg.loop_end = ic[3];
        cfg.loop_passes = ic[4];
        cfg.loop_gate_rank = ic[5];
        cfg.A = ic[6];
        cfg.F = ic[7];
        cfg.B = ic[8];
        cfg.sliding_window = ic[9];
        cfg.d_rel = ic[10];
        cfg.rel_extent = ic[11];
        cfg.log_scaling_n_floor = ic[12];
        cfg.n_layers_per_block = ic[13];
        cfg.conv_kernel = ic[14];
        cfg.top_k = ic[15];
        cfg.n_experts = ic[16];
        cfg.unpadded_vocab = ic[17];
        cfg.context = ic[18];

        cfg.rms_eps = fc[0];
        cfg.log_scaling_alpha = fc[1];
        cfg.qk_l2_clip = fc[2];
        cfg.rel_l2_clip = fc[3];
        cfg.route_scale = fc[4];
        cfg.mlp_gate_softcap = fc[5];
        cfg.mlp_up_softcap = fc[6];
        cfg.final_logit_softcap = fc[7];

        check(cfg.D > 0 && cfg.L >= 1 && cfg.A > 0 && cfg.F > 0 && cfg.A % cfg.F == 0 && cfg.B > 0,
              "inkling dims");
        check(cfg.loop_start >= 0 && cfg.loop_end >= cfg.loop_start && cfg.loop_end <= cfg.L,
              "inkling loop bounds");
        check(cfg.loop_passes >= 1, "inkling loop_passes");
        check(cfg.d_rel > 0 && cfg.rel_extent > 0 && cfg.sliding_window > 0, "inkling rel/window");
        check(cfg.n_layers_per_block >= 1 && cfg.conv_kernel >= 1, "inkling block/conv");
        check(cfg.top_k >= 1 && cfg.n_experts >= cfg.top_k, "inkling experts");
        check(cfg.unpadded_vocab > 0 && cfg.context > 0 && cfg.log_scaling_n_floor >= 1,
              "inkling vocab/ctx");
        if (cfg.loop_passes > 1 && cfg.loop_end > cfg.loop_start) {
            check(cfg.loop_start > 0 && cfg.loop_gate_rank > 0, "inkling loop config");
        }

        cfg.sliding_mask.assign(sliding_mask, sliding_mask + cfg.L);
        num_loop_layers = cfg.loop_end - cfg.loop_start;
        num_slots = cfg.L + (cfg.loop_passes - 1) * num_loop_layers;
        max_blocks = (cfg.L + cfg.n_layers_per_block - 1) / cfg.n_layers_per_block + 2;
        slots.resize(num_slots);

        if (env_str("DEARQWEN_EXACT_CPU") == "1") {
            use_fast_sdot = false;
        }
        if (S ce = env_str("DEARQWEN_PREFILL_CHUNK"); !ce.empty()) {
            int cv = std::atoi(ce.c_str());
            if (cv >= 1) prefillChunk = std::clamp(cv, 1, 64);
        }
    }

    int slot_for(int layer_idx, int pass_idx) const {
        if (pass_idx == 0) return layer_idx;
        return cfg.L + (pass_idx - 1) * num_loop_layers + (layer_idx - cfg.loop_start);
    }

    bool is_sliding_layer(int layer_idx) const {
        return cfg.sliding_mask[layer_idx] != 0;
    }

    bool is_block_boundary(int layer_idx) const {
        return (layer_idx % cfg.n_layers_per_block) == 0;
    }

    bool has_tensor(const S& name) const {
        return tensors.find(name) != tensors.end();
    }

    const Matrix& get(const S& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing inkling tensor: " + name);
        return it->second;
    }

    const V& vec_ref(const S& name, int n) const {
        auto it = vec_cache.find(name);
        if (it == vec_cache.end()) throw std::runtime_error("uncached inkling vector: " + name);
        check(int(it->second.size()) == n, "inkling vector size: " + name);
        return it->second;
    }

    static V read_dense_f32(const Matrix& m) {
        check(!m.bits, "expected unquantized tensor");
        V out(m.weights.count);
        for (size_t i = 0; i < m.weights.count; ++i) out[i] = m.weights.at(i);
        return out;
    }

    void init_metadata() {
        const int D = cfg.D, L = cfg.L, A = cfg.A, F = cfg.F, B = cfg.B;
        const int K = cfg.conv_kernel;
        const int C = F * B;

        auto cache_vec = [&](const S& name, int expected) {
            const auto& m = get(name);
            check(!m.bits && m.weights.count == size_t(expected), "inkling vector shape: " + name);
            vec_cache.emplace(name, read_dense_f32(m));
        };

        vec_cache.clear();
        cache_vec("embed_norm", D);
        cache_vec("norm", D);
        cache_vec("final_input.query", D);

        // Cache message_input.query ([num_loop_layers, 4, D])
        if (cfg.loop_passes > 1 && num_loop_layers > 0 && has_tensor("message_input.query")) {
            const auto& mq = get("message_input.query");
            check(!mq.bits && mq.weights.count == size_t(num_loop_layers) * 4 * size_t(D),
                  "message_input.query shape");
            message_queries = read_dense_f32(mq);
        }

        // Precompute per-layer transposed rel_proj and conv kernels.
        rel_proj_t.assign(L, {});
        post_attn_conv_w.assign(L, {});
        post_mlp_conv_w.assign(L, {});
        k_sconv_w.assign(L, {});
        v_sconv_w.assign(L, {});
        layer_has_fused_gu.assign(L, 0);
        layer_inter_dim.assign(L, 0);

        for (int i = 0; i < L; ++i) {
            const S p = "layers." + std::to_string(i) + ".";
            const S ap = p + "self_attn.";
            const S mp = p + "mlp.";
            const bool sliding = is_sliding_layer(i);
            const int extent = sliding ? cfg.sliding_window : cfg.rel_extent;

            if (sliding) {
                cache_vec(p + "input_layernorm", D);
            } else {
                cache_vec(p + "q_input_layernorm", D);
                cache_vec(p + "k_input_layernorm", D);
                cache_vec(p + "v_input_layernorm", D);
            }
            cache_vec(p + "post_attention_layernorm", D);
            if (i > 0) {
                cache_vec(p + "attention_input.query", sliding ? D : 3 * D);
            }
            cache_vec(p + "mlp_input.query", D);
            cache_vec(ap + "q_scale", A * B);
            cache_vec(ap + "rel_scale", A * cfg.d_rel);
            cache_vec(mp + "gate.e_score_correction_bias", cfg.n_experts);

            // rel_proj [d_rel, extent] -> transposed [extent, d_rel]
            const auto& rp = get(ap + "rel_proj");
            check(!rp.bits && rp.weights.count == size_t(cfg.d_rel) * size_t(extent),
                  "rel_proj shape: " + ap + "rel_proj");
            V rpt(size_t(extent) * size_t(cfg.d_rel));
            for (int d = 0; d < cfg.d_rel; ++d) {
                for (int dist = 0; dist < extent; ++dist) {
                    rpt[size_t(dist) * size_t(cfg.d_rel) + d] =
                        rp.weights.at(size_t(d) * size_t(extent) + dist);
                }
            }
            rel_proj_t[i] = std::move(rpt);

            // post_attention & post_mlp convolutions ([D, K, 1] or [D, K])
            auto load_conv = [&](const S& cname, int channels) -> V {
                const auto& cm = get(cname);
                check(!cm.bits && cm.weights.count == size_t(channels) * size_t(K),
                      "conv1d shape: " + cname);
                return read_dense_f32(cm);
            };
            post_attn_conv_w[i] = load_conv(p + "post_attention_convolution.conv1d", D);
            post_mlp_conv_w[i] = load_conv(p + "post_mlp_convolution.conv1d", D);

            if (sliding) {
                k_sconv_w[i] = load_conv(ap + "k_sconv.conv1d", C);
                v_sconv_w[i] = load_conv(ap + "v_sconv.conv1d", C);
            } else {
                const auto& kw = get(ap + "k_sconv.static_weight");
                const auto& vw = get(ap + "v_sconv.static_weight");
                check(!kw.bits && kw.weights.count == size_t(K) * size_t(C), "k_sconv.static_weight shape");
                check(!vw.bits && vw.weights.count == size_t(K) * size_t(C), "v_sconv.static_weight shape");
                k_sconv_w[i] = read_dense_f32(kw);
                v_sconv_w[i] = read_dense_f32(vw);
            }

            // MoE split vs fused gate_up_proj detection.
            const auto& ed = get(mp + "switch_mlp.down_proj");
            if (has_tensor(mp + "switch_mlp.gate_up_proj")) {
                const auto& gu = get(mp + "switch_mlp.gate_up_proj");
                check(gu.rows % 2 == 0 && gu.rows / 2 == ed.cols, "gate_up_proj shape mismatch");
                layer_has_fused_gu[i] = 1;
                layer_inter_dim[i] = ed.cols;
            } else {
                const auto& eg = get(mp + "switch_mlp.gate_proj");
                check(eg.rows == ed.cols, "gate_proj / down_proj mismatch");
                layer_has_fused_gu[i] = 0;
                layer_inter_dim[i] = eg.rows;
            }
        }

        // Vocab dimensions.
        vocab_rows = get("lm_head").rows;
        active_vocab = std::min(cfg.unpadded_vocab, vocab_rows);
        check(active_vocab > 0, "inkling active_vocab");

        // Initialize KV caches and conv state buffers for all slots.
        const int slen = std::max(0, K - 1);
        const int slide_cap = std::min(cfg.context, cfg.sliding_window);
        auto init_slot = [&](int slot, int layer_idx) {
            SlotState& ss = slots[slot];
            ss.is_sliding = is_sliding_layer(layer_idx);
            if (ss.is_sliding) ss.sliding_kv.init(slide_cap, F, B);
            else ss.full_kv.init(cfg.context, F, B);
            ss.conv_k.assign(size_t(C) * size_t(slen), 0.f);
            ss.conv_v.assign(size_t(C) * size_t(slen), 0.f);
            ss.conv_post_attn.assign(size_t(D) * size_t(slen), 0.f);
            ss.conv_post_mlp.assign(size_t(D) * size_t(slen), 0.f);
        };
        for (int i = 0; i < L; ++i) init_slot(i, i);
        for (int p = 1; p < cfg.loop_passes; ++p) {
            for (int i = cfg.loop_start; i < cfg.loop_end; ++i) {
                init_slot(slot_for(i, p), i);
            }
        }

        // Allocate step scratch buffers.
        s_h.resize(D);
        s_pre_loop_h.resize(D);
        s_prev_h.resize(D);
        s_res.resize(D);
        s_new_h.resize(D);
        s_block_states.assign(max_blocks, V(D, 0.f));
        s_pre_loop_bs.assign(max_blocks, V(D, 0.f));
        s_prev_bs.assign(max_blocks, V(D, 0.f));
        s_bs_ptrs.resize(size_t(max_blocks + 2));
        s_norm_stack.resize(size_t(max_blocks + 2) * size_t(D));
        s_res_scores.resize(size_t(max_blocks + 2));
        s_attn_in_3.resize(3 * size_t(D));
        s_msg_4.resize(4 * size_t(D));
        s_q_hs.resize(D);
        s_k_hs.resize(D);
        s_v_hs.resize(D);
        s_mlp_hs.resize(D);
        s_mg_cat.resize(2 * size_t(D));
        s_mg_g.resize(std::max(cfg.loop_gate_rank, 1));
        s_mg_f.resize(D);
        s_mg_m.resize(D);
        s_q.resize(size_t(A) * size_t(B));
        s_k.resize(C);
        s_v.resize(C);
        s_k_conv.resize(C);
        s_v_conv.resize(C);
        s_k_dyn.resize(size_t(F) * size_t(K));
        s_v_dyn.resize(size_t(F) * size_t(K));
        s_rel.resize(size_t(A) * size_t(cfg.d_rel));
        s_sink.resize(A);
        s_attn_y.resize(size_t(A) * size_t(B));
        s_gate.resize(size_t(A) * size_t(B));
        s_attn_out.resize(D);
        s_conv_out.resize(D);
        s_mlp_out.resize(D);
        s_router.resize(cfg.n_experts);
        s_scores.resize(cfg.n_experts);
        s_biased.resize(cfg.n_experts);
        s_weights.resize(cfg.top_k);
        s_order.resize(cfg.n_experts);
        s_exp_outs.resize(size_t(cfg.top_k) * size_t(D));
        s_logits.resize(active_vocab);
    }

    bool can_sdot(const Matrix& m) const {
        if (!use_fast_sdot || m.bits == 0 || (m.cols % 64 != 0) || !cpu_features().dotprod) {
            return false;
        }
        if (m.is_gguf()) {
            int be = 0, bb = 0;
            return gguf_block_info(m.bits, be, bb) && (m.cols % be == 0);
        }
        return true;
    }

    bool qv_matches(const Matrix& m, const QuantizedVec& qv) const {
        if (!can_sdot(m) || qv.cols != m.cols) return false;
        if ((m.bits == 2 || m.bits == DQ_GGUF_Q2_0) && !qv.has_q2) return false;
        if (m.bits == 4 && !m.is_nvfp4() && !qv.has_q4) return false;
        return true;
    }

    void mv_into(const S& name, const float* x, float* y, int out, int bank = 0) {
        const auto& m = get(name);
        check(m.rows == out, "inkling proj rows: " + name);
        if (can_sdot(m)) {
            m.run_sdot_into(x, y, size_t(bank), &pool, qv_a, false);
        } else {
            m.run_into(x, y, size_t(bank), &pool);
        }
    }

    void mv_prequant_into(const S& name, const float* x, const QuantizedVec& qv,
                          float* y, int out, int bank = 0) {
        const auto& m = get(name);
        check(m.rows == out, "inkling proj rows: " + name);
        if (qv_matches(m, qv)) {
            m.run_sdot_prequant_into(qv, y, size_t(bank), &pool);
        } else {
            mv_into(name, x, y, out, bank);
        }
    }

    void gemm_into(const S& name, const float* X, int batch, float* Y, int out, int bank = 0) {
        const auto& m = get(name);
        check(m.rows == out && batch > 0, "inkling gemm rows: " + name);
        if (batch == 1) {
            mv_into(name, X, Y, out, bank);
            return;
        }
        const bool fast_q = can_sdot(m);
        m.gemm_into(X, batch, Y, size_t(bank), &pool, fast_q);
    }

    void apply_message_gate(const S& gprefix, float* hs, const float* msg) {
        const int D = cfg.D;
        const int rank = cfg.loop_gate_rank;
        std::memcpy(s_mg_cat.data(), hs, size_t(D) * sizeof(float));
        unweighted_rmsnorm(s_mg_cat.data(), D, cfg.rms_eps);
        std::memcpy(s_mg_cat.data() + D, msg, size_t(D) * sizeof(float));
        unweighted_rmsnorm(s_mg_cat.data() + D, D, cfg.rms_eps);
        mv_into(gprefix + "down_proj", s_mg_cat.data(), s_mg_g.data(), rank);
        mv_into(gprefix + "forget_gate_proj", s_mg_g.data(), s_mg_f.data(), D);
        mv_into(gprefix + "message_gate_proj", s_mg_g.data(), s_mg_m.data(), D);
        for (int j = 0; j < D; ++j) {
            const float f = std::tanh(s_mg_f[j]);
            const float m = std::tanh(s_mg_m[j]);
            hs[j] = (1.f - f) * hs[j] + m * msg[j];
        }
    }

    void run_moe_step(int layer_idx, const S& mp, const float* x, float* out_d) {
        const int D = cfg.D, K = cfg.top_k, E = cfg.n_experts;
        const int inter = layer_inter_dim[layer_idx];
        const bool fused = layer_has_fused_gu[layer_idx] != 0;
        const float gate_cap = cfg.mlp_gate_softcap;
        const float up_cap = cfg.mlp_up_softcap;

        mv_into(mp + "gate", x, s_router.data(), E);
        const auto& bias = vec_ref(mp + "gate.e_score_correction_bias", E);
        for (int e = 0; e < E; ++e) {
            check(std::isfinite(s_router[e]), "inkling router NaN");
            const float sc = sigmoid(s_router[e]);
            s_scores[e] = sc;
            s_biased[e] = sc + bias[e];
        }
        std::iota(s_order.begin(), s_order.end(), 0);
        std::partial_sort(s_order.begin(), s_order.begin() + K, s_order.end(),
                          [&](int a, int b) { return s_biased[a] > s_biased[b]; });
        float sum_w = 0.f;
        for (int k = 0; k < K; ++k) {
            const float w = s_scores[s_order[k]];
            s_weights[k] = w;
            sum_w += w;
        }
        const float inv_w = cfg.route_scale / (sum_w + 1e-20f);
        for (int k = 0; k < K; ++k) s_weights[k] *= inv_w;

        const Matrix& ed = get(mp + "switch_mlp.down_proj");
        const Matrix* egu = fused ? &get(mp + "switch_mlp.gate_up_proj") : nullptr;
        const Matrix* eg = fused ? nullptr : &get(mp + "switch_mlp.gate_proj");
        const Matrix* eu = fused ? nullptr : &get(mp + "switch_mlp.up_proj");

        bool need_q2 = false, need_q4 = false;
        if (fused) {
            need_q2 = (egu->bits == 2 || egu->bits == DQ_GGUF_Q2_0);
            need_q4 = (egu->bits == 4 && !egu->is_nvfp4());
        } else {
            need_q2 = (eg->bits == 2 || eg->bits == DQ_GGUF_Q2_0 ||
                       eu->bits == 2 || eu->bits == DQ_GGUF_Q2_0);
            need_q4 = (eg->bits == 4 && !eg->is_nvfp4()) || (eu->bits == 4 && !eu->is_nvfp4());
        }
        const bool pq_ok = (D % 64 == 0) && use_fast_sdot && cpu_features().dotprod &&
                           ((fused && can_sdot(*egu)) || (!fused && can_sdot(*eg) && can_sdot(*eu)));
        if (pq_ok) quantize_input(x, D, qv_a, need_q2, need_q4);

        auto run_one = [&](int k_i, V& tl_g, V& tl_u, V& tl_gu, QuantizedVec& tl_qv_down) {
            const size_t eidx = size_t(s_order[k_i]);
            float* dst = s_exp_outs.data() + size_t(k_i) * size_t(D);
            const float* act_g = nullptr;
            if (fused) {
                if (int(tl_gu.size()) < 2 * inter) tl_gu.resize(2 * inter);
                if (pq_ok && qv_matches(*egu, qv_a)) {
                    egu->run_sdot_prequant_into(qv_a, tl_gu.data(), eidx, nullptr);
                } else {
                    egu->run_into(x, tl_gu.data(), eidx, nullptr);
                }
                const float* up = tl_gu.data() + inter;
                for (int j = 0; j < inter; ++j) {
                    tl_gu[j] = situ_f32(tl_gu[j], gate_cap) * softcap_f32(up[j], up_cap);
                }
                act_g = tl_gu.data();
            } else {
                if (int(tl_g.size()) < inter) tl_g.resize(inter);
                if (int(tl_u.size()) < inter) tl_u.resize(inter);
                if (pq_ok && qv_matches(*eg, qv_a) && qv_matches(*eu, qv_a)) {
                    eg->run_sdot_prequant_into(qv_a, tl_g.data(), eidx, nullptr);
                    eu->run_sdot_prequant_into(qv_a, tl_u.data(), eidx, nullptr);
                } else {
                    eg->run_into(x, tl_g.data(), eidx, nullptr);
                    eu->run_into(x, tl_u.data(), eidx, nullptr);
                }
                for (int j = 0; j < inter; ++j) {
                    tl_g[j] = situ_f32(tl_g[j], gate_cap) * softcap_f32(tl_u[j], up_cap);
                }
                act_g = tl_g.data();
            }
            if (can_sdot(ed)) {
                ed.run_sdot_into(act_g, dst, eidx, nullptr, tl_qv_down, false);
            } else {
                ed.run_into(act_g, dst, eidx, nullptr);
            }
        };

        if (K == 1 || pool.threads() <= 1) {
            V tl_g, tl_u, tl_gu;
            QuantizedVec tl_qv_down;
            for (int k_i = 0; k_i < K; ++k_i) run_one(k_i, tl_g, tl_u, tl_gu, tl_qv_down);
        } else {
            pool.parallel_for(K, [&](int ib, int ie) {
                thread_local V tl_g, tl_u, tl_gu;
                thread_local QuantizedVec tl_qv_down;
                for (int k_i = ib; k_i < ie; ++k_i) run_one(k_i, tl_g, tl_u, tl_gu, tl_qv_down);
            }, 1);
        }

        std::fill_n(out_d, D, 0.f);
        for (int k_i = 0; k_i < K; ++k_i) {
            axpy_f32(out_d, s_weights[k_i], s_exp_outs.data() + size_t(k_i) * size_t(D), D);
        }
    }

    void run_layer_step(int i, int pass_idx, const float* h_in,
                        std::vector<V>& block_states, int& n_blocks,
                        const float* messages_4xD, int cur_pos, float* h_out) {
        const int D = cfg.D, A = cfg.A, F = cfg.F, B = cfg.B;
        const int K = cfg.conv_kernel;
        const int C = F * B;
        const bool sliding = is_sliding_layer(i);
        const int extent = sliding ? cfg.sliding_window : cfg.rel_extent;
        const float tau = sliding ? 1.f : log_scale_factor(cur_pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha);
        const float inv_sqrt_b = 1.f / std::sqrt(float(B));
        const S p = "layers." + std::to_string(i) + ".";
        const S ap = p + "self_attn.";
        const S mp = p + "mlp.";
        SlotState& slot = slots[slot_for(i, pass_idx)];

        // block_residual = hidden_states
        std::memcpy(s_res.data(), h_in, size_t(D) * sizeof(float));

        // 1. Attention input via BlockAttentionResidual (except layer 0).
        if (i == 0) {
            std::memcpy(s_q_hs.data(), h_in, size_t(D) * sizeof(float));
            std::memcpy(s_k_hs.data(), h_in, size_t(D) * sizeof(float));
            std::memcpy(s_v_hs.data(), h_in, size_t(D) * sizeof(float));
        } else {
            for (int b = 0; b < n_blocks; ++b) s_bs_ptrs[b] = block_states[b].data();
            if (sliding) {
                const auto& aq = vec_ref(p + "attention_input.query", D);
                attention_residual(aq.data(), 1, s_bs_ptrs.data(), n_blocks, h_in, D,
                                   s_norm_stack.data(), s_res_scores.data(), s_q_hs.data());
                std::memcpy(s_k_hs.data(), s_q_hs.data(), size_t(D) * sizeof(float));
                std::memcpy(s_v_hs.data(), s_q_hs.data(), size_t(D) * sizeof(float));
            } else {
                const auto& aq = vec_ref(p + "attention_input.query", 3 * D);
                attention_residual(aq.data(), 3, s_bs_ptrs.data(), n_blocks, h_in, D,
                                   s_norm_stack.data(), s_res_scores.data(), s_attn_in_3.data());
                std::memcpy(s_q_hs.data(), s_attn_in_3.data(), size_t(D) * sizeof(float));
                std::memcpy(s_k_hs.data(), s_attn_in_3.data() + D, size_t(D) * sizeof(float));
                std::memcpy(s_v_hs.data(), s_attn_in_3.data() + 2 * size_t(D), size_t(D) * sizeof(float));
            }
        }

        // 2. Message gates (loop passes >= 1) and input layernorm.
        if (messages_4xD != nullptr) {
            if (sliding) {
                // Save base attn_input into q/k/v independently before gating.
                apply_message_gate(p + "q_message_gate.", s_q_hs.data(), messages_4xD);
                apply_message_gate(p + "k_message_gate.", s_k_hs.data(), messages_4xD + D);
                apply_message_gate(p + "v_message_gate.", s_v_hs.data(), messages_4xD + 2 * size_t(D));
                const auto& ln = vec_ref(p + "input_layernorm", D);
                rmsnorm_inplace(s_q_hs.data(), ln.data(), D, cfg.rms_eps);
                rmsnorm_inplace(s_k_hs.data(), ln.data(), D, cfg.rms_eps);
                rmsnorm_inplace(s_v_hs.data(), ln.data(), D, cfg.rms_eps);
            } else {
                apply_message_gate(p + "q_message_gate.", s_q_hs.data(), messages_4xD);
                apply_message_gate(p + "k_message_gate.", s_k_hs.data(), messages_4xD + D);
                apply_message_gate(p + "v_message_gate.", s_v_hs.data(), messages_4xD + 2 * size_t(D));
                rmsnorm_inplace(s_q_hs.data(), vec_ref(p + "q_input_layernorm", D).data(), D, cfg.rms_eps);
                rmsnorm_inplace(s_k_hs.data(), vec_ref(p + "k_input_layernorm", D).data(), D, cfg.rms_eps);
                rmsnorm_inplace(s_v_hs.data(), vec_ref(p + "v_input_layernorm", D).data(), D, cfg.rms_eps);
            }
        } else {
            if (sliding) {
                const auto& ln = vec_ref(p + "input_layernorm", D);
                rmsnorm_inplace(s_q_hs.data(), ln.data(), D, cfg.rms_eps);
                std::memcpy(s_k_hs.data(), s_q_hs.data(), size_t(D) * sizeof(float));
                std::memcpy(s_v_hs.data(), s_q_hs.data(), size_t(D) * sizeof(float));
            } else {
                rmsnorm_inplace(s_q_hs.data(), vec_ref(p + "q_input_layernorm", D).data(), D, cfg.rms_eps);
                rmsnorm_inplace(s_k_hs.data(), vec_ref(p + "k_input_layernorm", D).data(), D, cfg.rms_eps);
                rmsnorm_inplace(s_v_hs.data(), vec_ref(p + "v_input_layernorm", D).data(), D, cfg.rms_eps);
            }
        }

        // 3. Self-attention projections (Q, K, V, R, Sink, Gate).
        auto prepare_qv = [&](const float* x, const Matrix* const* ms, int nm, QuantizedVec& qv) -> bool {
            bool any_sdot = false, nq2 = false, nq4 = false;
            for (int j = 0; j < nm; ++j) {
                if (can_sdot(*ms[j])) {
                    any_sdot = true;
                    if (ms[j]->bits == 2 || ms[j]->bits == DQ_GGUF_Q2_0) nq2 = true;
                    if (ms[j]->bits == 4 && !ms[j]->is_nvfp4()) nq4 = true;
                }
            }
            if (any_sdot) quantize_input(x, D, qv, nq2, nq4);
            return any_sdot;
        };

        const Matrix& m_q = get(ap + "q_proj");
        const Matrix& m_k = get(ap + "k_proj");
        const Matrix& m_v = get(ap + "v_proj");
        const Matrix& m_r = get(ap + "r_proj");
        const Matrix& m_s = get(ap + "sink_proj");
        const Matrix& m_g = get(ap + "gate_proj");
        const Matrix* q_siblings[] = {&m_q, &m_r, &m_s, &m_g};
        const bool pq_q = prepare_qv(s_q_hs.data(), q_siblings, 4, qv_a);
        if (pq_q) {
            mv_prequant_into(ap + "q_proj", s_q_hs.data(), qv_a, s_q.data(), A * B);
            mv_prequant_into(ap + "r_proj", s_q_hs.data(), qv_a, s_rel.data(), A * cfg.d_rel);
            mv_prequant_into(ap + "sink_proj", s_q_hs.data(), qv_a, s_sink.data(), A);
            mv_prequant_into(ap + "gate_proj", s_q_hs.data(), qv_a, s_gate.data(), A * B);
        } else {
            mv_into(ap + "q_proj", s_q_hs.data(), s_q.data(), A * B);
            mv_into(ap + "r_proj", s_q_hs.data(), s_rel.data(), A * cfg.d_rel);
            mv_into(ap + "sink_proj", s_q_hs.data(), s_sink.data(), A);
            mv_into(ap + "gate_proj", s_q_hs.data(), s_gate.data(), A * B);
        }

        if (sliding && messages_4xD == nullptr && pq_q && qv_matches(m_k, qv_a) && qv_matches(m_v, qv_a)) {
            mv_prequant_into(ap + "k_proj", s_k_hs.data(), qv_a, s_k.data(), C);
            mv_prequant_into(ap + "v_proj", s_v_hs.data(), qv_a, s_v.data(), C);
        } else {
            mv_into(ap + "k_proj", s_k_hs.data(), s_k.data(), C);
            mv_into(ap + "v_proj", s_v_hs.data(), s_v.data(), C);
        }

        // 4. Short conv on K and V (static for sliding, dynamic for full).
        if (sliding) {
            static_sconv_step(k_sconv_w[i].data(), C, K, slot.conv_k.data(), s_k.data(), s_k_conv.data());
            static_sconv_step(v_sconv_w[i].data(), C, K, slot.conv_v.data(), s_v.data(), s_v_conv.data());
        } else {
            mv_into(ap + "k_sconv.weight_proj", s_k_hs.data(), s_k_dyn.data(), F * K);
            mv_into(ap + "v_sconv.weight_proj", s_v_hs.data(), s_v_dyn.data(), F * K);
            dynamic_sconv_step(k_sconv_w[i].data(), s_k_dyn.data(), F, B, K,
                               slot.conv_k.data(), s_k.data(), s_k_conv.data());
            dynamic_sconv_step(v_sconv_w[i].data(), s_v_dyn.data(), F, B, K,
                               slot.conv_v.data(), s_v.data(), s_v_conv.data());
        }

        // 5. Q/R scaled L2 clip (+ log_scale on full), K L2 clip, V unweighted RMSNorm.
        const auto& qs = vec_ref(ap + "q_scale", A * B);
        const auto& rs = vec_ref(ap + "rel_scale", A * cfg.d_rel);
        for (int h = 0; h < A; ++h) {
            scaled_l2_clip_head(s_q.data() + size_t(h) * B, qs.data() + size_t(h) * B,
                                B, cfg.qk_l2_clip, tau);
            scaled_l2_clip_head(s_rel.data() + size_t(h) * cfg.d_rel, rs.data() + size_t(h) * cfg.d_rel,
                                cfg.d_rel, cfg.rel_l2_clip, tau);
        }
        for (int h = 0; h < F; ++h) {
            l2_clip_inplace(s_k_conv.data() + size_t(h) * B, B, cfg.qk_l2_clip);
            unweighted_rmsnorm(s_v_conv.data() + size_t(h) * B, B, cfg.rms_eps);
        }

        // 6. Append K/V and run attention with relative bias + sink.
        if (sliding) {
            slot.sliding_kv.append(s_k_conv.data(), s_v_conv.data());
            const int kv_start = std::max(0, cur_pos - cfg.sliding_window + 1);
            gqa_inkling_attention(s_q.data(), slot.sliding_kv,
                                  s_rel.data(), rel_proj_t[i].data(), cfg.d_rel, extent, s_sink.data(),
                                  cur_pos, kv_start, A, F, B, s_attn_y.data(), pool, inv_sqrt_b);
        } else {
            slot.full_kv.append(s_k_conv.data(), s_v_conv.data());
            gqa_inkling_attention(s_q.data(), slot.full_kv,
                                  s_rel.data(), rel_proj_t[i].data(), cfg.d_rel, extent, s_sink.data(),
                                  cur_pos, 0, A, F, B, s_attn_y.data(), pool, inv_sqrt_b);
        }

        // 7. Sigmoid gate on attention output -> o_proj -> post_attention_convolution.
        for (int j = 0; j < A * B; ++j) s_attn_y[j] *= sigmoid(s_gate[j]);
        mv_into(ap + "o_proj", s_attn_y.data(), s_attn_out.data(), D);
        static_sconv_step(post_attn_conv_w[i].data(), D, K,
                          slot.conv_post_attn.data(), s_attn_out.data(), s_conv_out.data());

        // 8. Block boundary residual logic (exact match with modeling_inkling2_loop.py).
        float* attn_res_for_mlp = s_conv_out.data();
        if (is_block_boundary(i)) {
            std::memcpy(s_new_h.data(), s_conv_out.data(), size_t(D) * sizeof(float));
            // Inside this layer, mlp_input sees block_states WITH block_residual appended!
            for (int b = 0; b < n_blocks; ++b) s_bs_ptrs[b] = block_states[b].data();
            s_bs_ptrs[n_blocks] = s_res.data();
            const int local_n_blocks = n_blocks + 1;
            const auto& mq = vec_ref(p + "mlp_input.query", D);
            attention_residual(mq.data(), 1, s_bs_ptrs.data(), local_n_blocks, attn_res_for_mlp, D,
                               s_norm_stack.data(), s_res_scores.data(), s_mlp_hs.data());
        } else {
            for (int j = 0; j < D; ++j) {
                const float v = s_res[j] + s_conv_out[j];
                s_new_h[j] = v;
                s_conv_out[j] = v;
            }
            for (int b = 0; b < n_blocks; ++b) s_bs_ptrs[b] = block_states[b].data();
            const auto& mq = vec_ref(p + "mlp_input.query", D);
            attention_residual(mq.data(), 1, s_bs_ptrs.data(), n_blocks, attn_res_for_mlp, D,
                               s_norm_stack.data(), s_res_scores.data(), s_mlp_hs.data());
        }

        // 9. Optional MLP message gate -> post_attention_layernorm -> MoE -> post_mlp_convolution.
        if (messages_4xD != nullptr) {
            apply_message_gate(p + "mlp_message_gate.", s_mlp_hs.data(), messages_4xD + 3 * size_t(D));
        }
        rmsnorm_inplace(s_mlp_hs.data(), vec_ref(p + "post_attention_layernorm", D).data(), D, cfg.rms_eps);
        run_moe_step(i, mp, s_mlp_hs.data(), s_mlp_out.data());
        static_sconv_step(post_mlp_conv_w[i].data(), D, K,
                          slot.conv_post_mlp.data(), s_mlp_out.data(), s_conv_out.data());

        // 10. residual + mlp_out.
        for (int j = 0; j < D; ++j) h_out[j] = s_new_h[j] + s_conv_out[j];

        // 11. Outside layer: if block boundary, append block_residual to block_states.
        if (is_block_boundary(i)) {
            check(n_blocks < max_blocks, "inkling block_states overflow");
            std::memcpy(block_states[n_blocks].data(), s_res.data(), size_t(D) * sizeof(float));
            ++n_blocks;
        }
    }

    void compute_lm_head_and_sample_logits(const float* h) {
        const auto& lm = get("lm_head");
        if (can_sdot(lm)) {
            quantize_input(h, cfg.D, qv_a, lm.bits == 2 || lm.bits == DQ_GGUF_Q2_0,
                           lm.bits == 4 && !lm.is_nvfp4());
            auto work = [&](int rb, int re) {
                lm.run_sdot_range(qv_a, s_logits.data(), 0, rb, re);
            };
            if (pool.threads() > 1 && active_vocab >= 64) {
                pool.parallel_for(active_vocab, work, std::max(4, (active_vocab / (pool.threads() * 4)) & ~3));
            } else {
                work(0, active_vocab);
            }
        } else {
            auto work = [&](int rb, int re) {
                for (int r = rb; r < re; ++r) s_logits[r] = lm.product(size_t(r), h);
            };
            if (pool.threads() > 1 && active_vocab >= 64) {
                pool.parallel_for(active_vocab, work, std::max(4, active_vocab / (pool.threads() * 4)));
            } else {
                work(0, active_vocab);
            }
        }
        const float cap = cfg.final_logit_softcap;
        for (int r = 0; r < active_vocab; ++r) s_logits[r] = softcap_f32(s_logits[r], cap);
        check(std::all_of(s_logits.begin(), s_logits.end(), [](float v) { return std::isfinite(v); }),
              "invalid inkling logits");
    }

    int step_sample(int id, bool predict, float temp, float top_p, int top_k, uint64_t seed) {
        auto t0 = std::chrono::steady_clock::now();
        const int D = cfg.D;
        const auto& emb = get("embed_tokens");
        check(pos < cfg.context && id >= 0 && id < emb.rows && emb.cols == D,
              "inkling token / context overflow");

        emb.unpack(size_t(id), s_h.data());
        rmsnorm_inplace(s_h.data(), vec_ref("embed_norm", D).data(), D, cfg.rms_eps);

        int n_blocks = 0;

        // Pre-loop layers.
        for (int i = 0; i < cfg.loop_start; ++i) {
            run_layer_step(i, 0, s_h.data(), s_block_states, n_blocks, nullptr, pos, s_h.data());
        }

        // Save pre-loop states.
        std::memcpy(s_pre_loop_h.data(), s_h.data(), size_t(D) * sizeof(float));
        const int num_pre_blocks = n_blocks;
        for (int b = 0; b < num_pre_blocks; ++b) {
            std::memcpy(s_pre_loop_bs[b].data(), s_block_states[b].data(), size_t(D) * sizeof(float));
        }

        // First loop pass (pass_idx = 0, no messages).
        for (int i = cfg.loop_start; i < cfg.loop_end; ++i) {
            run_layer_step(i, 0, s_h.data(), s_block_states, n_blocks, nullptr, pos, s_h.data());
        }

        // Subsequent loop passes (pass_idx = 1..loop_passes-1).
        for (int p = 1; p < cfg.loop_passes; ++p) {
            const int skip = std::min(n_blocks, num_pre_blocks + 1);
            const int n_prev_blocks = n_blocks - skip;
            for (int b = 0; b < n_prev_blocks; ++b) {
                std::memcpy(s_prev_bs[b].data(), s_block_states[skip + b].data(), size_t(D) * sizeof(float));
            }
            std::memcpy(s_prev_h.data(), s_h.data(), size_t(D) * sizeof(float));

            std::memcpy(s_h.data(), s_pre_loop_h.data(), size_t(D) * sizeof(float));
            n_blocks = num_pre_blocks;
            for (int b = 0; b < num_pre_blocks; ++b) {
                std::memcpy(s_block_states[b].data(), s_pre_loop_bs[b].data(), size_t(D) * sizeof(float));
            }

            for (int i = cfg.loop_start; i < cfg.loop_end; ++i) {
                const int ll_idx = i - cfg.loop_start;
                const float* mq = message_queries.data() + size_t(ll_idx) * 4 * size_t(D);
                for (int b = 0; b < n_prev_blocks; ++b) s_bs_ptrs[b] = s_prev_bs[b].data();
                attention_residual(mq, 4, s_bs_ptrs.data(), n_prev_blocks, s_prev_h.data(), D,
                                   s_norm_stack.data(), s_res_scores.data(), s_msg_4.data());
                run_layer_step(i, p, s_h.data(), s_block_states, n_blocks, s_msg_4.data(), pos, s_h.data());
            }
        }

        // Post-loop layers.
        for (int i = cfg.loop_end; i < cfg.L; ++i) {
            run_layer_step(i, 0, s_h.data(), s_block_states, n_blocks, nullptr, pos, s_h.data());
        }

        ++pos;
        if (!predict) return 0;

        // Final BlockAttentionResidual + norm + lm_head + softcap.
        for (int b = 0; b < n_blocks; ++b) s_bs_ptrs[b] = s_block_states[b].data();
        const auto& fq = vec_ref("final_input.query", D);
        attention_residual(fq.data(), 1, s_bs_ptrs.data(), n_blocks, s_h.data(), D,
                           s_norm_stack.data(), s_res_scores.data(), s_new_h.data());
        rmsnorm_inplace(s_new_h.data(), vec_ref("norm", D).data(), D, cfg.rms_eps);
        compute_lm_head_and_sample_logits(s_new_h.data());

        if (seed != 0) rng_state = seed;
        int tok = sample_logits(s_logits, temp, top_p, top_k);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) last_decode_tps = 1.0 / sec;
        return tok;
    }

    void run_layer_batch(int i, int pass_idx, int M, int base_pos,
                         float* H_buf, std::vector<V>& block_bufs, int& n_blocks,
                         const float* messages_Mx4xD) {
        const int D = cfg.D, A = cfg.A, F = cfg.F, B = cfg.B;
        const int K = cfg.conv_kernel;
        const int C = F * B;
        const int inter = layer_inter_dim[i];
        const bool sliding = is_sliding_layer(i);
        const bool fused = layer_has_fused_gu[i] != 0;
        const int extent = sliding ? cfg.sliding_window : cfg.rel_extent;
        const float inv_sqrt_b = 1.f / std::sqrt(float(B));
        const S p = "layers." + std::to_string(i) + ".";
        const S ap = p + "self_attn.";
        const S mp = p + "mlp.";
        SlotState& slot = slots[slot_for(i, pass_idx)];

        // Save block_residual (H_buf) in block_bufs[n_blocks] if boundary (safe scratch).
        // We copy into pf.attn_out temporarily or directly into block_bufs[n_blocks] when boundary.
        const bool boundary = is_block_boundary(i);
        float* block_res_buf = boundary ? block_bufs[n_blocks].data() : pf.conv_out.data();
        // Actually use pf.attn_out as block_res_buf until post_attn_conv finishes!
        // Save H_buf into block_bufs[n_blocks] (at boundary) or pf.mlp_out (if not boundary, untouched until step 9).
        if (boundary) {
            check(n_blocks < max_blocks, "inkling prefill block_states overflow");
            std::memcpy(block_bufs[n_blocks].data(), H_buf, size_t(M) * size_t(D) * sizeof(float));
            block_res_buf = block_bufs[n_blocks].data();
        } else {
            std::memcpy(pf.mlp_out.data(), H_buf, size_t(M) * size_t(D) * sizeof(float));
            block_res_buf = pf.mlp_out.data();
        }

        // 1. Attention input via BlockAttentionResidual per token.
        if (i == 0) {
            std::memcpy(pf.q_hs.data(), H_buf, size_t(M) * size_t(D) * sizeof(float));
            std::memcpy(pf.k_hs.data(), H_buf, size_t(M) * size_t(D) * sizeof(float));
            std::memcpy(pf.v_hs.data(), H_buf, size_t(M) * size_t(D) * sizeof(float));
        } else {
            const float* aq = sliding ? vec_ref(p + "attention_input.query", D).data()
                                      : vec_ref(p + "attention_input.query", 3 * D).data();
            for (int t = 0; t < M; ++t) {
                const size_t off = size_t(t) * size_t(D);
                for (int b = 0; b < n_blocks; ++b) pf.ptr_scratch[b] = block_bufs[b].data() + off;
                if (sliding) {
                    attention_residual(aq, 1, pf.ptr_scratch.data(), n_blocks, H_buf + off, D,
                                       s_norm_stack.data(), s_res_scores.data(), pf.q_hs.data() + off);
                    std::memcpy(pf.k_hs.data() + off, pf.q_hs.data() + off, size_t(D) * sizeof(float));
                    std::memcpy(pf.v_hs.data() + off, pf.q_hs.data() + off, size_t(D) * sizeof(float));
                } else {
                    attention_residual(aq, 3, pf.ptr_scratch.data(), n_blocks, H_buf + off, D,
                                       s_norm_stack.data(), s_res_scores.data(), s_attn_in_3.data());
                    std::memcpy(pf.q_hs.data() + off, s_attn_in_3.data(), size_t(D) * sizeof(float));
                    std::memcpy(pf.k_hs.data() + off, s_attn_in_3.data() + D, size_t(D) * sizeof(float));
                    std::memcpy(pf.v_hs.data() + off, s_attn_in_3.data() + 2 * size_t(D), size_t(D) * sizeof(float));
                }
            }
        }

        // 2. Message gates (loop passes >= 1) and layernorms.
        if (messages_Mx4xD != nullptr) {
            for (int t = 0; t < M; ++t) {
                const size_t off = size_t(t) * size_t(D);
                const float* msg = messages_Mx4xD + size_t(t) * 4 * size_t(D);
                apply_message_gate(p + "q_message_gate.", pf.q_hs.data() + off, msg);
                apply_message_gate(p + "k_message_gate.", pf.k_hs.data() + off, msg + D);
                apply_message_gate(p + "v_message_gate.", pf.v_hs.data() + off, msg + 2 * size_t(D));
            }
        }
        if (sliding) {
            const float* ln = vec_ref(p + "input_layernorm", D).data();
            for (int t = 0; t < M; ++t) {
                const size_t off = size_t(t) * size_t(D);
                rmsnorm_inplace(pf.q_hs.data() + off, ln, D, cfg.rms_eps);
                if (messages_Mx4xD != nullptr) {
                    rmsnorm_inplace(pf.k_hs.data() + off, ln, D, cfg.rms_eps);
                    rmsnorm_inplace(pf.v_hs.data() + off, ln, D, cfg.rms_eps);
                } else {
                    std::memcpy(pf.k_hs.data() + off, pf.q_hs.data() + off, size_t(D) * sizeof(float));
                    std::memcpy(pf.v_hs.data() + off, pf.q_hs.data() + off, size_t(D) * sizeof(float));
                }
            }
        } else {
            const float* qln = vec_ref(p + "q_input_layernorm", D).data();
            const float* kln = vec_ref(p + "k_input_layernorm", D).data();
            const float* vln = vec_ref(p + "v_input_layernorm", D).data();
            for (int t = 0; t < M; ++t) {
                const size_t off = size_t(t) * size_t(D);
                rmsnorm_inplace(pf.q_hs.data() + off, qln, D, cfg.rms_eps);
                rmsnorm_inplace(pf.k_hs.data() + off, kln, D, cfg.rms_eps);
                rmsnorm_inplace(pf.v_hs.data() + off, vln, D, cfg.rms_eps);
            }
        }

        // 3. Batched attention projections.
        gemm_into(ap + "q_proj", pf.q_hs.data(), M, pf.Q.data(), A * B);
        gemm_into(ap + "k_proj", pf.k_hs.data(), M, pf.Kbuf.data(), C);
        gemm_into(ap + "v_proj", pf.v_hs.data(), M, pf.Vbuf.data(), C);
        gemm_into(ap + "r_proj", pf.q_hs.data(), M, pf.Rbuf.data(), A * cfg.d_rel);
        gemm_into(ap + "sink_proj", pf.q_hs.data(), M, pf.Sbuf.data(), A);
        gemm_into(ap + "gate_proj", pf.q_hs.data(), M, pf.Gbuf.data(), A * B);
        if (!sliding) {
            gemm_into(ap + "k_sconv.weight_proj", pf.k_hs.data(), M, pf.k_dyn.data(), F * K);
            gemm_into(ap + "v_sconv.weight_proj", pf.v_hs.data(), M, pf.v_dyn.data(), F * K);
        }

        // 4-6. Sequential causal conv + norm + KV append + tiled attention.
        const auto& qs = vec_ref(ap + "q_scale", A * B);
        const auto& rs = vec_ref(ap + "rel_scale", A * cfg.d_rel);
        for (int t = 0; t < M; ++t) {
            const int cur_pos = base_pos + t;
            const float tau = sliding ? 1.f : log_scale_factor(cur_pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha);
            float* qt = pf.Q.data() + size_t(t) * size_t(A) * size_t(B);
            const float* kt = pf.Kbuf.data() + size_t(t) * size_t(C);
            const float* vt = pf.Vbuf.data() + size_t(t) * size_t(C);
            float* rt = pf.Rbuf.data() + size_t(t) * size_t(A) * size_t(cfg.d_rel);
            const float* st = pf.Sbuf.data() + size_t(t) * size_t(A);
            const float* gt = pf.Gbuf.data() + size_t(t) * size_t(A) * size_t(B);
            float* yt = pf.Y_attn.data() + size_t(t) * size_t(A) * size_t(B);

            if (sliding) {
                static_sconv_step(k_sconv_w[i].data(), C, K, slot.conv_k.data(), kt, s_k_conv.data());
                static_sconv_step(v_sconv_w[i].data(), C, K, slot.conv_v.data(), vt, s_v_conv.data());
            } else {
                dynamic_sconv_step(k_sconv_w[i].data(), pf.k_dyn.data() + size_t(t) * size_t(F) * size_t(K),
                                   F, B, K, slot.conv_k.data(), kt, s_k_conv.data());
                dynamic_sconv_step(v_sconv_w[i].data(), pf.v_dyn.data() + size_t(t) * size_t(F) * size_t(K),
                                   F, B, K, slot.conv_v.data(), vt, s_v_conv.data());
            }
            for (int h = 0; h < A; ++h) {
                scaled_l2_clip_head(qt + size_t(h) * B, qs.data() + size_t(h) * B,
                                    B, cfg.qk_l2_clip, tau);
                scaled_l2_clip_head(rt + size_t(h) * cfg.d_rel, rs.data() + size_t(h) * cfg.d_rel,
                                    cfg.d_rel, cfg.rel_l2_clip, tau);
            }
            for (int h = 0; h < F; ++h) {
                l2_clip_inplace(s_k_conv.data() + size_t(h) * B, B, cfg.qk_l2_clip);
                unweighted_rmsnorm(s_v_conv.data() + size_t(h) * B, B, cfg.rms_eps);
            }
            if (sliding) {
                slot.sliding_kv.append(s_k_conv.data(), s_v_conv.data());
                const int kv_start = std::max(0, cur_pos - cfg.sliding_window + 1);
                gqa_inkling_attention(qt, slot.sliding_kv, rt, rel_proj_t[i].data(), cfg.d_rel, extent, st,
                                      cur_pos, kv_start, A, F, B, yt, pool, inv_sqrt_b);
            } else {
                slot.full_kv.append(s_k_conv.data(), s_v_conv.data());
                gqa_inkling_attention(qt, slot.full_kv, rt, rel_proj_t[i].data(), cfg.d_rel, extent, st,
                                      cur_pos, 0, A, F, B, yt, pool, inv_sqrt_b);
            }
            for (int j = 0; j < A * B; ++j) yt[j] *= sigmoid(gt[j]);
        }

        // 7. Batched o_proj + sequential post_attention_convolution.
        gemm_into(ap + "o_proj", pf.Y_attn.data(), M, pf.attn_out.data(), D);
        for (int t = 0; t < M; ++t) {
            const size_t off = size_t(t) * size_t(D);
            static_sconv_step(post_attn_conv_w[i].data(), D, K, slot.conv_post_attn.data(),
                              pf.attn_out.data() + off, pf.conv_out.data() + off);
        }

        // 8. Block boundary residual logic (save new residual in H_buf; mlp_input uses pf.conv_out).
        const int local_n_blocks = boundary ? (n_blocks + 1) : n_blocks;
        if (boundary) {
            std::memcpy(H_buf, pf.conv_out.data(), size_t(M) * size_t(D) * sizeof(float));
        } else {
            for (size_t k_i = 0; k_i < size_t(M) * size_t(D); ++k_i) {
                const float v = block_res_buf[k_i] + pf.conv_out[k_i];
                H_buf[k_i] = v;
                pf.conv_out[k_i] = v;
            }
        }
        const float* mq = vec_ref(p + "mlp_input.query", D).data();
        for (int t = 0; t < M; ++t) {
            const size_t off = size_t(t) * size_t(D);
            for (int b = 0; b < n_blocks; ++b) pf.ptr_scratch[b] = block_bufs[b].data() + off;
            if (boundary) pf.ptr_scratch[n_blocks] = block_res_buf + off;
            attention_residual(mq, 1, pf.ptr_scratch.data(), local_n_blocks, pf.conv_out.data() + off, D,
                               s_norm_stack.data(), s_res_scores.data(), pf.mlp_hs.data() + off);
            if (messages_Mx4xD != nullptr) {
                const float* msg = messages_Mx4xD + size_t(t) * 4 * size_t(D);
                apply_message_gate(p + "mlp_message_gate.", pf.mlp_hs.data() + off, msg + 3 * size_t(D));
            }
        }
        const float* mln = vec_ref(p + "post_attention_layernorm", D).data();
        for (int t = 0; t < M; ++t) {
            rmsnorm_inplace(pf.mlp_hs.data() + size_t(t) * size_t(D), mln, D, cfg.rms_eps);
        }

        // 9. Batched expert-grouped MoE.
        const int E = cfg.n_experts, top_k = cfg.top_k;
        gemm_into(mp + "gate", pf.mlp_hs.data(), M, pf.router.data(), E);
        const auto& rbias = vec_ref(mp + "gate.e_score_correction_bias", E);
        for (int eidx : pf.active_experts) pf.by_expert[eidx].clear();
        pf.active_experts.clear();
        for (int t = 0; t < M; ++t) {
            const float* rptr = pf.router.data() + size_t(t) * size_t(E);
            for (int e = 0; e < E; ++e) {
                check(std::isfinite(rptr[e]), "inkling router NaN in prefill");
                const float sc = sigmoid(rptr[e]);
                s_scores[e] = sc;
                s_biased[e] = sc + rbias[e];
            }
            std::iota(s_order.begin(), s_order.end(), 0);
            std::partial_sort(s_order.begin(), s_order.begin() + top_k, s_order.end(),
                              [&](int a, int b) { return s_biased[a] > s_biased[b]; });
            float sum_w = 0.f;
            for (int k_i = 0; k_i < top_k; ++k_i) {
                const float w = s_scores[s_order[k_i]];
                s_weights[k_i] = w;
                sum_w += w;
            }
            const float inv_w = cfg.route_scale / (sum_w + 1e-20f);
            for (int k_i = 0; k_i < top_k; ++k_i) {
                const int eidx = s_order[k_i];
                if (pf.by_expert[eidx].empty()) pf.active_experts.push_back(eidx);
                pf.by_expert[eidx].emplace_back(t, s_weights[k_i] * inv_w);
            }
        }

        std::fill_n(pf.mlp_out.data(), size_t(M) * size_t(D), 0.f);
        const Matrix& ed = get(mp + "switch_mlp.down_proj");
        const Matrix* egu = fused ? &get(mp + "switch_mlp.gate_up_proj") : nullptr;
        const Matrix* eg = fused ? nullptr : &get(mp + "switch_mlp.gate_proj");
        const Matrix* eu = fused ? nullptr : &get(mp + "switch_mlp.up_proj");
        const float gate_cap = cfg.mlp_gate_softcap;
        const float up_cap = cfg.mlp_up_softcap;

        const int n_act = int(pf.active_experts.size());
        pf.exp_off.resize(n_act);
        size_t total_tok = 0;
        for (int ci = 0; ci < n_act; ++ci) {
            pf.exp_off[ci] = total_tok;
            total_tok += pf.by_expert[pf.active_experts[ci]].size();
        }
        if (pf.ExAllY.size() < total_tok * size_t(D)) pf.ExAllY.resize(total_tok * size_t(D));

        auto run_expert_group = [&](int ci, V& tl_X, V& tl_G, V& tl_U, V& tl_GU) {
            const int eidx = pf.active_experts[ci];
            const auto& routes = pf.by_expert[eidx];
            const int bn = int(routes.size());
            const size_t need_x = size_t(bn) * size_t(D);
            const size_t need_w = size_t(bn) * size_t(inter);
            if (tl_X.size() < need_x) tl_X.resize(need_x);
            for (int k_i = 0; k_i < bn; ++k_i) {
                std::memcpy(tl_X.data() + size_t(k_i) * size_t(D),
                            pf.mlp_hs.data() + size_t(routes[k_i].first) * size_t(D),
                            size_t(D) * sizeof(float));
            }
            float* dst_y = pf.ExAllY.data() + pf.exp_off[ci] * size_t(D);
            if (fused) {
                const size_t need_gu = size_t(bn) * size_t(2 * inter);
                if (tl_GU.size() < need_gu) tl_GU.resize(need_gu);
                if (tl_G.size() < need_w) tl_G.resize(need_w);
                egu->gemm_into(tl_X.data(), bn, tl_GU.data(), size_t(eidx), nullptr, can_sdot(*egu));
                for (int k_i = 0; k_i < bn; ++k_i) {
                    const float* g = tl_GU.data() + size_t(k_i) * size_t(2 * inter);
                    const float* u = g + inter;
                    float* dst_g = tl_G.data() + size_t(k_i) * size_t(inter);
                    for (int j = 0; j < inter; ++j) {
                        dst_g[j] = situ_f32(g[j], gate_cap) * softcap_f32(u[j], up_cap);
                    }
                }
                ed.gemm_into(tl_G.data(), bn, dst_y, size_t(eidx), nullptr, can_sdot(ed));
            } else {
                if (tl_G.size() < need_w) tl_G.resize(need_w);
                if (tl_U.size() < need_w) tl_U.resize(need_w);
                eg->gemm_into(tl_X.data(), bn, tl_G.data(), size_t(eidx), nullptr, can_sdot(*eg));
                eu->gemm_into(tl_X.data(), bn, tl_U.data(), size_t(eidx), nullptr, can_sdot(*eu));
                for (size_t k_i = 0; k_i < need_w; ++k_i) {
                    tl_G[k_i] = situ_f32(tl_G[k_i], gate_cap) * softcap_f32(tl_U[k_i], up_cap);
                }
                ed.gemm_into(tl_G.data(), bn, dst_y, size_t(eidx), nullptr, can_sdot(ed));
            }
        };

        if (n_act == 1 || pool.threads() <= 1) {
            for (int ci = 0; ci < n_act; ++ci) run_expert_group(ci, pf.ExX, pf.ExG, pf.ExU, pf.ExGU);
        } else {
            pool.parallel_for(n_act, [&](int ib, int ie) {
                thread_local V tl_X, tl_G, tl_U, tl_GU;
                for (int ci = ib; ci < ie; ++ci) run_expert_group(ci, tl_X, tl_G, tl_U, tl_GU);
            }, 1);
        }
        // Deterministic reduction into pf.mlp_out.
        for (int ci = 0; ci < n_act; ++ci) {
            const int eidx = pf.active_experts[ci];
            const auto& routes = pf.by_expert[eidx];
            const float* base_y = pf.ExAllY.data() + pf.exp_off[ci] * size_t(D);
            for (size_t k_i = 0; k_i < routes.size(); ++k_i) {
                const int t = routes[k_i].first;
                const float w = routes[k_i].second;
                axpy_f32(pf.mlp_out.data() + size_t(t) * size_t(D), w, base_y + k_i * size_t(D), D);
            }
        }

        // 10. Sequential post_mlp_convolution + residual add into H_buf.
        for (int t = 0; t < M; ++t) {
            const size_t off = size_t(t) * size_t(D);
            static_sconv_step(post_mlp_conv_w[i].data(), D, K, slot.conv_post_mlp.data(),
                              pf.mlp_out.data() + off, pf.conv_out.data() + off);
            for (int j = 0; j < D; ++j) H_buf[off + j] += pf.conv_out[off + j];
        }

        // 11. Block boundary already copied block_residual into block_bufs[n_blocks].
        if (boundary) ++n_blocks;
    }

    int prefill_sample(const int* tokens, int n, bool predict_last,
                       float temp, float top_p, int top_k, uint64_t seed) {
        if (n <= 0) return 0;
        if (n == 1) return step_sample(tokens[0], predict_last, temp, top_p, top_k, seed);
        auto t0 = std::chrono::steady_clock::now();
        const int D = cfg.D;
        const auto& emb = get("embed_tokens");
        check(pos + n <= cfg.context, "inkling context overflow in prefill");
        const int chunk_max = std::clamp(prefillChunk, 1, 64);

        int last_tok = 0;
        for (int off = 0; off < n; off += chunk_max) {
            const int M = std::min(chunk_max, n - off);
            const bool is_final = (off + M == n);
            const size_t MD = size_t(M) * size_t(D);
            pf.ensure(M, D, cfg.A, cfg.F, cfg.B, cfg.d_rel, cfg.conv_kernel, cfg.n_experts, max_blocks);

            const auto& en = vec_ref("embed_norm", D);
            for (int t = 0; t < M; ++t) {
                const int id = tokens[off + t];
                check(id >= 0 && id < emb.rows, "inkling token overflow in prefill");
                float* hp = pf.H_buf.data() + size_t(t) * size_t(D);
                emb.unpack(size_t(id), hp);
                rmsnorm_inplace(hp, en.data(), D, cfg.rms_eps);
            }

            const int base_pos = pos;
            int n_blocks = 0;

            for (int i = 0; i < cfg.loop_start; ++i) {
                run_layer_batch(i, 0, M, base_pos, pf.H_buf.data(), pf.block_bufs, n_blocks, nullptr);
            }

            std::memcpy(pf.pre_loop_h.data(), pf.H_buf.data(), MD * sizeof(float));
            const int num_pre_blocks = n_blocks;
            for (int b = 0; b < num_pre_blocks; ++b) {
                std::memcpy(pf.pre_loop_bs[b].data(), pf.block_bufs[b].data(), MD * sizeof(float));
            }

            for (int i = cfg.loop_start; i < cfg.loop_end; ++i) {
                run_layer_batch(i, 0, M, base_pos, pf.H_buf.data(), pf.block_bufs, n_blocks, nullptr);
            }

            for (int p = 1; p < cfg.loop_passes; ++p) {
                const int skip = std::min(n_blocks, num_pre_blocks + 1);
                const int n_prev_blocks = n_blocks - skip;
                for (int b = 0; b < n_prev_blocks; ++b) {
                    std::memcpy(pf.prev_bs[b].data(), pf.block_bufs[skip + b].data(), MD * sizeof(float));
                }
                std::memcpy(pf.prev_h.data(), pf.H_buf.data(), MD * sizeof(float));

                std::memcpy(pf.H_buf.data(), pf.pre_loop_h.data(), MD * sizeof(float));
                n_blocks = num_pre_blocks;
                for (int b = 0; b < num_pre_blocks; ++b) {
                    std::memcpy(pf.block_bufs[b].data(), pf.pre_loop_bs[b].data(), MD * sizeof(float));
                }

                for (int i = cfg.loop_start; i < cfg.loop_end; ++i) {
                    const int ll_idx = i - cfg.loop_start;
                    const float* mq = message_queries.data() + size_t(ll_idx) * 4 * size_t(D);
                    for (int t = 0; t < M; ++t) {
                        const size_t toff = size_t(t) * size_t(D);
                        for (int b = 0; b < n_prev_blocks; ++b) {
                            pf.ptr_scratch[b] = pf.prev_bs[b].data() + toff;
                        }
                        attention_residual(mq, 4, pf.ptr_scratch.data(), n_prev_blocks,
                                           pf.prev_h.data() + toff, D,
                                           s_norm_stack.data(), s_res_scores.data(),
                                           pf.msg_all.data() + size_t(t) * 4 * size_t(D));
                    }
                    run_layer_batch(i, p, M, base_pos, pf.H_buf.data(), pf.block_bufs, n_blocks, pf.msg_all.data());
                }
            }

            for (int i = cfg.loop_end; i < cfg.L; ++i) {
                run_layer_batch(i, 0, M, base_pos, pf.H_buf.data(), pf.block_bufs, n_blocks, nullptr);
            }

            pos += M;
            if (is_final && predict_last) {
                const size_t last_off = size_t(M - 1) * size_t(D);
                for (int b = 0; b < n_blocks; ++b) s_bs_ptrs[b] = pf.block_bufs[b].data() + last_off;
                const auto& fq = vec_ref("final_input.query", D);
                attention_residual(fq.data(), 1, s_bs_ptrs.data(), n_blocks,
                                   pf.H_buf.data() + last_off, D,
                                   s_norm_stack.data(), s_res_scores.data(), s_new_h.data());
                rmsnorm_inplace(s_new_h.data(), vec_ref("norm", D).data(), D, cfg.rms_eps);
                compute_lm_head_and_sample_logits(s_new_h.data());
                if (seed != 0) rng_state = seed;
                last_tok = sample_logits(s_logits, temp, top_p, top_k);
            }
        }

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) last_prefill_tps = double(n) / sec;
        return last_tok;
    }

    uint64_t xorshift64() {
        uint64_t x = rng_state ? rng_state : 0x9E3779B97F4A7C15ull;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        rng_state = x;
        return x * 0x2545F4914F6CDD1Dull;
    }

    int sample_logits(const V& logits, float temp, float top_p, int top_k) {
        const int n = int(logits.size());
        check(n > 0, "empty inkling logits");
        if (temp <= 0.f) {
            return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        const float inv_t = 1.f / temp;
        const int k = (top_k > 0 && top_k < n) ? top_k : n;
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        if (k < n) {
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            idx.resize(k);
        }
        float max_l = logits[idx[0]];
        for (int id : idx) {
            if (logits[id] > max_l) max_l = logits[id];
        }
        V probs(idx.size());
        double sum = 0.0;
        for (size_t i = 0; i < idx.size(); ++i) {
            float pr = std::exp((logits[idx[i]] - max_l) * inv_t);
            if (!std::isfinite(pr)) pr = 0.f;
            probs[i] = pr;
            sum += pr;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
        const double inv_s = 1.0 / sum;
        for (float& pr : probs) pr = float(pr * inv_s);
        if (top_p < 1.f && top_p > 0.f) {
            std::vector<size_t> order(probs.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < order.size(); ++i) {
                cum += probs[order[i]];
                ++keep;
                if (cum >= top_p) break;
            }
            double kept_sum = 0.0;
            for (size_t i = 0; i < keep; ++i) kept_sum += probs[order[i]];
            const double r = double(xorshift64() >> 11) * (1.0 / 9007199254740992.0) * kept_sum;
            double acc = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                acc += probs[order[i]];
                if (r <= acc) return idx[order[i]];
            }
            return idx[order[keep - 1]];
        }
        const double r = double(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
        double acc = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            acc += probs[i];
            if (r <= acc) return idx[i];
        }
        return idx.back();
    }

    int save_snapshot() {
        auto sys = sysmon::read_stats();
        const bool save_sliding = (sys.mem_avail_mb == 0 || sys.mem_avail_mb >= 3072);
        snap.slots.resize(num_slots);
        snap.sliding_saved = save_sliding;
        for (int s = 0; s < num_slots; ++s) {
            const SlotState& src = slots[s];
            SlotSnapshot& dst = snap.slots[s];
            dst.conv_k = src.conv_k;
            dst.conv_v = src.conv_v;
            dst.conv_post_attn = src.conv_post_attn;
            dst.conv_post_mlp = src.conv_post_mlp;
            if (src.is_sliding) {
                dst.kv_len = src.sliding_kv.cur_len;
                dst.has_sliding_data = save_sliding;
                if (save_sliding) {
                    dst.sliding_keys = src.sliding_kv.keys;
                    dst.sliding_values = src.sliding_kv.values;
                } else {
                    dst.sliding_keys.clear();
                    dst.sliding_values.clear();
                }
            } else {
                dst.kv_len = src.full_kv.len();
                dst.has_sliding_data = false;
            }
        }
        snap.pos = pos;
        snap.valid = true;
        return pos;
    }

    int restore_snapshot() {
        if (!snap.valid || int(snap.slots.size()) != num_slots) return -1;
        bool has_sliding = false;
        for (const auto& s : slots) if (s.is_sliding) { has_sliding = true; break; }
        if (has_sliding && !snap.sliding_saved) return -1;
        for (int s = 0; s < num_slots; ++s) {
            const SlotSnapshot& src = snap.slots[s];
            SlotState& dst = slots[s];
            dst.conv_k = src.conv_k;
            dst.conv_v = src.conv_v;
            dst.conv_post_attn = src.conv_post_attn;
            dst.conv_post_mlp = src.conv_post_mlp;
            if (dst.is_sliding) {
                dst.sliding_kv.cur_len = src.kv_len;
                dst.sliding_kv.keys = src.sliding_keys;
                dst.sliding_kv.values = src.sliding_values;
            } else {
                dst.full_kv.truncate(src.kv_len);
            }
        }
        pos = snap.pos;
        return pos;
    }

    int relieve_memory() {
        if (snap.valid) {
            snap.sliding_saved = false;
            for (auto& s : snap.slots) {
                s.sliding_keys.clear();
                s.sliding_keys.shrink_to_fit();
                s.sliding_values.clear();
                s.sliding_values.shrink_to_fit();
                s.has_sliding_data = false;
            }
        }
        ++mem_pressure_events;
        return int(mem_pressure_events);
    }

    void reset() {
        for (auto& s : slots) s.clear();
        pos = 0;
        snap.valid = false;
    }

    void tune_ex(int requested_threads, const S& /*mode*/, size_t /*vram_mb*/,
                 const S& /*profile_path*/, bool /*retune*/) {
        init_metadata();
        const int fc = ThreadPool::fast_cores();
        int chosen = requested_threads > 0 ? requested_threads : std::min(fc, 6);
        chosen = std::max(1, chosen);
        cpuThreads = chosen;
        pool.set_threads(chosen);
        fprintf(stderr, "Inkling2 CPU selected: %d threads (ISA: %s, slots: %d)\n",
                chosen, cpu_isa_string().c_str(), num_slots);
    }

    S stats_json() const {
        auto sys = sysmon::read_stats();
        double kv_cache_mb = 0.0;
        for (const auto& s : slots) kv_cache_mb += double(s.kv_bytes()) / (1024.0 * 1024.0);
        std::ostringstream os;
        os << "{"
           << "\"arch\":\"inkling2_loop\","
           << "\"backend\":\"cpu\","
           << "\"device\":\"\","
           << "\"cpu_isa\":\"" << cpu_isa_string() << "\","
           << "\"cpu_threads\":" << cpuThreads << ","
           << "\"prefill_chunk\":" << prefillChunk << ","
           << "\"gpu_projections\":0,"
           << "\"gpu_mb\":0,"
           << "\"gpu_hc_fused\":0,"
           << "\"nnapi_projections\":0,"
           << "\"q2_cache_slots\":0,"
           << "\"q2_cache_hits\":0,"
           << "\"q2_cache_misses\":0,"
           << "\"ple_cache_hits\":0,"
           << "\"ple_cache_misses\":0,"
           << "\"kv_cache_mb\":" << kv_cache_mb << ","
           << "\"snapshot_pos\":" << (snap.valid ? snap.pos : -1) << ","
           << "\"mem_pressure_events\":" << mem_pressure_events << ","
           << "\"mem_total_mb\":" << sys.mem_total_mb << ","
           << "\"mem_avail_mb\":" << sys.mem_avail_mb << ","
           << "\"rss_mb\":" << sys.rss_mb << ","
           << "\"temp_mc\":" << sys.max_temp_mc << ","
           << "\"throttling\":" << (sys.throttling ? "true" : "false") << ","
           << "\"last_prefill_tps\":" << last_prefill_tps << ","
           << "\"last_decode_tps\":" << last_decode_tps
           << "}";
        return os.str();
    }
};

} // namespace inkling2
