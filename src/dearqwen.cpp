#ifdef DEARQWEN_VULKAN
#include "vulkan.hpp"
#define GPU_NAME "Vulkan"
#else
#include "opencl.hpp"
#define GPU_NAME "OpenCL"
#endif

#include "cpu_features.hpp"
#include "sysmon.hpp"
#include "threadpool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define DQ_EXPORT extern "C" __declspec(dllexport)
#else
#define DQ_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using namespace std;

// Fixed-capacity LRU cache for unpacked PLE embedding rows (keeps cold PLE on storage).
struct PleCache {
    size_t capacity = 4096;
    size_t row_dim = 0;
    list<uint64_t> lru;
    unordered_map<uint64_t, pair<V, list<uint64_t>::iterator>> map;
    uint64_t hits = 0, misses = 0;
    uint64_t reads_since_advise = 0;

    void clear() {
        lru.clear();
        map.clear();
    }

    void fetch(uint64_t global_idx, const vector<Matrix>& tables, float* dst) {
        auto it = map.find(global_idx);
        if (it != map.end()) {
            ++hits;
            lru.erase(it->second.second);
            lru.push_front(global_idx);
            it->second.second = lru.begin();
            std::memcpy(dst, it->second.first.data(), row_dim * sizeof(float));
            return;
        }
        ++misses;
        uint64_t idx = global_idx;
        bool found = false;
        V row(row_dim);
        for (const auto& m : tables) {
            if (idx >= uint64_t(m.rows)) {
                idx -= m.rows;
                continue;
            }
            check(size_t(m.cols) == row_dim, "PLE width");
            m.unpack(idx, row.data());
            found = true;
            break;
        }
        check(found, "PLE index outside table");
        std::memcpy(dst, row.data(), row_dim * sizeof(float));
        if (capacity > 0) {
            if (map.size() >= capacity) {
                uint64_t victim = lru.back();
                lru.pop_back();
                map.erase(victim);
            }
            lru.push_front(global_idx);
            map.emplace(global_idx, make_pair(std::move(row), lru.begin()));
        }
        // Periodically hint the OS kernel to drop cold PLE page-cache pages.
        if (++reads_since_advise >= 16384) {
            reads_since_advise = 0;
            for (const auto& m : tables) {
                size_t bytes = m.bits ? (size_t(m.rows) * size_t(m.cols) * size_t(m.bits) / 8)
                                      : (size_t(m.rows) * size_t(m.cols) * (m.weights.type < 2 ? 2 : 4));
                sysmon::advise_dontneed(m.weights.p, bytes);
            }
        }
    }
};

struct State {
    V conv;
    V memory;
    vector<uint16_t> keys_f16;
    vector<uint16_t> values_f16;
    V partial;
    V compressed;
    int kv_len = 0;

    void clear() {
        conv.clear();
        memory.clear();
        keys_f16.clear();
        values_f16.clear();
        partial.clear();
        compressed.clear();
        kv_len = 0;
    }
};

struct SampleParams {
    float temperature = 0.f;
    float top_p = 1.f;
    int top_k = 0;
    uint64_t seed = 0;
};

static uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static int sample_from_logits(V& logits, const SampleParams& sp, uint64_t& rng_state) {
    int n = int(logits.size());
    check(n > 0, "empty logits");
    if (sp.temperature <= 0.f) {
        return int(max_element(logits.begin(), logits.end()) - logits.begin());
    }
    float inv_t = 1.f / sp.temperature;
    int k = (sp.top_k > 0 && sp.top_k < n) ? sp.top_k : n;
    vector<int> idx(n);
    iota(idx.begin(), idx.end(), 0);
    if (k < n) {
        partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                     [&](int a, int b) { return logits[a] > logits[b]; });
        idx.resize(k);
    }
    float max_l = logits[idx[0]];
    for (int id : idx)
        if (logits[id] > max_l) max_l = logits[id];
    V probs(idx.size());
    double sum = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        float p = std::exp((logits[idx[i]] - max_l) * inv_t);
        probs[i] = p;
        sum += p;
    }
    double inv_s = sum > 0.0 ? (1.0 / sum) : 0.0;
    for (float& p : probs) p = float(p * inv_s);

    if (sp.top_p < 1.f && sp.top_p > 0.f) {
        vector<size_t> order(probs.size());
        iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            cum += probs[order[i]];
            ++keep;
            if (cum >= sp.top_p) break;
        }
        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += probs[order[i]];
        double r = double(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0) * kept_sum;
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[order[i]];
            if (r <= acc) return idx[order[i]];
        }
        return idx[order[keep - 1]];
    }

    double r = double(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx.back();
}

// Simple JSON key extractor for tuning profile persistence (avoids external deps).
static string extract_json_str(const string& json, const string& key) {
    string needle = "\"" + key + "\"";
    auto pos = json.find(needle);
    if (pos == string::npos) return "";
    pos = json.find(':', pos + needle.size());
    if (pos == string::npos) return "";
    pos = json.find('"', pos + 1);
    if (pos == string::npos) return "";
    auto end = json.find('"', pos + 1);
    if (end == string::npos) return "";
    return json.substr(pos + 1, end - pos - 1);
}

static int extract_json_int(const string& json, const string& key, int def = -1) {
    string needle = "\"" + key + "\"";
    auto pos = json.find(needle);
    if (pos == string::npos) return def;
    pos = json.find(':', pos + needle.size());
    if (pos == string::npos) return def;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
    char* end = nullptr;
    long v = std::strtol(json.c_str() + pos, &end, 10);
    if (end == json.c_str() + pos) return def;
    return int(v);
}

struct Engine {
    int D, H, R, L, K, N, E, A, F, B, rot, context, pos = 0;
    float offset = 0.f;
    float rope_theta = 1e7f;
    int cpuThreads = 1;
    int prefillChunk = 16;
    bool use_fast_sdot = true;
    bool gpu_failed = false;

    map<S, Matrix> tensors;
    map<S, V> vec_cache;
    vector<Matrix> table;
    vector<State> state;
    V lexical;
    PleCache ple_cache;

    // Precomputed RoPE tables for positions [0, context)
    V rope_cos;
    V rope_sin;

    // Layer capability flags (extensible for future Inkling 2 Mini)
    vector<bool> layer_is_full_attn;
    vector<bool> layer_has_ple;
    vector<bool> layer_is_moe;

    ThreadPool pool;

    // Persistent scratch buffers (minimizes heap allocations inside step/prefill)
    V s_h, s_u, s_z, s_gate, s_inject, s_x, s_out;
    V s_qkv, s_za, s_a, s_b, s_y, s_diff;
    V s_attn_q, s_attn_k, s_attn_v, s_attn_y, s_attn_scores;
    V s_router, s_sh_out, s_exp_g, s_exp_u, s_exp_y;
    V s_logits;
    V s_ple_emb, s_ple_key, s_ple_val, s_ple_add, s_ple_norm;
    QuantizedVec qv_scratch;

    // Backend state
    unique_ptr<gpu::Runtime> gpu_rt;
#ifdef DEARQWEN_VULKAN
    map<S, gpu::GpuMatrix> vk_mats;
    int vk_tier = 0; // 0=none, 1=attn_only, 2=all_q8, 3=all_q8+q2_cache
#else
    map<S, unique_ptr<gpu::Projection>> projections;
#endif
    map<S, unique_ptr<nn::Graph>> graphs;
    size_t gpu_offload_count = 0;
    size_t gpu_offload_bytes = 0;
    string active_backend = "cpu";
    string gpu_device_name;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    uint64_t rng_state = 0x123456789ABCDEF0ull;

    // D hidden, H streams, R mix rank, L layers, K routed, N key heads,
    // E recurrent head dimension, A attention heads, F KV heads, B head width.
    Engine(const int* c, float custom_rope_theta = 1e7f)
        : D(c[0]), H(c[1]), R(c[2]), L(c[3]), K(c[4]), N(c[5]), E(c[6]),
          A(c[7]), F(c[8]), B(c[9]), rot(c[10]), context(c[11]), offset(float(c[12])),
          rope_theta(custom_rope_theta > 0.f ? custom_rope_theta : 1e7f),
          state(L), pool(1)
    {
        check(D > 0 && H >= 1 && L >= 1 && A > 0 && F > 0 && A % F == 0 && rot <= B && rot % 2 == 0,
              "architecture");
        if (N > 0 && E > 0) check(D == N * E, "linear attention dim mismatch");
        precompute_rope();
    }

    void precompute_rope() {
        int half = rot / 2;
        if (half <= 0) return;
        rope_cos.resize(size_t(context) * size_t(half));
        rope_sin.resize(size_t(context) * size_t(half));
        V inv_freq(half);
        for (int j = 0; j < half; ++j) {
            inv_freq[j] = std::pow(rope_theta, -2.f * j / rot);
        }
        for (int p = 0; p < context; ++p) {
            float* c = rope_cos.data() + size_t(p) * half;
            float* s = rope_sin.data() + size_t(p) * half;
            for (int j = 0; j < half; ++j) {
                float theta = p * inv_freq[j];
                c[j] = std::cos(theta);
                s[j] = std::sin(theta);
            }
        }
    }

    void init_metadata() {
        // Cache all small 1D vectors so zero mmap decoding happens in hot paths.
        vec_cache.clear();
        for (const auto& [k, m] : tensors) {
            if (!m.bits && m.weights.count <= 65536 && m.banks == 1 && (m.rows == 1 || m.cols == 1)) {
                V v(m.weights.count);
                for (size_t i = 0; i < m.weights.count; ++i) v[i] = m.weights.at(i);
                vec_cache.emplace(k, std::move(v));
            }
        }
        layer_is_full_attn.assign(L, false);
        layer_has_ple.assign(L, false);
        layer_is_moe.assign(L, false);
        for (int i = 0; i < L; ++i) {
            S p = "layers." + to_string(i) + ".";
            layer_is_full_attn[i] = tensors.count(p + "self_attn.q_proj") > 0;
            layer_has_ple[i] = tensors.count(p + "ple.key_proj") > 0;
            layer_is_moe[i] = tensors.count(p + "mlp.switch_mlp.gate_proj") > 0;
        }
        ple_cache.row_dim = size_t(D / 16);
        ple_cache.clear();

        // Preallocate scratch vectors
        s_h.resize(H * D);
        s_u.resize(H * D);
        s_z.resize(std::max(R + H, 1));
        s_gate.resize(H * D);
        s_inject.resize(H);
        s_x.resize(D);
        s_out.resize(D);
        s_qkv.resize(4 * D);
        s_za.resize(2 * D);
        s_a.resize(std::max(2 * N, 1));
        s_b.resize(std::max(2 * N, 1));
        s_y.resize(2 * D);
        s_diff.resize(std::max(E, 1));
        s_attn_q.resize(2 * A * B);
        s_attn_k.resize(F * B);
        s_attn_v.resize(F * B);
        s_attn_y.resize(A * B);
        s_attn_scores.resize(std::min(context, 4096));
        s_ple_emb.resize(D);
        s_ple_key.resize(H * D);
        s_ple_val.resize(D);
        s_ple_add.resize(H * D);
        s_ple_norm.resize(H * D);
        s_sh_out.resize(D);
        s_exp_y.resize(D);
    }

    const Matrix& get(const S& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw runtime_error("missing tensor: " + name);
        return it->second;
    }

    bool has_tensor(const S& name) const {
        return tensors.find(name) != tensors.end();
    }

    const V& vec_ref(const S& name, int n) const {
        auto it = vec_cache.find(name);
        if (it != vec_cache.end()) {
            check(int(it->second.size()) == n, "vector size: " + name);
            return it->second;
        }
        throw runtime_error("uncached vector: " + name);
    }

    V vectorOf(const S& name, int n) const {
        auto it = vec_cache.find(name);
        if (it != vec_cache.end()) {
            check(int(it->second.size()) == n, "vector size: " + name);
            return it->second;
        }
        auto& m = get(name);
        check(!m.bits && m.weights.count == size_t(n), "vector: " + name);
        V w(n);
        for (int i = 0; i < n; ++i) w[i] = m.weights.at(i);
        return w;
    }

    void mv_into(const S& name, const float* x, float* y, int out, int expert = 0) {
        auto& m = get(name);
        check(m.rows == out, "projection: " + name);
#ifdef DEARQWEN_VULKAN
        if (!gpu_failed && expert == 0 && gpu_rt) {
            if (auto it = vk_mats.find(name); it != vk_mats.end()) {
                try {
                    gpu_rt->run_matvec(it->second, x, y);
                    return;
                } catch (const exception& e) {
                    fprintf(stderr, "Vulkan %s: %s, disabling GPU\n", name.c_str(), e.what());
                    gpu_failed = true;
                    vk_mats.clear();
                    gpu_offload_count = 0;
                    gpu_offload_bytes = 0;
                }
            }
        }
#else
        if (!gpu_failed && expert == 0) {
            if (auto it = projections.find(name); it != projections.end()) {
                try {
                    V xv(x, x + m.cols);
                    auto r = it->second->run(xv);
                    check(all_of(r.begin(), r.end(), [](float f) { return std::isfinite(f); }),
                          "nonfinite output");
                    std::memcpy(y, r.data(), size_t(out) * sizeof(float));
                    return;
                } catch (const exception& e) {
                    fprintf(stderr, GPU_NAME " %s: %s, disabling GPU\n", name.c_str(), e.what());
                    projections.clear();
                    gpu_failed = true;
                }
            }
        }
#endif
        if (expert == 0) {
            if (auto it = graphs.find(name); it != graphs.end()) {
                try {
                    V xv(x, x + m.cols);
                    auto r = it->second->run(xv);
                    check(all_of(r.begin(), r.end(), [](float f) { return std::isfinite(f); }),
                          "nonfinite output");
                    std::memcpy(y, r.data(), size_t(out) * sizeof(float));
                    return;
                } catch (const exception& e) {
                    fprintf(stderr, "%s: %s, falling back to CPU\n", name.c_str(), e.what());
                    graphs.erase(it);
                }
            }
        }
        if (use_fast_sdot && m.bits && cpu_features().dotprod) {
            m.run_sdot_into(x, y, expert, &pool, qv_scratch, false);
        } else {
            m.run_into(x, y, expert, &pool);
        }
    }

    V mv(const S& name, const V& x, int out, int expert = 0) {
        V y(out);
        mv_into(name, x.data(), y.data(), out, expert);
        return y;
    }

    void gemm_into(const S& name, const float* X, int batch, float* Y, int out, int expert = 0) {
        auto& m = get(name);
        check(m.rows == out && batch > 0, "gemm projection: " + name);
        if (batch == 1) {
            mv_into(name, X, Y, out, expert);
            return;
        }
#ifdef DEARQWEN_VULKAN
        if (!gpu_failed && expert == 0 && gpu_rt) {
            if (auto it = vk_mats.find(name); it != vk_mats.end()) {
                try {
                    gpu_rt->run_gemm(it->second, X, batch, Y);
                    return;
                } catch (const exception& e) {
                    fprintf(stderr, "Vulkan GEMM %s: %s, disabling GPU\n", name.c_str(), e.what());
                    gpu_failed = true;
                    vk_mats.clear();
                    gpu_offload_count = 0;
                    gpu_offload_bytes = 0;
                }
            }
        }
#endif
        m.gemm_into(X, batch, Y, expert, &pool, use_fast_sdot);
    }

    void norm_inplace(float* x, int total, const S& name, int group) const {
        const auto& w = vec_ref(name, total);
        for (int i = 0; i < total; i += group) normalize(x + i, group, w.data() + i, offset);
    }

    void mix_into(const S& p, const float* h, float* out_v, float* inject_opt) {
        const int HD = H * D;
        if (H == 1 && !has_tensor(p + "input_mix_weight_down")) {
            std::memcpy(out_v, h, size_t(D) * sizeof(float));
            if (has_tensor(p + "hc_norm")) norm_inplace(out_v, D, p + "hc_norm", D);
            else if (has_tensor(p + "norm")) norm_inplace(out_v, D, p + "norm", D);
            if (inject_opt) inject_opt[0] = 1.f;
            return;
        }
        s_u.resize(HD);
        std::memcpy(s_u.data(), h, size_t(HD) * sizeof(float));
        norm_inplace(s_u.data(), HD, p + "hc_norm", D);
        int rank = get(p + "input_mix_weight_down").rows;
        check(rank == R || (inject_opt && rank == R + H), "HC rank");
        s_z.resize(rank);
        mv_into(p + "input_mix_weight_down", s_u.data(), s_z.data(), rank);
        if (inject_opt) {
            if (rank == R) {
                mv_into(p + "block_inject_weight", s_u.data(), inject_opt, H);
            } else {
                for (int i = 0; i < H; ++i) inject_opt[i] = s_z[R + i];
            }
            for (int i = 0; i < H; ++i) inject_opt[i] = 2.f * sigmoid(inject_opt[i] / H);
        }
        for (int i = 0; i < R; ++i) s_z[i] = silu(s_z[i] / H);
        s_gate.resize(HD);
        mv_into(p + "input_mix_weight_up", s_z.data(), s_gate.data(), HD);
        std::fill_n(out_v, D, 0.f);
        const float inv_h = 1.f / float(H);
        for (int h_idx = 0; h_idx < H; ++h_idx) {
            const float* gp = s_gate.data() + h_idx * D;
            const float* up = s_u.data() + h_idx * D;
            for (int j = 0; j < D; ++j) out_v[j] += sigmoid(gp[j]) * up[j] * inv_h;
        }
    }

    void combine(float* h, const float* v, const float* inject) const {
        for (int h_idx = 0; h_idx < H; ++h_idx) {
            float g = inject[h_idx];
            float* hp = h + h_idx * D;
            for (int j = 0; j < D; ++j) hp[j] += g * v[j];
        }
    }

    void conv_inplace(const S& p, V& history, float* x, int n, int dilation) const {
        const auto& w = vec_ref(p + "conv1d", 4 * n);
        if (history.empty()) history.assign(size_t(n) * 3 * dilation, 0.f);
        const float* h0 = history.data();
        const float* h1 = history.data() + size_t(n) * dilation;
        const float* h2 = history.data() + size_t(n) * 2 * dilation;
        // Shift history after reading into local output via temp buffer.
        V tmp(n);
        for (int j = 0; j < n; ++j) {
            float s = w[4 * j + 3] * x[j] + h0[j] * w[4 * j + 0] +
                      h1[j] * w[4 * j + 1] + h2[j] * w[4 * j + 2];
            tmp[j] = silu(s);
        }
        size_t shift = history.size() - size_t(n);
        if (shift > 0) std::memmove(history.data(), history.data() + n, shift * sizeof(float));
        std::memcpy(history.data() + shift, x, size_t(n) * sizeof(float));
        std::memcpy(x, tmp.data(), size_t(n) * sizeof(float));
    }

    void ple(const S& p, float* h, const uint64_t* ids) {
        if (!ids || table.empty()) return;
        const int part = D / 16;
        for (int i = 0; i < 16; ++i) {
            ple_cache.fetch(ids[i], table, s_ple_emb.data() + i * part);
        }
        mv_into(p + "key_proj", s_ple_emb.data(), s_ple_key.data(), H * D);
        mv_into(p + "value_proj", s_ple_emb.data(), s_ple_val.data(), D);
        std::memcpy(s_ple_add.data(), h, size_t(H * D) * sizeof(float)); // query copy
        norm_inplace(s_ple_key.data(), H * D, p + "norm_key", D);
        norm_inplace(s_ple_add.data(), H * D, p + "norm_query", D);
        const float inv_sqrt_d = 1.f / std::sqrt(float(D));
        for (int i = 0; i < H; ++i) {
            float a = dot(s_ple_key.data() + i * D, s_ple_add.data() + i * D, D) * inv_sqrt_d;
            float g = sigmoid(a == 0.f ? 0.f : std::copysign(std::sqrt(std::max(1e-6f, std::fabs(a))), a));
            float* dst = s_ple_add.data() + i * D;
            for (int j = 0; j < D; ++j) dst[j] = s_ple_val[j] * g;
        }
        std::memcpy(s_ple_norm.data(), s_ple_add.data(), size_t(H * D) * sizeof(float));
        norm_inplace(s_ple_norm.data(), H * D, p + "norm_conv", D);
        conv_inplace(p, lexical, s_ple_norm.data(), H * D, 3);
        for (int j = 0; j < H * D; ++j) h[j] += s_ple_add[j] + s_ple_norm[j];
    }

    void delta(const S& p, State& s, const float* x, float* out_d) {
        // Hybrid async overlap: launch in_proj_qkv + in_proj_z on GPU while CPU runs in_proj_a + in_proj_b!
#ifdef DEARQWEN_VULKAN
        bool gpu_launched = false;
        gpu::AsyncBatch abatch;
        if (!gpu_failed && gpu_rt) {
            auto iq = vk_mats.find(p + "in_proj_qkv");
            auto iz = vk_mats.find(p + "in_proj_z");
            if (iq != vk_mats.end() && iz != vk_mats.end()) {
                try {
                    abatch = gpu_rt->submit_multi_matvec(x, D, {
                        {&iq->second, s_qkv.data()},
                        {&iz->second, s_za.data()},
                    });
                    gpu_launched = true;
                } catch (const exception& e) {
                    fprintf(stderr, "Vulkan delta batch: %s, disabling GPU\n", e.what());
                    gpu_failed = true;
                    vk_mats.clear();
                }
            }
        }
        mv_into(p + "in_proj_a", x, s_a.data(), 2 * N);
        mv_into(p + "in_proj_b", x, s_b.data(), 2 * N);
        if (gpu_launched) {
            try {
                gpu_rt->wait_batch(abatch);
            } catch (const exception& e) {
                fprintf(stderr, "Vulkan delta wait: %s, falling back to CPU\n", e.what());
                gpu_failed = true;
                vk_mats.clear();
                mv_into(p + "in_proj_qkv", x, s_qkv.data(), 4 * D);
                mv_into(p + "in_proj_z", x, s_za.data(), 2 * D);
            }
        } else {
            mv_into(p + "in_proj_qkv", x, s_qkv.data(), 4 * D);
            mv_into(p + "in_proj_z", x, s_za.data(), 2 * D);
        }
#else
        mv_into(p + "in_proj_qkv", x, s_qkv.data(), 4 * D);
        mv_into(p + "in_proj_z", x, s_za.data(), 2 * D);
        mv_into(p + "in_proj_a", x, s_a.data(), 2 * N);
        mv_into(p + "in_proj_b", x, s_b.data(), 2 * N);
#endif
        conv_inplace(p, s.conv, s_qkv.data(), 4 * D, 1);
        const auto& logA = vec_ref(p + "A_log", 2 * N);
        const auto& dt = vec_ref(p + "dt_bias", 2 * N);
        const auto& wn = vec_ref(p + "norm", E);
        if (s.memory.empty()) s.memory.assign(size_t(2 * N) * E * E, 0.f);
        std::fill_n(s_y.data(), 2 * D, 0.f);

        // Precompute Q/K norm scales once per pair of heads (cuts dot calls in half!).
        const float inv_sqrt_e = 1.f / std::sqrt(float(E));
        float qscales[64], kscales[64];
        bool use_stack = (N <= 64);
        V qsv, ksv;
        float* qsp = use_stack ? qscales : (qsv.resize(N), qsv.data());
        float* ksp = use_stack ? kscales : (ksv.resize(N), ksv.data());
        for (int kh = 0; kh < N; ++kh) {
            const float* q = s_qkv.data() + kh * E;
            const float* k = q + D;
            qsp[kh] = inv_sqrt_e / std::sqrt(dot(q, q, E) + 1e-6f);
            ksp[kh] = 1.f / std::sqrt(dot(k, k, E) + 1e-6f);
        }

        pool.parallel_for(2 * N, [&](int h_begin, int h_end) {
            float diff_stack[256];
            V diff_vec;
            float* diff = (E <= 256) ? diff_stack : (diff_vec.resize(E), diff_vec.data());
            for (int head = h_begin; head < h_end; ++head) {
                int kh = head / 2;
                const float* q = s_qkv.data() + kh * E;
                const float* k = q + D;
                const float* v = s_qkv.data() + 2 * D + head * E;
                float qs = qsp[kh];
                float ks = ksp[kh];
                float t = s_a[head] + dt[head];
                float beta = sigmoid(s_b[head]);
                float decay = std::exp(-std::exp(logA[head]) * (std::max(0.f, t) + std::log1p(std::exp(-std::fabs(t)))));
                float* mem = s.memory.data() + size_t(head) * E * E;
                float* out = s_y.data() + head * E;

                std::fill_n(diff, E, 0.f);
                for (int i = 0; i < E; ++i) {
                    float* row = mem + i * E;
                    float ki = k[i] * ks;
#if defined(__aarch64__)
                    float32x4_t dv = vdupq_n_f32(decay);
                    float32x4_t kv = vdupq_n_f32(ki);
                    int j = 0;
                    for (; j + 4 <= E; j += 4) {
                        float32x4_t rv = vmulq_f32(vld1q_f32(row + j), dv);
                        vst1q_f32(row + j, rv);
                        vst1q_f32(diff + j, vfmaq_f32(vld1q_f32(diff + j), rv, kv));
                    }
                    for (; j < E; ++j) {
                        row[j] *= decay;
                        diff[j] += row[j] * ki;
                    }
#else
                    for (int j = 0; j < E; ++j) {
                        row[j] *= decay;
                        diff[j] += row[j] * ki;
                    }
#endif
                }
                for (int j = 0; j < E; ++j) diff[j] = (v[j] - diff[j]) * beta;
                std::fill_n(out, E, 0.f);
                for (int i = 0; i < E; ++i) {
                    float* row = mem + i * E;
                    float ki = k[i] * ks;
                    float qi = q[i] * qs;
#if defined(__aarch64__)
                    float32x4_t kv = vdupq_n_f32(ki);
                    float32x4_t qv = vdupq_n_f32(qi);
                    int j = 0;
                    for (; j + 4 <= E; j += 4) {
                        float32x4_t rv = vfmaq_f32(vld1q_f32(row + j), vld1q_f32(diff + j), kv);
                        vst1q_f32(row + j, rv);
                        vst1q_f32(out + j, vfmaq_f32(vld1q_f32(out + j), rv, qv));
                    }
                    for (; j < E; ++j) {
                        row[j] += diff[j] * ki;
                        out[j] += row[j] * qi;
                    }
#else
                    for (int j = 0; j < E; ++j) {
                        row[j] += diff[j] * ki;
                        out[j] += row[j] * qi;
                    }
#endif
                }
                normalize(out, E, wn.data(), 0.f);
                const float* zp = s_za.data() + head * E;
                for (int j = 0; j < E; ++j) out[j] *= sigmoid(zp[j]);
            }
        }, std::max(1, (2 * N) / pool.threads()));
        mv_into(p + "out_proj", s_y.data(), out_d, D);
    }

    void rope(float* x, int position) const {
        int half = rot / 2;
        if (half <= 0) return;
        const float* c = rope_cos.data() + size_t(position) * half;
        const float* s = rope_sin.data() + size_t(position) * half;
        for (int j = 0; j < half; ++j) {
            float a = x[j], b = x[j + half];
            x[j] = a * c[j] - b * s[j];
            x[j + half] = a * s[j] + b * c[j];
        }
    }

    void rotateHead(float* x, const V& w, int position) const {
        normalize(x, B, w.data(), offset);
        rope(x, position);
    }

    vector<int> selectKeys(const S& p, State& s, const float* x, int cur_pos) {
        vector<int> indices;
        constexpr int width = 128, budget = 512;
        if (context <= 2048 || !has_tensor(p + "index_qk_proj")) {
            indices.resize(cur_pos + 1);
            iota(indices.begin(), indices.end(), 0);
            return indices;
        }
        check(rot <= width, "indexer rotation");
        V proj(5 * width);
        mv_into(p + "index_qk_proj", x, proj.data(), 5 * width);
        if (s.partial.empty()) s.partial.assign(width, 0.f);
        for (int j = 0; j < width; ++j) s.partial[j] += proj[4 * width + j] * 0.25f;
        if (cur_pos % 4 == 3) {
            norm_inplace(s.partial.data(), width, p + "k_layernorm", width);
            rope(s.partial.data(), cur_pos - 3);
            s.compressed.insert(s.compressed.end(), s.partial.begin(), s.partial.end());
            std::fill(s.partial.begin(), s.partial.end(), 0.f);
        }
        int count = (cur_pos + 1) / 4;
        vector<int> groups(count);
        iota(groups.begin(), groups.end(), 0);
        if (count > budget) {
            V score(count, 0.f);
            const auto& w = vec_ref(p + "q_layernorm", width);
            for (int i = 0; i < 4; ++i) {
                float* q = proj.data() + i * width;
                normalize(q, width, w.data(), offset);
                rope(q, cur_pos);
                for (int g = 0; g < count; ++g) {
                    score[g] += std::max(0.f, dot(q, s.compressed.data() + size_t(g) * width, width));
                }
            }
            partial_sort(groups.begin(), groups.begin() + budget, groups.end(),
                         [&](int a, int b) { return score[a] > score[b]; });
            groups.resize(budget);
            sort(groups.begin(), groups.end());
        }
        indices.reserve(groups.size() * 4 + 4);
        for (int g : groups)
            for (int j = 0; j < 4; ++j) indices.push_back(g * 4 + j);
        for (int j = count * 4; j <= cur_pos; ++j) indices.push_back(j);
        return indices;
    }

    void append_kv_f16(State& s, const float* k, const float* v) {
        size_t kv_dim = size_t(F) * B;
        size_t old = s.keys_f16.size();
        s.keys_f16.resize(old + kv_dim);
        s.values_f16.resize(old + kv_dim);
        for (size_t i = 0; i < kv_dim; ++i) {
            s.keys_f16[old + i] = f32_to_f16(k[i]);
            s.values_f16[old + i] = f32_to_f16(v[i]);
        }
        ++s.kv_len;
    }

    void attention_from_qkv(const S& p, State& s, const float* x, float* q, float* k, float* v,
                            int cur_pos, float* out_d) {
        const auto& qw = vec_ref(p + "q_norm", B);
        const auto& kw = vec_ref(p + "k_norm", B);
        for (int h = 0; h < F; ++h) rotateHead(k + h * B, kw, cur_pos);
        append_kv_f16(s, k, v);
        auto indices = selectKeys(p + "indexer.", s, x, cur_pos);
        const float inv_sqrt_b = 1.f / std::sqrt(float(B));
        std::fill_n(s_attn_y.data(), A * B, 0.f);
        const size_t nidx = indices.size();
        pool.parallel_for(A, [&](int h_begin, int h_end) {
            V scores(nidx);
            for (int h = h_begin; h < h_end; ++h) {
                float* query = q + h * 2 * B;
                rotateHead(query, qw, cur_pos);
                int group = h / (A / F);
                for (size_t t = 0; t < nidx; ++t) {
                    const uint16_t* kp = s.keys_f16.data() + (size_t(indices[t]) * F + group) * B;
                    scores[t] = dot_f16(query, kp, B) * inv_sqrt_b;
                }
                softmax_inplace(scores.data(), int(nidx));
                float* out = s_attn_y.data() + h * B;
                for (size_t t = 0; t < nidx; ++t) {
                    const uint16_t* vp = s.values_f16.data() + (size_t(indices[t]) * F + group) * B;
                    axpy_f16(out, scores[t], vp, B);
                }
                for (int j = 0; j < B; ++j) out[j] *= sigmoid(query[B + j]);
            }
        }, 1);
        mv_into(p + "o_proj", s_attn_y.data(), out_d, D);
    }

    void attention(const S& p, State& s, const float* x, float* out_d) {
#ifdef DEARQWEN_VULKAN
        bool batched = false;
        if (!gpu_failed && gpu_rt) {
            auto iq = vk_mats.find(p + "q_proj");
            auto ik = vk_mats.find(p + "k_proj");
            auto iv = vk_mats.find(p + "v_proj");
            if (iq != vk_mats.end() && ik != vk_mats.end() && iv != vk_mats.end()) {
                try {
                    auto batch = gpu_rt->submit_multi_matvec(x, D, {
                        {&iq->second, s_attn_q.data()},
                        {&ik->second, s_attn_k.data()},
                        {&iv->second, s_attn_v.data()},
                    });
                    gpu_rt->wait_batch(batch);
                    batched = true;
                } catch (const exception& e) {
                    fprintf(stderr, "Vulkan attn batch: %s, disabling GPU\n", e.what());
                    gpu_failed = true;
                    vk_mats.clear();
                }
            }
        }
        if (!batched) {
            mv_into(p + "q_proj", x, s_attn_q.data(), 2 * A * B);
            mv_into(p + "k_proj", x, s_attn_k.data(), F * B);
            mv_into(p + "v_proj", x, s_attn_v.data(), F * B);
        }
#else
        mv_into(p + "q_proj", x, s_attn_q.data(), 2 * A * B);
        mv_into(p + "k_proj", x, s_attn_k.data(), F * B);
        mv_into(p + "v_proj", x, s_attn_v.data(), F * B);
#endif
        attention_from_qkv(p, s, x, s_attn_q.data(), s_attn_k.data(), s_attn_v.data(), pos, out_d);
    }

    void expert_cpu(const S& p, const float* x, float* out, int index, bool reuse_qv) {
        const auto& gm = get(p + "gate_proj");
        const auto& um = get(p + "up_proj");
        const auto& dm = get(p + "down_proj");
        int width = gm.rows;
        s_exp_g.resize(width);
        s_exp_u.resize(width);
        if (use_fast_sdot && gm.bits && cpu_features().dotprod) {
            if (!reuse_qv) quantize_input(x, D, qv_scratch, gm.bits == 2);
            gm.run_sdot_prequant_into(qv_scratch, s_exp_g.data(), index, &pool);
            um.run_sdot_prequant_into(qv_scratch, s_exp_u.data(), index, &pool);
            for (int i = 0; i < width; ++i) s_exp_g[i] = silu(s_exp_g[i]) * s_exp_u[i];
            dm.run_sdot_into(s_exp_g.data(), out, index, &pool, qv_scratch, false);
        } else {
            mv_into(p + "gate_proj", x, s_exp_g.data(), width, index);
            mv_into(p + "up_proj", x, s_exp_u.data(), width, index);
            for (int i = 0; i < width; ++i) s_exp_g[i] = silu(s_exp_g[i]) * s_exp_u[i];
            mv_into(p + "down_proj", s_exp_g.data(), out, D, index);
        }
    }

    void moe(int layer_idx, const S& p, const float* x, float* out_d) {
        if (!layer_is_moe[layer_idx]) {
            // Extensible dense SwiGLU MLP path (e.g., future Inkling 2 Mini)
            expert_cpu(p, x, out_d, 0, false);
            return;
        }
        int total = get(p + "gate").rows;
        check(K <= total, "router width");
        s_router.resize(total);
        mv_into(p + "gate", x, s_router.data(), total);
        check(all_of(s_router.begin(), s_router.end(), [](float t) { return std::isfinite(t); }),
              "router NaN");
        vector<int> order(total);
        iota(order.begin(), order.end(), 0);
        partial_sort(order.begin(), order.begin() + K, order.end(),
                     [&](int i, int j) { return s_router[i] > s_router[j]; });
        V weights(K);
        for (int i = 0; i < K; ++i) weights[i] = s_router[order[i]];
        softmax(weights);

        float sh_gate_val = 0.f;
        mv_into(p + "shared_expert_gate", x, &sh_gate_val, 1);
        float sh_gate = sigmoid(sh_gate_val);

        // Try launching shared_expert ASYNC on Vulkan GPU while CPU runs routed Q2 experts concurrently!
        bool sh_async = false;
#ifdef DEARQWEN_VULKAN
        gpu::AsyncBatch sh_batch;
        if (!gpu_failed && gpu_rt) {
            auto ig = vk_mats.find(p + "shared_expert.gate_proj");
            auto iu = vk_mats.find(p + "shared_expert.up_proj");
            auto id = vk_mats.find(p + "shared_expert.down_proj");
            if (ig != vk_mats.end() && iu != vk_mats.end() && id != vk_mats.end()) {
                try {
                    sh_batch = gpu_rt->submit_expert_async(ig->second, iu->second, id->second,
                                                           x, D, s_sh_out.data());
                    sh_async = true;
                } catch (const exception& e) {
                    fprintf(stderr, "Vulkan shared_expert: %s, disabling GPU\n", e.what());
                    gpu_failed = true;
                    vk_mats.clear();
                }
            }
        }
#endif
        if (!sh_async) {
            expert_cpu(p + "shared_expert.", x, s_sh_out.data(), 0, false);
        }

        // Accumulate routed Q2 experts (using Vulkan Q2 LRU cache when enabled & hit, else CPU SDOT).
        std::fill_n(out_d, D, 0.f);
        const auto& eg = get(p + "switch_mlp.gate_proj");
        const auto& eu = get(p + "switch_mlp.up_proj");
        const auto& ed = get(p + "switch_mlp.down_proj");
        bool prequant_ready = false;
#ifdef DEARQWEN_VULKAN
        // Run routed experts: hits on GPU ExpertCache if available, misses on CPU (and warm cache only on Tier 3).
        vector<int> cpu_experts;
        vector<float> cpu_weights;
        for (int i = 0; i < K; ++i) {
            int eidx = order[i];
            if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
                uint64_t key = (uint64_t(layer_idx) << 32) | uint64_t(eidx);
                auto it = gpu_rt->expert_cache.index.find(key);
                if (it != gpu_rt->expert_cache.index.end()) {
                    // Cache HIT: wait shared_expert slot if needed, run cached Q2 expert on GPU!
                    if (sh_async) {
                        gpu_rt->wait_batch(sh_batch);
                        sh_async = false;
                    }
                    auto* slot = gpu_rt->expert_cache_get(key, eg, eu, ed, eidx);
                    auto b = gpu_rt->submit_expert_async(slot->gate, slot->up, slot->down,
                                                         x, D, s_exp_y.data());
                    gpu_rt->wait_batch(b);
                    float w = weights[i];
                    for (int j = 0; j < D; ++j) out_d[j] += w * s_exp_y[j];
                    continue;
                }
            }
            cpu_experts.push_back(eidx);
            cpu_weights.push_back(weights[i]);
        }
        for (size_t i = 0; i < cpu_experts.size(); ++i) {
            int eidx = cpu_experts[i];
            expert_cpu(p + "switch_mlp.", x, s_exp_y.data(), eidx, prequant_ready);
            prequant_ready = (use_fast_sdot && eg.bits && cpu_features().dotprod);
            float w = cpu_weights[i];
            for (int j = 0; j < D; ++j) out_d[j] += w * s_exp_y[j];
            // Populate Q2 cache on idle after CPU computed it (wait sh_async first if needed).
            if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
                uint64_t key = (uint64_t(layer_idx) << 32) | uint64_t(eidx);
                if (gpu_rt->expert_cache.index.find(key) == gpu_rt->expert_cache.index.end()) {
                    if (sh_async) {
                        gpu_rt->wait_batch(sh_batch);
                        sh_async = false;
                    }
                    gpu_rt->expert_cache_get(key, eg, eu, ed, eidx);
                }
            }
        }
        if (sh_async) {
            try {
                gpu_rt->wait_batch(sh_batch);
            } catch (const exception& e) {
                fprintf(stderr, "Vulkan shared wait: %s, falling back to CPU\n", e.what());
                gpu_failed = true;
                vk_mats.clear();
                expert_cpu(p + "shared_expert.", x, s_sh_out.data(), 0, false);
            }
        }
#else
        for (int i = 0; i < K; ++i) {
            expert_cpu(p + "switch_mlp.", x, s_exp_y.data(), order[i], prequant_ready);
            prequant_ready = (use_fast_sdot && eg.bits && cpu_features().dotprod);
            float w = weights[i];
            for (int j = 0; j < D; ++j) out_d[j] += w * s_exp_y[j];
        }
#endif
        for (int j = 0; j < D; ++j) out_d[j] += sh_gate * s_sh_out[j];
    }

    int step_ex(int id, const uint64_t* ids, bool predict, const SampleParams& sp) {
        auto t0 = chrono::steady_clock::now();
        auto& emb = get("embed_tokens");
        check(pos < context && id >= 0 && id < emb.rows && emb.cols == D, "token / context overflow");
        emb.unpack(id, s_h.data());
        for (int j = 1; j < H; ++j) std::memcpy(s_h.data() + j * D, s_h.data(), size_t(D) * sizeof(float));
        for (int i = 0; i < L; ++i) {
            S p = "layers." + to_string(i) + ".";
            if (layer_has_ple[i]) ple(p + "ple.", s_h.data(), ids);
            mix_into(p + "attn_hyper_connection.", s_h.data(), s_x.data(), s_inject.data());
            if (layer_is_full_attn[i]) attention(p + "self_attn.", state[i], s_x.data(), s_out.data());
            else delta(p + "linear_attn.", state[i], s_x.data(), s_out.data());
            combine(s_h.data(), s_out.data(), s_inject.data());
            mix_into(p + "mlp_hyper_connection.", s_h.data(), s_x.data(), s_inject.data());
            moe(i, p + "mlp.", s_x.data(), s_out.data());
            combine(s_h.data(), s_out.data(), s_inject.data());
        }
        ++pos;
        if (!predict) return 0;
        mix_into("hyper_connection_mixer.", s_h.data(), s_x.data(), nullptr);
        s_logits.resize(emb.rows);
        mv_into("lm_head", s_x.data(), s_logits.data(), emb.rows);
        check(all_of(s_logits.begin(), s_logits.end(), [](float t) { return std::isfinite(t); }),
              "invalid logits");
        int tok = sample_from_logits(s_logits, sp, rng_state);
        double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) last_decode_tps = 1.0 / sec;
        return tok;
    }

    // Batched prefill: processes chunks of tokens with GEMM projections and expert-grouped MoE.
    int prefill_ex(const int* tokens, const uint64_t* ple_ids_16xN, int n, bool predict_last,
                   const SampleParams& sp) {
        if (n <= 0) return 0;
        if (n == 1) return step_ex(tokens[0], ple_ids_16xN, predict_last, sp);
        auto t0 = chrono::steady_clock::now();
        auto& emb = get("embed_tokens");
        check(pos + n <= context, "context overflow in prefill");
        const int HD = H * D;
        const int chunk_max = std::clamp(prefillChunk, 1, 64);

        int last_tok = 0;
        for (int off = 0; off < n; off += chunk_max) {
            int M = std::min(chunk_max, n - off);
            bool is_final_chunk = (off + M == n);
            V H_buf(size_t(M) * HD);
            V X_buf(size_t(M) * D);
            V Out_buf(size_t(M) * D);
            V Inj_buf(size_t(M) * H);

            for (int t = 0; t < M; ++t) {
                int id = tokens[off + t];
                check(id >= 0 && id < emb.rows, "token overflow in prefill");
                float* hp = H_buf.data() + size_t(t) * HD;
                emb.unpack(id, hp);
                for (int j = 1; j < H; ++j) std::memcpy(hp + j * D, hp, size_t(D) * sizeof(float));
            }

            int base_pos = pos;
            for (int i = 0; i < L; ++i) {
                S p = "layers." + to_string(i) + ".";
                if (layer_has_ple[i] && ple_ids_16xN) {
                    for (int t = 0; t < M; ++t) {
                        ple(p + "ple.", H_buf.data() + size_t(t) * HD,
                            ple_ids_16xN + size_t(off + t) * 16);
                    }
                }
                // Batched HC mix
                auto mix_batch = [&](const S& hpfx, const V& h_in, V& x_out, V* inj_out) {
                    if (H == 1 && !has_tensor(hpfx + "input_mix_weight_down")) {
                        for (int t = 0; t < M; ++t) {
                            float* xp = x_out.data() + size_t(t) * D;
                            std::memcpy(xp, h_in.data() + size_t(t) * D, size_t(D) * sizeof(float));
                            if (has_tensor(hpfx + "hc_norm")) norm_inplace(xp, D, hpfx + "hc_norm", D);
                            else if (has_tensor(hpfx + "norm")) norm_inplace(xp, D, hpfx + "norm", D);
                            if (inj_out) (*inj_out)[t] = 1.f;
                        }
                        return;
                    }
                    V U(size_t(M) * HD);
                    std::memcpy(U.data(), h_in.data(), U.size() * sizeof(float));
                    for (int t = 0; t < M; ++t) {
                        norm_inplace(U.data() + size_t(t) * HD, HD, hpfx + "hc_norm", D);
                    }
                    int rank = get(hpfx + "input_mix_weight_down").rows;
                    V Z_all(size_t(M) * rank);
                    gemm_into(hpfx + "input_mix_weight_down", U.data(), M, Z_all.data(), rank);
                    V Inj_raw;
                    if (inj_out && rank == R) {
                        Inj_raw.resize(size_t(M) * H);
                        gemm_into(hpfx + "block_inject_weight", U.data(), M, Inj_raw.data(), H);
                    }
                    V Z_r(size_t(M) * R);
                    for (int t = 0; t < M; ++t) {
                        if (inj_out) {
                            for (int h_i = 0; h_i < H; ++h_i) {
                                float raw = (rank == R) ? Inj_raw[t * H + h_i] : Z_all[t * rank + R + h_i];
                                (*inj_out)[t * H + h_i] = 2.f * sigmoid(raw / H);
                            }
                        }
                        for (int r = 0; r < R; ++r) Z_r[t * R + r] = silu(Z_all[t * rank + r] / H);
                    }
                    V G_all(size_t(M) * HD);
                    gemm_into(hpfx + "input_mix_weight_up", Z_r.data(), M, G_all.data(), HD);
                    const float inv_h = 1.f / float(H);
                    for (int t = 0; t < M; ++t) {
                        float* vp = x_out.data() + size_t(t) * D;
                        std::fill_n(vp, D, 0.f);
                        for (int h_i = 0; h_i < H; ++h_i) {
                            const float* gp = G_all.data() + (size_t(t) * H + h_i) * D;
                            const float* up = U.data() + (size_t(t) * H + h_i) * D;
                            for (int j = 0; j < D; ++j) vp[j] += sigmoid(gp[j]) * up[j] * inv_h;
                        }
                    }
                };

                mix_batch(p + "attn_hyper_connection.", H_buf, X_buf, &Inj_buf);

                if (layer_is_full_attn[i]) {
                    S ap = p + "self_attn.";
                    V Q(size_t(M) * 2 * A * B), Kbuf(size_t(M) * F * B), Vbuf(size_t(M) * F * B);
                    gemm_into(ap + "q_proj", X_buf.data(), M, Q.data(), 2 * A * B);
                    gemm_into(ap + "k_proj", X_buf.data(), M, Kbuf.data(), F * B);
                    gemm_into(ap + "v_proj", X_buf.data(), M, Vbuf.data(), F * B);
                    const auto& qw = vec_ref(ap + "q_norm", B);
                    const auto& kw = vec_ref(ap + "k_norm", B);
                    V Y(size_t(M) * A * B, 0.f);
                    const float inv_sqrt_b = 1.f / std::sqrt(float(B));
                    for (int t = 0; t < M; ++t) {
                        int cur_pos = base_pos + t;
                        float* qt = Q.data() + size_t(t) * 2 * A * B;
                        float* kt = Kbuf.data() + size_t(t) * F * B;
                        float* vt = Vbuf.data() + size_t(t) * F * B;
                        for (int h = 0; h < F; ++h) rotateHead(kt + h * B, kw, cur_pos);
                        append_kv_f16(state[i], kt, vt);
                        auto indices = selectKeys(ap + "indexer.", state[i], X_buf.data() + size_t(t) * D, cur_pos);
                        const size_t nidx = indices.size();
                        float* yt = Y.data() + size_t(t) * A * B;
                        pool.parallel_for(A, [&](int h_begin, int h_end) {
                            V scores(nidx);
                            for (int h = h_begin; h < h_end; ++h) {
                                float* query = qt + h * 2 * B;
                                rotateHead(query, qw, cur_pos);
                                int group = h / (A / F);
                                for (size_t k_i = 0; k_i < nidx; ++k_i) {
                                    const uint16_t* kp = state[i].keys_f16.data() + (size_t(indices[k_i]) * F + group) * B;
                                    scores[k_i] = dot_f16(query, kp, B) * inv_sqrt_b;
                                }
                                softmax_inplace(scores.data(), int(nidx));
                                float* out = yt + h * B;
                                for (size_t k_i = 0; k_i < nidx; ++k_i) {
                                    const uint16_t* vp = state[i].values_f16.data() + (size_t(indices[k_i]) * F + group) * B;
                                    axpy_f16(out, scores[k_i], vp, B);
                                }
                                for (int j = 0; j < B; ++j) out[j] *= sigmoid(query[B + j]);
                            }
                        }, 1);
                    }
                    gemm_into(ap + "o_proj", Y.data(), M, Out_buf.data(), D);
                } else {
                    S dp = p + "linear_attn.";
                    V QKV(size_t(M) * 4 * D), Z(size_t(M) * 2 * D);
                    V Abuf(size_t(M) * 2 * N), Bbuf(size_t(M) * 2 * N);
                    gemm_into(dp + "in_proj_qkv", X_buf.data(), M, QKV.data(), 4 * D);
                    gemm_into(dp + "in_proj_z", X_buf.data(), M, Z.data(), 2 * D);
                    gemm_into(dp + "in_proj_a", X_buf.data(), M, Abuf.data(), 2 * N);
                    gemm_into(dp + "in_proj_b", X_buf.data(), M, Bbuf.data(), 2 * N);

                    const auto& logA = vec_ref(dp + "A_log", 2 * N);
                    const auto& dt = vec_ref(dp + "dt_bias", 2 * N);
                    const auto& wn = vec_ref(dp + "norm", E);
                    if (state[i].memory.empty()) state[i].memory.assign(size_t(2 * N) * E * E, 0.f);
                    V Y(size_t(M) * 2 * D, 0.f);
                    const float inv_sqrt_e = 1.f / std::sqrt(float(E));
                    for (int t = 0; t < M; ++t) {
                        float* qkv = QKV.data() + size_t(t) * 4 * D;
                        conv_inplace(dp, state[i].conv, qkv, 4 * D, 1);
                        const float* zp = Z.data() + size_t(t) * 2 * D;
                        const float* ap_t = Abuf.data() + size_t(t) * 2 * N;
                        const float* bp_t = Bbuf.data() + size_t(t) * 2 * N;
                        float* yt = Y.data() + size_t(t) * 2 * D;
                        pool.parallel_for(2 * N, [&](int h_begin, int h_end) {
                            float diff_stack[256];
                            V diff_vec;
                            float* diff = (E <= 256) ? diff_stack : (diff_vec.resize(E), diff_vec.data());
                            for (int head = h_begin; head < h_end; ++head) {
                                int kh = head / 2;
                                const float* q = qkv + kh * E;
                                const float* k = q + D;
                                const float* v = qkv + 2 * D + head * E;
                                float qs = inv_sqrt_e / std::sqrt(dot(q, q, E) + 1e-6f);
                                float ks = 1.f / std::sqrt(dot(k, k, E) + 1e-6f);
                                float tv = ap_t[head] + dt[head];
                                float beta = sigmoid(bp_t[head]);
                                float decay = std::exp(-std::exp(logA[head]) * (std::max(0.f, tv) + std::log1p(std::exp(-std::fabs(tv)))));
                                float* mem = state[i].memory.data() + size_t(head) * E * E;
                                float* out = yt + head * E;
                                std::fill_n(diff, E, 0.f);
                                for (int r = 0; r < E; ++r) {
                                    float* row = mem + r * E;
                                    float ki = k[r] * ks;
                                    for (int j = 0; j < E; ++j) {
                                        row[j] *= decay;
                                        diff[j] += row[j] * ki;
                                    }
                                }
                                for (int j = 0; j < E; ++j) diff[j] = (v[j] - diff[j]) * beta;
                                std::fill_n(out, E, 0.f);
                                for (int r = 0; r < E; ++r) {
                                    float* row = mem + r * E;
                                    float ki = k[r] * ks;
                                    float qi = q[r] * qs;
                                    for (int j = 0; j < E; ++j) {
                                        row[j] += diff[j] * ki;
                                        out[j] += row[j] * qi;
                                    }
                                }
                                normalize(out, E, wn.data(), 0.f);
                                for (int j = 0; j < E; ++j) out[j] *= sigmoid(zp[head * E + j]);
                            }
                        }, std::max(1, (2 * N) / pool.threads()));
                    }
                    gemm_into(dp + "out_proj", Y.data(), M, Out_buf.data(), D);
                }
                for (int t = 0; t < M; ++t) {
                    combine(H_buf.data() + size_t(t) * HD, Out_buf.data() + size_t(t) * D,
                            Inj_buf.data() + size_t(t) * H);
                }

                // MLP / MoE batched across chunk M
                mix_batch(p + "mlp_hyper_connection.", H_buf, X_buf, &Inj_buf);
                S mp = p + "mlp.";
                if (!layer_is_moe[i]) {
                    int width = get(mp + "gate_proj").rows;
                    V G(size_t(M) * width), U(size_t(M) * width);
                    gemm_into(mp + "gate_proj", X_buf.data(), M, G.data(), width);
                    gemm_into(mp + "up_proj", X_buf.data(), M, U.data(), width);
                    for (size_t k_i = 0; k_i < G.size(); ++k_i) G[k_i] = silu(G[k_i]) * U[k_i];
                    gemm_into(mp + "down_proj", G.data(), M, Out_buf.data(), D);
                } else {
                    int total = get(mp + "gate").rows;
                    V Router(size_t(M) * total);
                    V ShGate(M);
                    gemm_into(mp + "gate", X_buf.data(), M, Router.data(), total);
                    gemm_into(mp + "shared_expert_gate", X_buf.data(), M, ShGate.data(), 1);

                    // Batched shared_expert
                    int sh_w = get(mp + "shared_expert.gate_proj").rows;
                    V ShOut(size_t(M) * D);
                    bool sh_gpu = false;
#ifdef DEARQWEN_VULKAN
                    if (!gpu_failed && gpu_rt) {
                        auto ig = vk_mats.find(mp + "shared_expert.gate_proj");
                        auto iu = vk_mats.find(mp + "shared_expert.up_proj");
                        auto id = vk_mats.find(mp + "shared_expert.down_proj");
                        if (ig != vk_mats.end() && iu != vk_mats.end() && id != vk_mats.end()) {
                            try {
                                gpu_rt->run_expert_gemm(ig->second, iu->second, id->second,
                                                        X_buf.data(), M, ShOut.data());
                                sh_gpu = true;
                            } catch (const exception& e) {
                                fprintf(stderr, "Vulkan shared GEMM: %s, disabling GPU\n", e.what());
                                gpu_failed = true;
                                vk_mats.clear();
                            }
                        }
                    }
#endif
                    if (!sh_gpu) {
                        V G(size_t(M) * sh_w), U(size_t(M) * sh_w);
                        gemm_into(mp + "shared_expert.gate_proj", X_buf.data(), M, G.data(), sh_w);
                        gemm_into(mp + "shared_expert.up_proj", X_buf.data(), M, U.data(), sh_w);
                        for (size_t k_i = 0; k_i < G.size(); ++k_i) G[k_i] = silu(G[k_i]) * U[k_i];
                        gemm_into(mp + "shared_expert.down_proj", G.data(), M, ShOut.data(), D);
                    }

                    // Initialize Out_buf with gated shared expert output
                    for (int t = 0; t < M; ++t) {
                        float g = sigmoid(ShGate[t]);
                        const float* sp_t = ShOut.data() + size_t(t) * D;
                        float* op_t = Out_buf.data() + size_t(t) * D;
                        for (int j = 0; j < D; ++j) op_t[j] = g * sp_t[j];
                    }

                    // Group routed tokens by expert ID so each active Q2 expert runs ONCE per chunk!
                    unordered_map<int, vector<pair<int, float>>> by_expert;
                    vector<int> order(total);
                    V weights(K);
                    for (int t = 0; t < M; ++t) {
                        float* rptr = Router.data() + size_t(t) * total;
                        check(all_of(rptr, rptr + total, [](float v) { return std::isfinite(v); }),
                              "router NaN");
                        iota(order.begin(), order.end(), 0);
                        partial_sort(order.begin(), order.begin() + K, order.end(),
                                     [&](int a, int b) { return rptr[a] > rptr[b]; });
                        for (int k_i = 0; k_i < K; ++k_i) weights[k_i] = rptr[order[k_i]];
                        softmax(weights);
                        for (int k_i = 0; k_i < K; ++k_i) {
                            by_expert[order[k_i]].emplace_back(t, weights[k_i]);
                        }
                    }

                    const auto& eg = get(mp + "switch_mlp.gate_proj");
                    const auto& eu = get(mp + "switch_mlp.up_proj");
                    const auto& ed = get(mp + "switch_mlp.down_proj");
                    int ew = eg.rows;
                    V ExX, ExG, ExU, ExY;
                    for (const auto& [eidx, routes] : by_expert) {
                        int bn = int(routes.size());
                        ExX.resize(size_t(bn) * D);
                        ExY.resize(size_t(bn) * D);
                        for (int k_i = 0; k_i < bn; ++k_i) {
                            std::memcpy(ExX.data() + size_t(k_i) * D,
                                        X_buf.data() + size_t(routes[k_i].first) * D,
                                        size_t(D) * sizeof(float));
                        }
                        bool ran_gpu = false;
#ifdef DEARQWEN_VULKAN
                        if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled && bn >= 2) {
                            uint64_t key = (uint64_t(i) << 32) | uint64_t(eidx);
                            auto* slot = gpu_rt->expert_cache_get(key, eg, eu, ed, eidx);
                            if (slot) {
                                gpu_rt->run_expert_gemm(slot->gate, slot->up, slot->down,
                                                        ExX.data(), bn, ExY.data());
                                ran_gpu = true;
                            }
                        }
#endif
                        if (!ran_gpu) {
                            ExG.resize(size_t(bn) * ew);
                            ExU.resize(size_t(bn) * ew);
                            eg.gemm_into(ExX.data(), bn, ExG.data(), eidx, &pool, use_fast_sdot);
                            eu.gemm_into(ExX.data(), bn, ExU.data(), eidx, &pool, use_fast_sdot);
                            for (size_t k_i = 0; k_i < ExG.size(); ++k_i) ExG[k_i] = silu(ExG[k_i]) * ExU[k_i];
                            ed.gemm_into(ExG.data(), bn, ExY.data(), eidx, &pool, use_fast_sdot);
                        }
                        for (int k_i = 0; k_i < bn; ++k_i) {
                            int t = routes[k_i].first;
                            float w = routes[k_i].second;
                            const float* src = ExY.data() + size_t(k_i) * D;
                            float* dst = Out_buf.data() + size_t(t) * D;
                            for (int j = 0; j < D; ++j) dst[j] += w * src[j];
                        }
                    }
                }
                for (int t = 0; t < M; ++t) {
                    combine(H_buf.data() + size_t(t) * HD, Out_buf.data() + size_t(t) * D,
                            Inj_buf.data() + size_t(t) * H);
                }
            }
            pos += M;
            if (is_final_chunk && predict_last) {
                mix_into("hyper_connection_mixer.", H_buf.data() + size_t(M - 1) * HD, s_x.data(), nullptr);
                s_logits.resize(emb.rows);
                mv_into("lm_head", s_x.data(), s_logits.data(), emb.rows);
                check(all_of(s_logits.begin(), s_logits.end(), [](float v) { return std::isfinite(v); }),
                      "invalid logits");
                last_tok = sample_from_logits(s_logits, sp, rng_state);
            }
        }
        double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) last_prefill_tps = double(n) / sec;
        return last_tok;
    }

    int step(int id, const uint64_t* ids, bool predict) {
        SampleParams greedy;
        return step_ex(id, ids, predict, greedy);
    }

    void reset() {
        for (auto& s : state) s.clear();
        lexical.clear();
        pos = 0;
    }

#ifdef DEARQWEN_VULKAN
    void populate_vulkan_tier(int tier, const S& mode, size_t vram_mb) {
        vk_mats.clear();
        gpu_offload_count = 0;
        gpu_offload_bytes = 0;
        gpu_failed = false;
        gpu_rt.reset();
        vk_tier = tier;
        if (tier <= 0) {
            active_backend = "cpu";
            return;
        }
        gpu_rt = make_unique<gpu::Runtime>();
        gpu_rt->init(vram_mb);
        gpu_device_name = gpu_rt->device_name;

        // Validate Q8 + Q2 + fused ops against CPU reference once before offloading.
        {
            V x(D);
            for (int i = 0; i < D; ++i) x[i] = std::sin(0.013f * i);
            auto& m8 = get(layer_is_full_attn[0] ? "layers.0.self_attn.q_proj" : "layers.0.linear_attn.in_proj_qkv");
            if (m8.bits == 8) {
                auto gm = gpu_rt->upload_matrix(m8, true, false);
                V ref = m8.run(x), got(m8.rows);
                gpu_rt->run_matvec(gm, x.data(), got.data());
                check(nn::accurate(ref, got), "Vulkan Q8 validation failed");
                if (mode == "auto") {
                    double cpu_us = nn::median([&] { return m8.run(x); });
                    double gpu_us = nn::median([&] { gpu_rt->run_matvec(gm, x.data(), got.data()); return got; });
                    fprintf(stderr, "Vulkan Q8 %.1f us vs CPU %.1f us\n", gpu_us, cpu_us);
                }
            }
            // Validate Q2 shader + fused silu_mul using synthetic tiny tensors (independent of model size)
            {
                constexpr int vc = 128, vr = 64;
                vector<uint8_t> pk(vr * vc / 4);
                V sc(vr * vc / 64), bi(sc.size()), xv(vc);
                for (size_t i = 0; i < pk.size(); ++i) pk[i] = uint8_t((i * 37 + 11) & 0xFF);
                for (size_t i = 0; i < sc.size(); ++i) { sc[i] = (1 + (i % 7)) * 0.01f; bi[i] = -float(i % 13) * 0.005f; }
                for (int i = 0; i < vc; ++i) xv[i] = std::cos(0.07f * i);
                Matrix m2{{pk.data(), pk.size() / 4, 3},
                          {reinterpret_cast<uint8_t*>(sc.data()), sc.size(), 2},
                          {reinterpret_cast<uint8_t*>(bi.data()), bi.size(), 2},
                          vr, vc, 2, 1};
                auto gm2 = gpu_rt->upload_matrix(m2, false, false);
                V ref2 = m2.run(xv), got2(vr);
                gpu_rt->run_matvec(gm2, xv.data(), got2.data());
                check(nn::accurate(ref2, got2), "Vulkan Q2 validation failed");
            }
            // Reset slabs after validation scratch uploads.
            gpu_rt.reset();
            gpu_rt = make_unique<gpu::Runtime>();
            gpu_rt->init(vram_mb);
        }

        auto try_upload = [&](const S& name) -> bool {
            if (!has_tensor(name)) return false;
            const auto& m = get(name);
            if ((m.bits != 8 && m.bits != 2) || m.banks != 1 || m.cols % 64 != 0) return false;
            size_t est = gpu::Runtime::estimate_matrix_bytes(m);
            if (!gpu_rt->can_fit_more(est)) return false;
            try {
                auto gm = gpu_rt->upload_matrix(m, true, true);
                gpu_offload_bytes += gm.gpu_bytes;
                ++gpu_offload_count;
                vk_mats.emplace(name, std::move(gm));
                return true;
            } catch (const exception& e) {
                fprintf(stderr, "Vulkan upload skip %s: %s\n", name.c_str(), e.what());
                return false;
            }
        };

        // Tier 1: attention projections only
        for (int i = 0; i < L; ++i) {
            S p = "layers." + to_string(i) + ".";
            if (layer_is_full_attn[i]) {
                try_upload(p + "self_attn.q_proj");
                try_upload(p + "self_attn.k_proj");
                try_upload(p + "self_attn.v_proj");
                try_upload(p + "self_attn.o_proj");
                try_upload(p + "self_attn.indexer.index_qk_proj");
            } else {
                try_upload(p + "linear_attn.in_proj_qkv");
                try_upload(p + "linear_attn.in_proj_z");
                try_upload(p + "linear_attn.out_proj");
            }
        }
        if (tier >= 2) {
            // Tier 2: ALL dense Q8 projections (shared_expert, HC, PLE, gate, lm_head)
            for (int i = 0; i < L; ++i) {
                S p = "layers." + to_string(i) + ".";
                if (layer_is_moe[i]) {
                    try_upload(p + "mlp.shared_expert.gate_proj");
                    try_upload(p + "mlp.shared_expert.up_proj");
                    try_upload(p + "mlp.shared_expert.down_proj");
                    try_upload(p + "mlp.gate");
                }
                if (layer_has_ple[i]) {
                    try_upload(p + "ple.key_proj");
                    try_upload(p + "ple.value_proj");
                }
                try_upload(p + "attn_hyper_connection.input_mix_weight_down");
                try_upload(p + "attn_hyper_connection.input_mix_weight_up");
                try_upload(p + "mlp_hyper_connection.input_mix_weight_down");
                try_upload(p + "mlp_hyper_connection.input_mix_weight_up");
            }
            try_upload("hyper_connection_mixer.input_mix_weight_down");
            try_upload("hyper_connection_mixer.input_mix_weight_up");
            try_upload("lm_head");
        }
        if (tier >= 3 && layer_is_moe[0]) {
            const auto& eg = get("layers.0.mlp.switch_mlp.gate_proj");
            const auto& ed = get("layers.0.mlp.switch_mlp.down_proj");
            gpu_rt->init_expert_cache(eg, ed, 1536ull * 1024 * 1024);
        }
        active_backend = gpu_offload_count > 0 ? "vulkan" : "cpu";
        fprintf(stderr, "Vulkan tier %d: %zu projections (%.1f MiB), Q2 cache %zu slots\n",
                tier, gpu_offload_count, gpu_offload_bytes / (1024.0 * 1024.0),
                gpu_rt->expert_cache.capacity_slots);
    }
#endif

    double bench_end_to_end(int tokens_count) {
        reset();
        vector<int> toks(tokens_count);
        for (int i = 0; i < tokens_count; ++i) toks[i] = i % std::min(128, get("embed_tokens").rows);
        vector<uint64_t> ple_ids(size_t(tokens_count) * 16, 0);
        // Warm up once so caches/mmap are hot and compare steady-state speed fairly.
        int warm = prefill_ex(toks.data(), ple_ids.data(), tokens_count, true, SampleParams{});
        (void)step(warm, ple_ids.data(), true);
        reset();
        auto t0 = chrono::steady_clock::now();
        int pred = prefill_ex(toks.data(), ple_ids.data(), tokens_count, true, SampleParams{});
        for (int d = 0; d < 2; ++d) {
            pred = step(pred, ple_ids.data(), true);
        }
        double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
        reset();
        return ms;
    }

    S profile_signature() const {
        return gpu_device_name + "|" + cpu_isa_string() + "|" + to_string(cpu_features().cores) +
               "|D" + to_string(D) + "L" + to_string(L) + "K" + to_string(K);
    }

    void tune_ex(int requested_threads, const S& mode, size_t vram_mb,
                 const S& profile_path, bool retune) {
        init_metadata();
        graphs.clear();
        gpu_offload_count = 0;
        gpu_offload_bytes = 0;
        gpu_failed = false;

        // Check saved tuning profile first when in auto mode.
        int saved_threads = 0, saved_tier = -1, saved_chunk = 16;
        if (mode == "auto" && !retune && !profile_path.empty()) {
            ifstream f(profile_path);
            if (f.is_open()) {
                stringstream buf;
                buf << f.rdbuf();
                S content = buf.str();
                if (extract_json_str(content, "signature") == profile_signature()) {
                    saved_threads = extract_json_int(content, "threads", 0);
                    saved_tier = extract_json_int(content, "tier", -1);
                    saved_chunk = extract_json_int(content, "prefill_chunk", 16);
                    if (saved_threads >= 1) {
                        fprintf(stderr, "Loaded tuning profile: threads=%d tier=%d chunk=%d\n",
                                saved_threads, saved_tier, saved_chunk);
                    }
                }
            }
        }

        // Thread count selection
        vector<int> candidates;
        if (requested_threads > 0) {
            candidates = {requested_threads};
        } else if (saved_threads > 0) {
            candidates = {saved_threads};
        } else if (cpu_features().cores >= 6) {
            candidates = {4, 6, std::min(8, cpu_features().cores)};
            sort(candidates.begin(), candidates.end());
            candidates.erase(unique(candidates.begin(), candidates.end()), candidates.end());
        } else {
            candidates = {1, std::max(1, std::min(2, cpu_features().cores))};
            if (candidates[0] == candidates[1]) candidates.resize(1);
        }

        V x(D);
        for (int i = 0; i < D; ++i) x[i] = std::sin(0.013f * i);
        const Matrix* gate_m = has_tensor("layers.0.mlp.shared_expert.gate_proj")
                                   ? &get("layers.0.mlp.shared_expert.gate_proj")
                                   : (has_tensor("layers.0.mlp.gate_proj") ? &get("layers.0.mlp.gate_proj") : nullptr);
        const Matrix* routed_m = has_tensor("layers.0.mlp.switch_mlp.gate_proj")
                                     ? &get("layers.0.mlp.switch_mlp.gate_proj")
                                     : nullptr;

        int chosen_threads = candidates[0];
        if (candidates.size() > 1 && gate_m) {
            double best_us = numeric_limits<double>::infinity();
            for (int th : candidates) {
                pool.set_threads(th);
                cpuThreads = th;
                auto run_bench = [&]() {
                    V y(gate_m->rows);
                    if (use_fast_sdot && gate_m->bits && cpu_features().dotprod) {
                        gate_m->run_sdot_into(x.data(), y.data(), 0, &pool, qv_scratch);
                    } else {
                        gate_m->run_into(x.data(), y.data(), 0, &pool);
                    }
                    if (routed_m) {
                        V z(routed_m->rows);
                        for (int k = 0; k < std::min(K, int(routed_m->banks)); ++k) {
                            if (use_fast_sdot && routed_m->bits && cpu_features().dotprod) {
                                routed_m->run_sdot_into(x.data(), z.data(), k, &pool, qv_scratch);
                            } else {
                                routed_m->run_into(x.data(), z.data(), k, &pool);
                            }
                            y[0] += z[0];
                        }
                    }
                    return y;
                };
                run_bench();
                double us = nn::median(run_bench);
                fprintf(stderr, "CPU %d threads (%s): %.1f us\n", th, cpu_isa_string().c_str(), us);
                if (us < best_us) {
                    best_us = us;
                    chosen_threads = th;
                }
            }
        }
        cpuThreads = chosen_threads;
        pool.set_threads(chosen_threads);
        prefillChunk = std::clamp(saved_chunk, 4, 32);
        fprintf(stderr, "CPU selected: %d threads (ISA: %s)\n", chosen_threads, cpu_isa_string().c_str());

#ifdef DEARQWEN_VULKAN
        if (mode != "cpu" && mode != "npu") {
            int chosen_tier = 0;
            try {
                if (saved_tier >= 0 && mode == "auto" && !retune) {
                    populate_vulkan_tier(saved_tier, mode, vram_mb);
                    chosen_tier = saved_tier;
                } else if (mode == "gpu") {
                    populate_vulkan_tier(2, mode, vram_mb);
                    chosen_tier = 2;
                } else if (mode == "hybrid") {
                    populate_vulkan_tier(3, mode, vram_mb);
                    chosen_tier = 3;
                } else {
                    // End-to-end auto-tuning across CPU and Vulkan tiers!
                    double cpu_ms = bench_end_to_end(8);
                    double best_ms = cpu_ms;
                    fprintf(stderr, "AutoTune tier 0 (CPU only): %.1f ms\n", cpu_ms);
                    for (int tier : {1, 2, 3}) {
                        populate_vulkan_tier(tier, mode, vram_mb);
                        if (gpu_offload_count == 0) continue;
                        double ms = bench_end_to_end(8);
                        fprintf(stderr, "AutoTune tier %d (Vulkan, %zu mats, %.0f MiB): %.1f ms\n",
                                tier, gpu_offload_count, gpu_offload_bytes / (1024.0 * 1024.0), ms);
                        if (ms < best_ms * 0.97) {
                            best_ms = ms;
                            chosen_tier = tier;
                        }
                    }
                    if (chosen_tier != vk_tier) populate_vulkan_tier(chosen_tier, mode, vram_mb);
                }
            } catch (const exception& e) {
                fprintf(stderr, "Vulkan: %s\n", e.what());
                gpu_rt.reset();
                vk_mats.clear();
                gpu_offload_count = 0;
                gpu_offload_bytes = 0;
                active_backend = "cpu";
            }
            if (mode == "auto" && !profile_path.empty()) {
                ofstream out(profile_path);
                if (out.is_open()) {
                    out << "{\n"
                        << "  \"signature\": \"" << profile_signature() << "\",\n"
                        << "  \"threads\": " << cpuThreads << ",\n"
                        << "  \"tier\": " << chosen_tier << ",\n"
                        << "  \"prefill_chunk\": " << prefillChunk << "\n"
                        << "}\n";
                }
            }
            fprintf(stderr, "Vulkan projections: %zu\n", gpu_offload_count);
        }
#else
        projections.clear();
        if (mode != "cpu" && mode != "npu") {
            try {
                gpu_rt = make_unique<gpu::Runtime>();
                gpu_rt->init();
                size_t used = 0;
                for (int i = 0; i < L; ++i) {
                    S name = "layers." + to_string(i) + (layer_is_full_attn[i] ? ".self_attn.q_proj" : ".linear_attn.in_proj_qkv");
                    if (!has_tensor(name)) continue;
                    auto& m = get(name);
                    if (m.bits != 8 || m.cols != D) continue;
                    used += size_t(m.rows) * m.cols + m.scale.count * 8;
                    if (used > 80ull * 1024 * 1024) break;
                    auto projection = make_unique<gpu::Projection>(*gpu_rt);
                    projection->build(m);
                    check(nn::accurate(m.run(x), projection->run(x)), "GPU validation failed");
                    if (projections.empty()) {
                        double cpu = nn::median([&] { return m.run(x); });
                        double hw = nn::median([&] { return projection->run(x); });
                        fprintf(stderr, GPU_NAME " %.1f us vs CPU %.1f us\n", hw, cpu);
                        if (mode == "auto" && hw >= cpu * 0.95) break;
                    }
                    projections[name] = move(projection);
                }
                gpu_offload_count = projections.size();
                if (!projections.empty()) active_backend = "opencl";
            } catch (const exception& e) {
                fprintf(stderr, GPU_NAME ": %s\n", e.what());
            }
            if (projections.empty()) gpu_rt.reset();
            fprintf(stderr, GPU_NAME " projections: %zu\n", projections.size());
        }
#endif

        // NNAPI fallback / hybrid path (preserves existing contract & tests/test_driver.py!)
        for (int type : {3, 4}) {
            if (type == 3 && gpu_offload_count > 0) continue;
            S label = type == 3 ? "gpu" : "npu";
            if (mode != "auto" && mode != "hybrid" && mode != label) continue;
            try {
                auto device = nn::device(type);
                S suffix = type == 3 ? "mlp.shared_expert.gate_proj" : "mlp.shared_expert.up_proj";
                if (!has_tensor("layers.0." + suffix)) continue;
                auto& matrix = get("layers.0." + suffix);
                auto first = make_unique<nn::Graph>();
                first->build(device, matrix);
                auto ref = matrix.run(x);
                check(nn::accurate(ref, first->run(x)), "relative RMS error > 1%");
                double cpu = nn::median([&]() { return matrix.run(x); });
                double hw = nn::median([&]() { return first->run(x); });
                fprintf(stderr, "%s %.1f us vs CPU %.1f us\n", label.c_str(), hw, cpu);
                if (mode == "auto" && hw >= cpu * 0.95) continue;
                size_t used = 0;
                for (int i = 0; i < L; ++i) {
                    S key = "layers." + to_string(i) + "." + suffix;
                    if (!has_tensor(key)) continue;
                    auto& m = get(key);
                    used += size_t(m.rows) * m.cols * 4;
                    if (used > 64ull * 1024 * 1024) break;
                    auto g = i ? make_unique<nn::Graph>() : move(first);
                    if (i) g->build(device, m);
                    check(nn::accurate(m.run(x), g->run(x)), "driver validation failed");
                    graphs[key] = move(g);
                }
            } catch (const exception& e) {
                fprintf(stderr, "%s: %s\n", label.c_str(), e.what());
            }
        }
        size_t total_offload = graphs.size() + gpu_offload_count;
        fprintf(stderr, "Offloaded projections: %zu\n", total_offload);
    }

    S stats_json() const {
        auto sys = sysmon::read_stats();
        uint64_t q2_slots = 0, q2_hits = 0, q2_misses = 0;
#ifdef DEARQWEN_VULKAN
        if (gpu_rt) {
            q2_slots = gpu_rt->expert_cache.capacity_slots;
            q2_hits = gpu_rt->expert_cache.hits;
            q2_misses = gpu_rt->expert_cache.misses;
        }
#endif
        ostringstream os;
        os << "{"
           << "\"backend\":\"" << active_backend << "\","
           << "\"device\":\"" << gpu_device_name << "\","
           << "\"cpu_isa\":\"" << cpu_isa_string() << "\","
           << "\"cpu_threads\":" << cpuThreads << ","
           << "\"prefill_chunk\":" << prefillChunk << ","
           << "\"gpu_projections\":" << gpu_offload_count << ","
           << "\"gpu_mb\":" << (gpu_offload_bytes / (1024.0 * 1024.0)) << ","
           << "\"nnapi_projections\":" << graphs.size() << ","
           << "\"q2_cache_slots\":" << q2_slots << ","
           << "\"q2_cache_hits\":" << q2_hits << ","
           << "\"q2_cache_misses\":" << q2_misses << ","
           << "\"ple_cache_hits\":" << ple_cache.hits << ","
           << "\"ple_cache_misses\":" << ple_cache.misses << ","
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

static thread_local S last_error;
template <class F>
int protect(F f) {
    try {
        return f();
    } catch (const exception& e) {
        last_error = e.what();
        return -1;
    }
}

DQ_EXPORT const char* sq_error() { return last_error.c_str(); }

DQ_EXPORT Engine* sq_new(const int* c) {
    try {
        return new Engine(c);
    } catch (const exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

DQ_EXPORT Engine* sq_new_ex(const int* c, float rope_theta) {
    try {
        return new Engine(c, rope_theta);
    } catch (const exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

DQ_EXPORT void sq_delete(Engine* e) { delete e; }

DQ_EXPORT int sq_add(Engine* e, const char* key, Matrix* m, int ple) {
    return protect([&] {
        check(m->rows > 0 && m->cols > 0 && m->banks > 0, "invalid dimensions");
        size_t count = size_t(m->rows) * size_t(m->cols) * m->banks;
        if (m->bits) {
            check((m->bits == 2 || m->bits == 8) && m->cols % 64 == 0 &&
                      m->weights.type == 3 && m->weights.count == count / (32 / m->bits) &&
                      m->scale.count == count / 64 && m->bias.count == count / 64,
                  "invalid packing");
        } else {
            check(count == m->weights.count && m->weights.type != 3, "invalid size");
        }
        if (ple) e->table.push_back(*m);
        else check(e->tensors.emplace(key, *m).second, S("duplicate: ") + key);
        return 0;
    });
}

DQ_EXPORT int sq_tune(Engine* e, int threads, const char* mode) {
    return protect([&] {
        e->tune_ex(threads, mode ? mode : "auto", 0, "", false);
        return 0;
    });
}

DQ_EXPORT int sq_tune_ex(Engine* e, int threads, const char* mode, int vram_mb,
                         const char* profile_path, int retune) {
    return protect([&] {
        e->tune_ex(threads, mode ? mode : "auto", vram_mb > 0 ? size_t(vram_mb) : 0,
                   profile_path ? profile_path : "", retune != 0);
        return 0;
    });
}

DQ_EXPORT int sq_reset(Engine* e) {
    return protect([&] {
        e->reset();
        return 0;
    });
}

DQ_EXPORT int sq_step(Engine* e, int token, const uint64_t* indices, int predict) {
    return protect([&] { return e->step(token, indices, predict != 0); });
}

DQ_EXPORT int sq_step_ex(Engine* e, int token, const uint64_t* indices, int predict,
                         float temperature, float top_p, int top_k, uint64_t seed) {
    return protect([&] {
        SampleParams sp{temperature, top_p, top_k, seed};
        if (seed != 0) e->rng_state = seed;
        return e->step_ex(token, indices, predict != 0, sp);
    });
}

DQ_EXPORT int sq_prefill(Engine* e, const int* tokens, const uint64_t* indices, int count,
                         int predict_last, float temperature, float top_p, int top_k, uint64_t seed) {
    return protect([&] {
        SampleParams sp{temperature, top_p, top_k, seed};
        if (seed != 0) e->rng_state = seed;
        return e->prefill_ex(tokens, indices, count, predict_last != 0, sp);
    });
}

DQ_EXPORT int sq_stats(Engine* e, char* buf, int buf_len) {
    return protect([&] {
        S s = e->stats_json();
        if (!buf || buf_len <= 0) return int(s.size());
        size_t n = std::min(s.size(), size_t(buf_len - 1));
        std::memcpy(buf, s.data(), n);
        buf[n] = '\0';
        return int(n);
    });
}
