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
#include "attention_opt.hpp"
#include "inkling2.hpp"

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
    size_t capacity = 32768;
    size_t row_dim = 0;
    list<uint64_t> lru;
    unordered_map<uint64_t, pair<V, list<uint64_t>::iterator>> map;
    uint64_t hits = 0, misses = 0;
    uint64_t reads_since_advise = 0;

    void clear() {
        lru.clear();
        map.clear();
    }

    void trim(size_t keep) {
        while (map.size() > keep && !lru.empty()) {
            uint64_t victim = lru.back();
            lru.pop_back();
            map.erase(victim);
        }
    }

#if defined(__linux__)
    static void advise_row(uint64_t global_idx, const vector<Matrix>& tables) {
        uint64_t idx = global_idx;
        for (const auto& m : tables) {
            if (idx >= uint64_t(m.rows)) {
                idx -= m.rows;
                continue;
            }
            if (!m.bits) {
                const size_t eb = (m.weights.type < 2) ? 2 : 4;
                const size_t row_bytes = size_t(m.cols) * eb;
                const size_t off = size_t(idx) * row_bytes;
                const size_t total = m.weights.count * eb;
                if (m.weights.p && row_bytes > 0 && off <= total && row_bytes <= total - off) {
                    sysmon::advise_willneed(m.weights.p + off, row_bytes);
                }
            } else {
                const size_t row_bytes = size_t(m.cols) * size_t(m.bits) / 8;
                const size_t w_eb = (m.weights.type < 2) ? 2 : 4;
                const size_t off = size_t(idx) * row_bytes;
                const size_t total = m.weights.count * w_eb;
                if (m.weights.p && row_bytes > 0 && off <= total && row_bytes <= total - off) {
                    sysmon::advise_willneed(m.weights.p + off, row_bytes);
                }
                if (m.cols >= 64 && (m.cols % 64 == 0)) {
                    const size_t g_row = size_t(m.cols) / 64;
                    const size_t g_off = size_t(idx) * g_row;
                    if (m.scale.p && g_off <= m.scale.count && g_row <= m.scale.count - g_off) {
                        const size_t eb = (m.scale.type < 2) ? 2 : 4;
                        sysmon::advise_willneed(m.scale.p + g_off * eb, g_row * eb);
                    }
                    if (m.bias.p && g_off <= m.bias.count && g_row <= m.bias.count - g_off) {
                        const size_t eb = (m.bias.type < 2) ? 2 : 4;
                        sysmon::advise_willneed(m.bias.p + g_off * eb, g_row * eb);
                    }
                }
            }
            break;
        }
    }
#endif

    void fetch(uint64_t global_idx, const vector<Matrix>& tables, float* dst) {
        check(row_dim > 0, "PLE row_dim not initialized");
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
                trim(capacity - 1);
            }
            lru.push_front(global_idx);
            map.emplace(global_idx, make_pair(std::move(row), lru.begin()));
        } else if (!map.empty()) {
            clear();
        }
        // Periodically hint the OS kernel to drop cold PLE page-cache pages only under RAM pressure.
        if (++reads_since_advise >= 16384) {
            reads_since_advise = 0;
            auto sys = sysmon::read_stats();
            if (sys.mem_avail_mb > 0 && sys.mem_avail_mb < 3072) {
                for (const auto& m : tables) {
                    size_t bytes = m.bits ? (size_t(m.rows) * size_t(m.cols) * size_t(m.bits) / 8)
                                          : (size_t(m.rows) * size_t(m.cols) * (m.weights.type < 2 ? 2 : 4));
                    sysmon::advise_dontneed(m.weights.p, bytes);
                }
            }
        }
    }
};

struct State {
    V conv;
    V memory;
    KvCacheF16 kv;
    QsaState qsa;

    void clear() {
        conv.clear();
        memory.clear();
        kv.clear();
        qsa.clear();
    }
};

struct LayerSnapshot {
    V conv;
    V memory;
    int kv_len = 0;
    QsaSnapshot qsa_snap;
};

struct EngineSnapshot {
    bool valid = false;
    int pos = 0;
    V lexical;
    vector<LayerSnapshot> layers;
};

struct PrefillScratch {
    V H_buf, X_buf, Out_buf, Inj_buf;
    V U, Z_all, Inj_raw, Z_r, G_all;
    V Q, Kbuf, Vbuf, Y_attn, idx_proj;
    V QKV, Z, Abuf, Bbuf, Y_delta;
    V mlp_G, mlp_U;
    V Router, ShGate, ShOut, sh_G, sh_U;
    V ExX, ExG, ExU, ExY, ExAllY;
    vector<vector<pair<int, float>>> by_expert;
    vector<int> active_experts, cpu_experts;
    vector<size_t> cpu_off;

    void ensure(int M, int D, int HD, int H, int R, int A, int F, int B, int N) {
        auto grow = [](V& v, size_t n) {
            if (v.size() < n) v.resize(n);
        };
        grow(H_buf, size_t(M) * HD);
        grow(X_buf, size_t(M) * D);
        grow(Out_buf, size_t(M) * D);
        grow(Inj_buf, size_t(M) * H);
        grow(U, size_t(M) * HD);
        grow(Z_all, size_t(M) * (R + H));
        grow(Inj_raw, size_t(M) * H);
        grow(Z_r, size_t(M) * R);
        grow(G_all, size_t(M) * HD);
        grow(Q, size_t(M) * 2 * A * B);
        grow(Kbuf, size_t(M) * F * B);
        grow(Vbuf, size_t(M) * F * B);
        grow(Y_attn, size_t(M) * A * B);
        grow(idx_proj, size_t(M) * 5 * QsaState::WIDTH);
        grow(QKV, size_t(M) * 4 * D);
        grow(Z, size_t(M) * 2 * D);
        grow(Abuf, size_t(M) * std::max(2 * N, 1));
        grow(Bbuf, size_t(M) * std::max(2 * N, 1));
        grow(Y_delta, size_t(M) * 2 * D);
    }
};

static string dq_getenv(const char* name) {
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return "";
    string val(buf);
    std::free(buf);
    return val;
#else
    const char* v = std::getenv(name);
    return v ? string(v) : "";
#endif
}

struct StageProfile {
    double embed = 0, ple = 0, hc_mix = 0;
    double delta_proj = 0, delta_rec = 0;
    double attn_proj = 0, attn_core = 0;
    double moe_router = 0, moe_shared = 0, moe_routed = 0;
    double lm_head = 0;

    void reset() { *this = StageProfile{}; }
    void print(const char* kind, int n_tok, double total_ms) const {
        if (total_ms <= 0.0) return;
        auto pct = [&](double v) { return 100.0 * v / total_ms; };
        fprintf(stderr,
                "[PROFILE] %s n=%d total=%.1fms (%.2fms/tok) | "
                "embed=%.1f(%.0f%%) ple=%.1f(%.0f%%) hc=%.1f(%.0f%%) "
                "dproj=%.1f(%.0f%%) drec=%.1f(%.0f%%) "
                "aproj=%.1f(%.0f%%) acore=%.1f(%.0f%%) "
                "rtr=%.1f(%.0f%%) sh=%.1f(%.0f%%) rtd=%.1f(%.0f%%) "
                "lm=%.1f(%.0f%%)\n",
                kind, n_tok, total_ms, total_ms / std::max(1, n_tok),
                embed, pct(embed), ple, pct(ple), hc_mix, pct(hc_mix),
                delta_proj, pct(delta_proj), delta_rec, pct(delta_rec),
                attn_proj, pct(attn_proj), attn_core, pct(attn_core),
                moe_router, pct(moe_router), moe_shared, pct(moe_shared),
                moe_routed, pct(moe_routed), lm_head, pct(lm_head));
    }
};

struct SampleParams {
    float temperature = 0.f;
    float top_p = 1.f;
    int top_k = 0;
    uint64_t seed = 0;
};

static SampleParams sanitize_sample(float temperature, float top_p, int top_k, uint64_t seed) {
    check(std::isfinite(temperature), "non-finite temperature");
    check(std::isfinite(top_p), "non-finite top_p");
    SampleParams sp;
    sp.temperature = std::max(0.f, temperature);
    sp.top_p = std::clamp(top_p, 1e-6f, 1.f);
    sp.top_k = std::max(0, top_k);
    sp.seed = seed;
    return sp;
}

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
        if (!std::isfinite(p)) p = 0.f;
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
    double inv_s = 1.0 / sum;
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
    unique_ptr<inkling2::InklingEngine> inkling;
    int D, H, R, L, K, N, E, A, F, B, rot, context, pos = 0;
    float offset = 0.f;
    float rope_theta = 1e7f;
    int cpuThreads = 1;
    int prefillChunk = 64;
    bool use_fast_sdot = true;
    bool moe_2wave = false;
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
    V s_attn_q, s_attn_k, s_attn_v, s_attn_y, s_idx_proj;
    V s_router, s_sh_out, s_exp_g, s_exp_u, s_exp_y, s_exp_outs;
    V s_moe_g, s_moe_u;
    vector<QuantizedVec> s_moe_qv;
    V s_conv_tmp;
    vector<int> s_order, s_cpu_exp;
    V s_weights, s_cpu_w;
    PrefillScratch pf;
    EngineSnapshot snap;
    V s_logits;
    V s_ple_emb, s_ple_key, s_ple_val, s_ple_add, s_ple_norm;
    QuantizedVec qv_scratch;
    QuantizedVec qv_scratch_down;
    QuantizedVec qv_hc_up;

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
    uint64_t gpu_hc_fused = 0;
    uint64_t mem_pressure_events = 0;
    uint64_t tokens_since_mem_check = 0;
    string active_backend = "cpu";
    string gpu_device_name;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    uint64_t rng_state = 0x123456789ABCDEF0ull;
    bool profile_enabled = false;
    StageProfile prof;

    using ProfClock = chrono::steady_clock;
    inline ProfClock::time_point prof_now() const {
        return profile_enabled ? ProfClock::now() : ProfClock::time_point{};
    }
    inline void prof_add(double& acc, ProfClock::time_point t0) const {
        if (profile_enabled) {
            acc += chrono::duration<double, milli>(ProfClock::now() - t0).count();
        }
    }

    // Default constructor for Inkling 2 Mini mode (zero Qwen4 allocations).
    Engine()
        : D(0), H(0), R(0), L(0), K(0), N(0), E(0), A(0), F(0), B(0), rot(0), context(0),
          pool(1) {}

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
        if (dq_getenv("DEARQWEN_PROFILE") == "1") {
            profile_enabled = true;
        }
        if (dq_getenv("DEARQWEN_EXACT_CPU") == "1") {
            use_fast_sdot = false;
        }
        if (dq_getenv("DEARQWEN_MOE_2WAVE") == "1") {
            moe_2wave = true;
        }
        if (string cenv = dq_getenv("DEARQWEN_PREFILL_CHUNK"); !cenv.empty()) {
            int cv = std::atoi(cenv.c_str());
            if (cv >= 1) prefillChunk = std::clamp(cv, 1, 64);
        }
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
            if (!m.bits && m.weights.count <= 65536 && (m.rows == 1 || m.cols == 1)) {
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
        s_idx_proj.resize(5 * QsaState::WIDTH);
        for (int i = 0; i < L; ++i) {
            if (layer_is_full_attn[i]) {
                state[i].kv.init(context, F, B);
                state[i].qsa.init(context);
            }
        }
        s_ple_emb.resize(D);
        s_ple_key.resize(H * D);
        s_ple_val.resize(D);
        s_ple_add.resize(H * D);
        s_ple_norm.resize(H * D);
        s_sh_out.resize(D);
        s_exp_y.resize(D);
        if (K > 0) {
            for (int i = 0; i < L; ++i) {
                if (layer_is_moe[i]) {
                    const int ew = get("layers." + to_string(i) + ".mlp.switch_mlp.gate_proj").rows;
                    const size_t n_slots = size_t(1 + K);
                    s_moe_g.resize(n_slots * size_t(ew));
                    s_moe_u.resize(n_slots * size_t(ew));
                    s_exp_outs.resize(n_slots * size_t(D));
                    s_moe_qv.resize(n_slots);
                    break;
                }
            }
        }
    }

#if defined(__linux__)
    static void advise_matrix_bank(const Matrix& m, size_t bank) {
        if (!m.bits || bank >= m.banks) return;
        const size_t w_bank = size_t(m.rows) * size_t(m.cols) * size_t(m.bits) / 8;
        if (m.weights.p && w_bank > 0) {
            const size_t w_eb = (m.weights.type < 2) ? 2 : 4;
            const size_t w_total = m.weights.count * w_eb;
            const size_t off = bank * w_bank;
            if (off <= w_total && w_bank <= w_total - off) {
                sysmon::advise_willneed(m.weights.p + off, w_bank);
            }
        }
        if (m.cols >= 64 && (m.cols % 64 == 0)) {
            const size_t groups_per_bank = size_t(m.rows) * (size_t(m.cols) / 64);
            const size_t g_off = bank * groups_per_bank;
            if (groups_per_bank > 0) {
                if (m.scale.p && g_off <= m.scale.count && groups_per_bank <= m.scale.count - g_off) {
                    const size_t eb = (m.scale.type < 2) ? 2 : 4;
                    sysmon::advise_willneed(m.scale.p + g_off * eb, groups_per_bank * eb);
                }
                if (m.bias.p && g_off <= m.bias.count && groups_per_bank <= m.bias.count - g_off) {
                    const size_t eb = (m.bias.type < 2) ? 2 : 4;
                    sysmon::advise_willneed(m.bias.p + g_off * eb, groups_per_bank * eb);
                }
            }
        }
    }
#endif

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

    bool can_fuse_cpu_sdot(const S& name, const QuantizedVec& qv) const {
        if (!use_fast_sdot || !cpu_features().dotprod) return false;
#ifdef DEARQWEN_VULKAN
        if (!gpu_failed && gpu_rt && vk_mats.count(name)) return false;
#else
        if (!gpu_failed && projections.count(name)) return false;
#endif
        if (graphs.count(name)) return false;
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const Matrix& m = it->second;
        return m.bits != 0 && m.banks == 1 && qv.cols == m.cols && (m.bits != 2 || qv.has_q2);
    }

    void mv_prequant_into(const S& name, const float* x, const QuantizedVec& qv,
                          float* y, int out, int expert = 0) {
        auto& m = get(name);
        check(m.rows == out, "projection: " + name);
        bool on_accel = false;
#ifdef DEARQWEN_VULKAN
        if (!gpu_failed && expert == 0 && gpu_rt && vk_mats.count(name)) on_accel = true;
#else
        if (!gpu_failed && expert == 0 && projections.count(name)) on_accel = true;
#endif
        if (!on_accel && expert == 0 && graphs.count(name)) on_accel = true;
        if (!on_accel && use_fast_sdot && m.bits && cpu_features().dotprod &&
            qv.cols == m.cols && (m.bits != 2 || qv.has_q2)) {
            m.run_sdot_prequant_into(qv, y, expert, &pool);
            return;
        }
        mv_into(name, x, y, out, expert);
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
        s_gate.resize(HD);
        bool hc_done = false;
#ifdef DEARQWEN_VULKAN
        if (!gpu_failed && gpu_rt) {
            auto idown = vk_mats.find(p + "input_mix_weight_down");
            auto iup = vk_mats.find(p + "input_mix_weight_up");
            if (idown != vk_mats.end() && iup != vk_mats.end()) {
                try {
                    const bool fused_inj = (rank == R + H);
                    const bool need_sep_inj = (inject_opt != nullptr && !fused_inj);
                    auto iinj = need_sep_inj ? vk_mats.find(p + "block_inject_weight") : vk_mats.end();
                    const gpu::GpuMatrix* inj_mat = (need_sep_inj && iinj != vk_mats.end()) ? &iinj->second : nullptr;
                    float* gpu_inj_out = (inject_opt != nullptr && (fused_inj || inj_mat != nullptr)) ? inject_opt : nullptr;
                    auto batch = gpu_rt->submit_hc_mix_async(
                        idown->second, inj_mat, iup->second, s_u.data(), HD, R, H, s_gate.data(), gpu_inj_out);
                    if (need_sep_inj && inj_mat == nullptr) {
                        mv_into(p + "block_inject_weight", s_u.data(), inject_opt, H);
                    }
                    gpu_rt->wait_batch(batch);
                    if (inject_opt) {
                        for (int i = 0; i < H; ++i) inject_opt[i] = 2.f * sigmoid(inject_opt[i] / H);
                    }
                    ++gpu_hc_fused;
                    hc_done = true;
                } catch (const exception& e) {
                    fprintf(stderr, "Vulkan HC mix %s: %s, disabling GPU\n", p.c_str(), e.what());
                    gpu_failed = true;
                    vk_mats.clear();
                    gpu_offload_count = 0;
                    gpu_offload_bytes = 0;
                }
            }
        }
#endif
        const float inv_h = 1.f / float(H);
        if (!hc_done) {
            const auto& m_down = get(p + "input_mix_weight_down");
            const auto& m_up = get(p + "input_mix_weight_up");
            bool pq_u = false;
            if (use_fast_sdot && cpu_features().dotprod && m_down.bits && (HD % 64 == 0)) {
                bool need_q2 = (m_down.bits == 2);
                if (inject_opt && rank == R) need_q2 = need_q2 || (get(p + "block_inject_weight").bits == 2);
                quantize_input(s_u.data(), HD, qv_scratch, need_q2);
                pq_u = true;
            }
            if (pq_u && inject_opt && rank == R &&
                can_fuse_cpu_sdot(p + "input_mix_weight_down", qv_scratch) &&
                can_fuse_cpu_sdot(p + "block_inject_weight", qv_scratch)) {
                const Matrix* ms[2] = {&m_down, &get(p + "block_inject_weight")};
                float* ys[2] = {s_z.data(), inject_opt};
                run_multi_sdot_prequant(qv_scratch, ms, ys, 2, &pool);
                for (int i = 0; i < H; ++i) inject_opt[i] = 2.f * fast_sigmoid_f32(inject_opt[i] / H);
            } else {
                if (pq_u) mv_prequant_into(p + "input_mix_weight_down", s_u.data(), qv_scratch, s_z.data(), rank);
                else mv_into(p + "input_mix_weight_down", s_u.data(), s_z.data(), rank);
                if (inject_opt) {
                    if (rank == R) {
                        if (pq_u) mv_prequant_into(p + "block_inject_weight", s_u.data(), qv_scratch, inject_opt, H);
                        else mv_into(p + "block_inject_weight", s_u.data(), inject_opt, H);
                    } else {
                        for (int i = 0; i < H; ++i) inject_opt[i] = s_z[R + i];
                    }
                    for (int i = 0; i < H; ++i) inject_opt[i] = 2.f * fast_sigmoid_f32(inject_opt[i] / H);
                }
            }
            for (int i = 0; i < R; ++i) s_z[i] = silu(s_z[i] / H);
            const bool can_fuse_up =
                use_fast_sdot && cpu_features().dotprod &&
#ifdef DEARQWEN_VULKAN
                !(!gpu_failed && gpu_rt && vk_mats.count(p + "input_mix_weight_up")) &&
#else
                !(!gpu_failed && projections.count(p + "input_mix_weight_up")) &&
#endif
                !graphs.count(p + "input_mix_weight_up") &&
                m_up.bits != 0 && m_up.banks == 1 && m_up.cols == R &&
                (R % 64 == 0) && m_up.rows == HD && (D % 4 == 0);
            if (can_fuse_up) {
                quantize_input(s_z.data(), R, qv_hc_up, m_up.bits == 2);
                const int nblk = D / 4;
                const int grain = std::max(1, (nblk + pool.threads() - 1) / pool.threads());
                pool.parallel_for(nblk, [&](int jb, int je) {
                    const int j0 = jb * 4, j1 = je * 4;
                    std::fill_n(out_v + j0, j1 - j0, 0.f);
                    for (int h_idx = 0; h_idx < H; ++h_idx) {
                        const size_t row_base = size_t(h_idx) * size_t(D);
                        const float* u_hp = s_u.data() + row_base;
                        for (int j = j0; j < j1; j += 4) {
                            float g4[4];
                            m_up.product_sdot_4rows(row_base + size_t(j), qv_hc_up, g4);
                            for (int k = 0; k < 4; ++k) {
                                out_v[j + k] += fast_sigmoid_f32(g4[k]) * u_hp[j + k] * inv_h;
                            }
                        }
                    }
                }, grain);
                return;
            }
            mv_into(p + "input_mix_weight_up", s_z.data(), s_gate.data(), HD);
        }
        std::fill_n(out_v, D, 0.f);
        for (int h_idx = 0; h_idx < H; ++h_idx) {
            sigmoid_add_mul(out_v, s_gate.data() + h_idx * D, s_u.data() + h_idx * D, inv_h, D);
        }
    }

    void combine(float* h, const float* v, const float* inject) const {
        for (int h_idx = 0; h_idx < H; ++h_idx) {
            axpy_f32(h + h_idx * D, inject[h_idx], v, D);
        }
    }

    void conv_inplace(const S& p, V& history, float* x, int n, int dilation) {
        const auto& w = vec_ref(p + "conv1d", 4 * n);
        if (history.empty()) history.assign(size_t(n) * 3 * dilation, 0.f);
        const float* h0 = history.data();
        const float* h1 = history.data() + size_t(n) * dilation;
        const float* h2 = history.data() + size_t(n) * 2 * dilation;
        // Shift history after reading into local output via reusable temp buffer.
        if (s_conv_tmp.size() < size_t(n)) s_conv_tmp.resize(size_t(n));
        for (int j = 0; j < n; ++j) {
            s_conv_tmp[j] = w[4 * j + 3] * x[j] + h0[j] * w[4 * j + 0] +
                            h1[j] * w[4 * j + 1] + h2[j] * w[4 * j + 2];
        }
        fast_silu_inplace(s_conv_tmp.data(), n);
        size_t shift = history.size() - size_t(n);
        if (shift > 0) std::memmove(history.data(), history.data() + n, shift * sizeof(float));
        std::memcpy(history.data() + shift, x, size_t(n) * sizeof(float));
        std::memcpy(x, s_conv_tmp.data(), size_t(n) * sizeof(float));
    }

    void ple(const S& p, float* h, const uint64_t* ids) {
        if (!ids || table.empty()) return;
        const int part = D / 16;
#if defined(__linux__)
        // Issue concurrent UFS readahead for all missed PLE rows before serial fetches.
        for (int i = 0; i < 16; ++i) {
            if (ple_cache.map.find(ids[i]) == ple_cache.map.end()) {
                PleCache::advise_row(ids[i], table);
            }
        }
#endif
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
        auto tp = prof_now();
        // Hybrid async overlap: launch in_proj_qkv + in_proj_z on GPU while CPU runs in_proj_a + in_proj_b!
        bool pq_x = false;
        auto ensure_pq_delta = [&](bool need_all) {
            if (pq_x || !use_fast_sdot || !cpu_features().dotprod || (D % 64 != 0)) return;
            const auto& ma = get(p + "in_proj_a");
            const auto& mb = get(p + "in_proj_b");
            if (!ma.bits && !mb.bits && !need_all) return;
            bool need_q2 = (ma.bits == 2 || mb.bits == 2);
            if (need_all) {
                need_q2 = need_q2 || (get(p + "in_proj_qkv").bits == 2) || (get(p + "in_proj_z").bits == 2);
            }
            quantize_input(x, D, qv_scratch, need_q2);
            pq_x = true;
        };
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
        bool qkv_z_done = false;
        ensure_pq_delta(!gpu_launched);
        if (pq_x && can_fuse_cpu_sdot(p + "in_proj_a", qv_scratch) &&
            can_fuse_cpu_sdot(p + "in_proj_b", qv_scratch)) {
            if (!gpu_launched && can_fuse_cpu_sdot(p + "in_proj_qkv", qv_scratch) &&
                can_fuse_cpu_sdot(p + "in_proj_z", qv_scratch)) {
                const Matrix* ms[4] = {
                    &get(p + "in_proj_qkv"), &get(p + "in_proj_z"),
                    &get(p + "in_proj_a"), &get(p + "in_proj_b")
                };
                float* ys[4] = {s_qkv.data(), s_za.data(), s_a.data(), s_b.data()};
                run_multi_sdot_prequant(qv_scratch, ms, ys, 4, &pool);
                qkv_z_done = true;
            } else {
                const Matrix* ms[2] = {&get(p + "in_proj_a"), &get(p + "in_proj_b")};
                float* ys[2] = {s_a.data(), s_b.data()};
                run_multi_sdot_prequant(qv_scratch, ms, ys, 2, &pool);
            }
        } else if (pq_x) {
            mv_prequant_into(p + "in_proj_a", x, qv_scratch, s_a.data(), 2 * N);
            mv_prequant_into(p + "in_proj_b", x, qv_scratch, s_b.data(), 2 * N);
        } else {
            mv_into(p + "in_proj_a", x, s_a.data(), 2 * N);
            mv_into(p + "in_proj_b", x, s_b.data(), 2 * N);
        }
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
        } else if (!qkv_z_done) {
            if (pq_x) {
                mv_prequant_into(p + "in_proj_qkv", x, qv_scratch, s_qkv.data(), 4 * D);
                mv_prequant_into(p + "in_proj_z", x, qv_scratch, s_za.data(), 2 * D);
            } else {
                mv_into(p + "in_proj_qkv", x, s_qkv.data(), 4 * D);
                mv_into(p + "in_proj_z", x, s_za.data(), 2 * D);
            }
        }
#else
        ensure_pq_delta(true);
        if (pq_x && can_fuse_cpu_sdot(p + "in_proj_qkv", qv_scratch) &&
            can_fuse_cpu_sdot(p + "in_proj_z", qv_scratch) &&
            can_fuse_cpu_sdot(p + "in_proj_a", qv_scratch) &&
            can_fuse_cpu_sdot(p + "in_proj_b", qv_scratch)) {
            const Matrix* ms[4] = {
                &get(p + "in_proj_qkv"), &get(p + "in_proj_z"),
                &get(p + "in_proj_a"), &get(p + "in_proj_b")
            };
            float* ys[4] = {s_qkv.data(), s_za.data(), s_a.data(), s_b.data()};
            run_multi_sdot_prequant(qv_scratch, ms, ys, 4, &pool);
        } else if (pq_x) {
            mv_prequant_into(p + "in_proj_qkv", x, qv_scratch, s_qkv.data(), 4 * D);
            mv_prequant_into(p + "in_proj_z", x, qv_scratch, s_za.data(), 2 * D);
            mv_prequant_into(p + "in_proj_a", x, qv_scratch, s_a.data(), 2 * N);
            mv_prequant_into(p + "in_proj_b", x, qv_scratch, s_b.data(), 2 * N);
        } else {
            mv_into(p + "in_proj_qkv", x, s_qkv.data(), 4 * D);
            mv_into(p + "in_proj_z", x, s_za.data(), 2 * D);
            mv_into(p + "in_proj_a", x, s_a.data(), 2 * N);
            mv_into(p + "in_proj_b", x, s_b.data(), 2 * N);
        }
#endif
        prof_add(prof.delta_proj, tp);
        auto tr = prof_now();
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
                fast_sigmoid_mul_inplace(out, zp, E);
            }
        }, std::max(1, (2 * N) / pool.threads()));
        prof_add(prof.delta_rec, tr);
        auto to = prof_now();
        mv_into(p + "out_proj", s_y.data(), out_d, D);
        prof_add(prof.delta_proj, to);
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

    void attention_from_qkv(const S& p, State& s, const float* x, float* q, float* k, float* v,
                            int cur_pos, float* out_d, const float* precomputed_idx_proj = nullptr,
                            const QuantizedVec* prequant_x = nullptr) {
        auto tc = prof_now();
        const auto& qw = vec_ref(p + "q_norm", B);
        const auto& kw = vec_ref(p + "k_norm", B);
        for (int h = 0; h < F; ++h) rotateHead(k + h * B, kw, cur_pos);
        s.kv.append(k, v);

        S ip = p + "indexer.";
        bool use_qsa = (context > 2048 && has_tensor(ip + "index_qk_proj"));
        const float* idx_proj_ptr = nullptr;
        const float* idx_qw = nullptr;
        const float* idx_kw = nullptr;
        if (use_qsa) {
            if (precomputed_idx_proj) {
                idx_proj_ptr = precomputed_idx_proj;
            } else {
                if (prequant_x) {
                    mv_prequant_into(ip + "index_qk_proj", x, *prequant_x, s_idx_proj.data(), 5 * QsaState::WIDTH);
                } else {
                    mv_into(ip + "index_qk_proj", x, s_idx_proj.data(), 5 * QsaState::WIDTH);
                }
                idx_proj_ptr = s_idx_proj.data();
            }
            idx_qw = vec_ref(ip + "q_layernorm", QsaState::WIDTH).data();
            idx_kw = vec_ref(ip + "k_layernorm", QsaState::WIDTH).data();
        }
        int nidx = qsa_select_keys(s.qsa, idx_proj_ptr, idx_qw, idx_kw, offset,
                                   rope_cos.data(), rope_sin.data(), rot, cur_pos, context, pool);

        for (int h = 0; h < A; ++h) rotateHead(q + h * 2 * B, qw, cur_pos);
        const float inv_sqrt_b = 1.f / std::sqrt(float(B));
        gqa_tiled_attention(q, s.kv, s.qsa.indices.data(), nidx, A, F, B, s_attn_y.data(), pool, inv_sqrt_b);
        prof_add(prof.attn_core, tc);
        auto to = prof_now();
        mv_into(p + "o_proj", s_attn_y.data(), out_d, D);
        prof_add(prof.attn_proj, to);
    }

    void attention(const S& p, State& s, const float* x, float* out_d) {
        auto tp = prof_now();
        const float* idx_proj_ptr = nullptr;
        const QuantizedVec* pq_ptr = nullptr;
        auto run_cpu_qkv = [&]() {
            if (use_fast_sdot && cpu_features().dotprod && (D % 64 == 0)) {
                bool use_qsa = (context > 2048 && has_tensor(p + "indexer.index_qk_proj"));
                bool need_q2 = (get(p + "q_proj").bits == 2) ||
                               (get(p + "k_proj").bits == 2) ||
                               (get(p + "v_proj").bits == 2);
                if (use_qsa) {
                    need_q2 = need_q2 || (get(p + "indexer.index_qk_proj").bits == 2);
                }
                quantize_input(x, D, qv_scratch, need_q2);
                pq_ptr = &qv_scratch;
                if (can_fuse_cpu_sdot(p + "q_proj", qv_scratch) &&
                    can_fuse_cpu_sdot(p + "k_proj", qv_scratch) &&
                    can_fuse_cpu_sdot(p + "v_proj", qv_scratch)) {
                    const Matrix* ms[4] = {&get(p + "q_proj"), &get(p + "k_proj"), &get(p + "v_proj"), nullptr};
                    float* ys[4] = {s_attn_q.data(), s_attn_k.data(), s_attn_v.data(), nullptr};
                    int nm = 3;
                    if (use_qsa && can_fuse_cpu_sdot(p + "indexer.index_qk_proj", qv_scratch)) {
                        ms[3] = &get(p + "indexer.index_qk_proj");
                        ys[3] = s_idx_proj.data();
                        nm = 4;
                        idx_proj_ptr = s_idx_proj.data();
                    }
                    run_multi_sdot_prequant(qv_scratch, ms, ys, nm, &pool);
                } else {
                    mv_prequant_into(p + "q_proj", x, qv_scratch, s_attn_q.data(), 2 * A * B);
                    mv_prequant_into(p + "k_proj", x, qv_scratch, s_attn_k.data(), F * B);
                    mv_prequant_into(p + "v_proj", x, qv_scratch, s_attn_v.data(), F * B);
                }
            } else {
                mv_into(p + "q_proj", x, s_attn_q.data(), 2 * A * B);
                mv_into(p + "k_proj", x, s_attn_k.data(), F * B);
                mv_into(p + "v_proj", x, s_attn_v.data(), F * B);
            }
        };
#ifdef DEARQWEN_VULKAN
        bool batched = false;
        if (!gpu_failed && gpu_rt) {
            auto iq = vk_mats.find(p + "q_proj");
            auto ik = vk_mats.find(p + "k_proj");
            auto iv = vk_mats.find(p + "v_proj");
            if (iq != vk_mats.end() && ik != vk_mats.end() && iv != vk_mats.end()) {
                try {
                    bool use_qsa = (context > 2048 && has_tensor(p + "indexer.index_qk_proj"));
                    auto iidx = use_qsa ? vk_mats.find(p + "indexer.index_qk_proj") : vk_mats.end();
                    if (use_qsa && iidx != vk_mats.end()) {
                        auto batch = gpu_rt->submit_multi_matvec(x, D, {
                            {&iq->second, s_attn_q.data()},
                            {&ik->second, s_attn_k.data()},
                            {&iv->second, s_attn_v.data()},
                            {&iidx->second, s_idx_proj.data()},
                        });
                        gpu_rt->wait_batch(batch);
                        idx_proj_ptr = s_idx_proj.data();
                    } else {
                        auto batch = gpu_rt->submit_multi_matvec(x, D, {
                            {&iq->second, s_attn_q.data()},
                            {&ik->second, s_attn_k.data()},
                            {&iv->second, s_attn_v.data()},
                        });
                        gpu_rt->wait_batch(batch);
                    }
                    batched = true;
                } catch (const exception& e) {
                    fprintf(stderr, "Vulkan attn batch: %s, disabling GPU\n", e.what());
                    gpu_failed = true;
                    vk_mats.clear();
                }
            }
        }
        if (!batched) run_cpu_qkv();
#else
        run_cpu_qkv();
#endif
        prof_add(prof.attn_proj, tp);
        attention_from_qkv(p, s, x, s_attn_q.data(), s_attn_k.data(), s_attn_v.data(), pos, out_d, idx_proj_ptr, pq_ptr);
    }

    void expert_cpu(const S& p, const float* x, float* out, int index, bool reuse_qv) {
        const auto& gm = get(p + "gate_proj");
        const auto& um = get(p + "up_proj");
        const auto& dm = get(p + "down_proj");
        int width = gm.rows;
        s_exp_g.resize(width);
        s_exp_u.resize(width);
        if (use_fast_sdot && gm.bits && cpu_features().dotprod) {
            if (!reuse_qv) quantize_input(x, D, qv_scratch, gm.bits == 2 || um.bits == 2);
            gm.run_sdot_prequant_into(qv_scratch, s_exp_g.data(), index, &pool);
            um.run_sdot_prequant_into(qv_scratch, s_exp_u.data(), index, &pool);
            for (int i = 0; i < width; ++i) s_exp_g[i] = silu(s_exp_g[i]) * s_exp_u[i];
            dm.run_sdot_into(s_exp_g.data(), out, index, &pool, qv_scratch_down, false);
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
            auto ts = prof_now();
            expert_cpu(p, x, out_d, 0, false);
            prof_add(prof.moe_routed, ts);
            return;
        }
        auto trtr = prof_now();
        const auto& eg = get(p + "switch_mlp.gate_proj");
        const auto& eu = get(p + "switch_mlp.up_proj");
        const auto& ed = get(p + "switch_mlp.down_proj");
        const auto& mgate = get(p + "gate");
        const auto& mshgate = get(p + "shared_expert_gate");
        const auto& mshg = get(p + "shared_expert.gate_proj");
        const auto& mshu = get(p + "shared_expert.up_proj");
        const auto& mshd = get(p + "shared_expert.down_proj");
        // Pre-quantize x ONCE for gate, shared_expert_gate, shared_expert.{gate,up}, and all K routed experts!
        bool pq_x = false;
        if (use_fast_sdot && cpu_features().dotprod && (D % 64 == 0)) {
            bool need_q2 = (eg.bits == 2 || eu.bits == 2 || mgate.bits == 2 || mshgate.bits == 2 ||
                            mshg.bits == 2 || mshu.bits == 2);
            quantize_input(x, D, qv_scratch, need_q2);
            pq_x = true;
        }
        int total = mgate.rows;
        check(K <= total, "router width");
        s_router.resize(total);
        if (pq_x) mv_prequant_into(p + "gate", x, qv_scratch, s_router.data(), total);
        else mv_into(p + "gate", x, s_router.data(), total);
        check(all_of(s_router.begin(), s_router.end(), [](float t) { return std::isfinite(t); }),
              "router NaN");
        s_order.resize(total);
        iota(s_order.begin(), s_order.end(), 0);
        partial_sort(s_order.begin(), s_order.begin() + K, s_order.end(),
                     [&](int i, int j) { return s_router[i] > s_router[j]; });
        s_weights.resize(K);
        for (int i = 0; i < K; ++i) s_weights[i] = s_router[s_order[i]];
        softmax_inplace(s_weights.data(), K);

        float sh_gate_val = 0.f;
        if (pq_x) mv_prequant_into(p + "shared_expert_gate", x, qv_scratch, &sh_gate_val, 1);
        else mv_into(p + "shared_expert_gate", x, &sh_gate_val, 1);
        float sh_gate = sigmoid(sh_gate_val);
        prof_add(prof.moe_router, trtr);

#if defined(__linux__)
        // Kick off async UFS readahead for the selected Q2 experts (weights, scales, and biases).
        for (int i = 0; i < K; ++i) {
            int eidx = s_order[i];
#ifdef DEARQWEN_VULKAN
            if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
                uint64_t key = (uint64_t(layer_idx) << 32) | uint64_t(eidx);
                if (gpu_rt->expert_cache_contains(key)) continue;
            }
#endif
            advise_matrix_bank(eg, size_t(eidx));
            advise_matrix_bank(eu, size_t(eidx));
            advise_matrix_bank(ed, size_t(eidx));
        }
#endif

        auto tsh = prof_now();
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
        bool any_gpu_exp_hit = false;
#ifdef DEARQWEN_VULKAN
        if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
            for (int i = 0; i < K; ++i) {
                uint64_t key = (uint64_t(layer_idx) << 32) | uint64_t(s_order[i]);
                if (gpu_rt->expert_cache_contains(key)) {
                    any_gpu_exp_hit = true;
                    break;
                }
            }
        }
#endif
        const int ew = eg.rows;
        bool all_banks_ok = (K > 0 && mshg.banks == 1 && mshu.banks == 1 && mshd.banks == 1);
        if (all_banks_ok) {
            for (int i = 0; i < K; ++i) {
                int eidx = s_order[i];
                if (eidx < 0 || eidx >= int(eg.banks) || eidx >= int(eu.banks) || eidx >= int(ed.banks)) {
                    all_banks_ok = false;
                    break;
                }
            }
        }
        const bool can_fused_2wave =
            moe_2wave && !sh_async && !any_gpu_exp_hit && all_banks_ok && pool.threads() > 1 && pq_x &&
            use_fast_sdot && cpu_features().dotprod &&
            !graphs.count(p + "shared_expert.gate_proj") &&
            !graphs.count(p + "shared_expert.up_proj") &&
            !graphs.count(p + "shared_expert.down_proj") &&
            eg.bits && eu.bits && ed.bits &&
            mshg.bits && mshu.bits && mshd.bits &&
            eu.rows == ew && mshg.rows == ew && mshu.rows == ew &&
            ed.rows == D && mshd.rows == D &&
            eg.cols == D && eu.cols == D && mshg.cols == D && mshu.cols == D &&
            ed.cols == ew && mshd.cols == ew &&
            (ew % 64 == 0) &&
            qv_scratch.cols == D &&
            ((eg.bits != 2 && eu.bits != 2 && mshg.bits != 2 && mshu.bits != 2) || qv_scratch.has_q2);
        if (can_fused_2wave) {
            const int n_slots = 1 + K;
            if (s_moe_g.size() < size_t(n_slots) * size_t(ew)) s_moe_g.resize(size_t(n_slots) * size_t(ew));
            if (s_moe_u.size() < size_t(n_slots) * size_t(ew)) s_moe_u.resize(size_t(n_slots) * size_t(ew));
            if (s_exp_outs.size() < size_t(n_slots) * size_t(D)) s_exp_outs.resize(size_t(n_slots) * size_t(D));
            if (s_moe_qv.size() < size_t(n_slots)) s_moe_qv.resize(size_t(n_slots));

            const int e_splits = (ew >= 8) ? 2 : 1;
            const int e_mid = (ew >= 8) ? ((ew / 2) & ~3) : ew;
            const int n_tasks_1 = n_slots * e_splits;
            pool.parallel_for(n_tasks_1, [&](int tb, int te) {
                for (int t = tb; t < te; ++t) {
                    const int s = (e_splits == 2) ? (t >> 1) : t;
                    const int half = (e_splits == 2) ? (t & 1) : 0;
                    const int r0 = half ? e_mid : 0;
                    const int r1 = half ? ew : e_mid;
                    const Matrix& gm = (s == 0) ? mshg : eg;
                    const Matrix& um = (s == 0) ? mshu : eu;
                    const size_t bank = (s == 0) ? 0 : size_t(s_order[s - 1]);
                    float* g_ptr = s_moe_g.data() + size_t(s) * size_t(ew);
                    float* u_ptr = s_moe_u.data() + size_t(s) * size_t(ew);
                    gm.run_sdot_range(qv_scratch, g_ptr, bank, r0, r1);
                    um.run_sdot_range(qv_scratch, u_ptr, bank, r0, r1);
                    fast_silu_mul_inplace(g_ptr + r0, u_ptr + r0, r1 - r0);
                }
            }, 1);

            pool.parallel_for(n_slots, [&](int sb, int se) {
                for (int s = sb; s < se; ++s) {
                    const bool slot_q2 = (s == 0) ? (mshd.bits == 2) : (ed.bits == 2);
                    quantize_input(s_moe_g.data() + size_t(s) * size_t(ew), ew, s_moe_qv[s], slot_q2);
                }
            }, 1);

            const int d_splits = (D >= 8) ? 2 : 1;
            const int d_mid = (D >= 8) ? ((D / 2) & ~3) : D;
            const int n_tasks_2 = n_slots * d_splits;
            pool.parallel_for(n_tasks_2, [&](int tb, int te) {
                for (int t = tb; t < te; ++t) {
                    const int s = (d_splits == 2) ? (t >> 1) : t;
                    const int half = (d_splits == 2) ? (t & 1) : 0;
                    const int r0 = half ? d_mid : 0;
                    const int r1 = half ? D : d_mid;
                    const Matrix& dm = (s == 0) ? mshd : ed;
                    const size_t bank = (s == 0) ? 0 : size_t(s_order[s - 1]);
                    float* y_ptr = s_exp_outs.data() + size_t(s) * size_t(D);
                    dm.run_sdot_range(s_moe_qv[s], y_ptr, bank, r0, r1);
                }
            }, 1);

            std::fill_n(out_d, D, 0.f);
            axpy_f32(out_d, sh_gate, s_exp_outs.data(), D);
            for (int i = 0; i < K; ++i) {
                axpy_f32(out_d, s_weights[i], s_exp_outs.data() + size_t(1 + i) * size_t(D), D);
            }
#ifdef DEARQWEN_VULKAN
            if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
                for (int i = 0; i < K; ++i) {
                    if (gpu_failed) break;
                    int eidx = s_order[i];
                    uint64_t key = (uint64_t(layer_idx) << 32) | uint64_t(eidx);
                    if (!gpu_rt->expert_cache_contains(key)) {
                        try {
                            gpu_rt->expert_cache_get(key, eg, eu, ed, eidx, false);
                        } catch (const exception& e) {
                            fprintf(stderr, "Vulkan expert admit: %s, disabling GPU\n", e.what());
                            if (gpu_rt) gpu_rt->safe_reset_on_error();
                            gpu_failed = true;
                            vk_mats.clear();
                            gpu_offload_count = 0;
                            gpu_offload_bytes = 0;
                            break;
                        }
                    }
                }
            }
#endif
            prof_add(prof.moe_routed, tsh);
            return;
        }
        if (!sh_async) {
            expert_cpu(p + "shared_expert.", x, s_sh_out.data(), 0, pq_x);
        }
        prof_add(prof.moe_shared, tsh);

        auto trtd = prof_now();
        // Accumulate routed Q2 experts (parallel-across-experts on CPU: 1 barrier per layer, L1-hot intermediates!).
        std::fill_n(out_d, D, 0.f);
        auto run_cpu_experts = [&](const int* exp_ids, const float* exp_ws, int n_cpu) {
            if (n_cpu <= 0) return;
            if (n_cpu == 1 || pool.threads() <= 1) {
                for (int i = 0; i < n_cpu; ++i) {
                    expert_cpu(p + "switch_mlp.", x, s_exp_y.data(), exp_ids[i], pq_x);
                    axpy_f32(out_d, exp_ws[i], s_exp_y.data(), D);
                }
                return;
            }
            const int ew = eg.rows;
            const bool use_sdot_exp = (pq_x && use_fast_sdot && eg.bits && eu.bits && ed.bits &&
                                       cpu_features().dotprod && qv_scratch.cols == D &&
                                       (eg.bits != 2 || qv_scratch.has_q2) &&
                                       (eu.bits != 2 || qv_scratch.has_q2));
            if (s_exp_outs.size() < size_t(n_cpu) * D) s_exp_outs.resize(size_t(n_cpu) * D);
            pool.parallel_for(n_cpu, [&](int ib, int ie) {
                thread_local V tl_g, tl_u;
                thread_local QuantizedVec tl_qv_down;
                if (int(tl_g.size()) < ew) tl_g.resize(ew);
                if (int(tl_u.size()) < ew) tl_u.resize(ew);
                for (int i = ib; i < ie; ++i) {
                    int eidx = exp_ids[i];
                    float* dst = s_exp_outs.data() + size_t(i) * D;
                    if (use_sdot_exp) {
                        eg.run_sdot_prequant_into(qv_scratch, tl_g.data(), eidx, nullptr);
                        eu.run_sdot_prequant_into(qv_scratch, tl_u.data(), eidx, nullptr);
                        fast_silu_mul_inplace(tl_g.data(), tl_u.data(), ew);
                        ed.run_sdot_into(tl_g.data(), dst, eidx, nullptr, tl_qv_down, false);
                    } else {
                        eg.run_into(x, tl_g.data(), eidx, nullptr);
                        eu.run_into(x, tl_u.data(), eidx, nullptr);
                        fast_silu_mul_inplace(tl_g.data(), tl_u.data(), ew);
                        ed.run_into(tl_g.data(), dst, eidx, nullptr);
                    }
                }
            }, 1);
            // Deterministic sequential reduction across experts.
            for (int i = 0; i < n_cpu; ++i) {
                axpy_f32(out_d, exp_ws[i], s_exp_outs.data() + size_t(i) * D, D);
            }
        };
#ifdef DEARQWEN_VULKAN
        auto disable_gpu = [&](const char* where, const exception& e) {
            fprintf(stderr, "Vulkan %s: %s, disabling GPU\n", where, e.what());
            if (gpu_rt) gpu_rt->safe_reset_on_error();
            gpu_failed = true;
            vk_mats.clear();
            gpu_offload_count = 0;
            gpu_offload_bytes = 0;
        };
        // Partition routed experts into GPU cache hits vs CPU misses.
        s_cpu_exp.clear();
        s_cpu_w.clear();
        for (int i = 0; i < K; ++i) {
            int eidx = s_order[i];
            if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
                uint64_t key = (uint64_t(layer_idx) << 32) | uint64_t(eidx);
                if (gpu_rt->expert_cache_contains(key)) {
                    if (sh_async) {
                        sh_async = false;
                        try {
                            gpu_rt->wait_batch(sh_batch);
                        } catch (const exception& e) {
                            disable_gpu("shared wait", e);
                            expert_cpu(p + "shared_expert.", x, s_sh_out.data(), 0, pq_x);
                        }
                    }
                    if (!gpu_failed) {
                        try {
                            auto* slot = gpu_rt->expert_cache_get(key, eg, eu, ed, eidx, false);
                            if (slot) {
                                auto b = gpu_rt->submit_expert_async(slot->gate, slot->up, slot->down,
                                                                     x, D, s_exp_y.data());
                                gpu_rt->wait_batch(b);
                                float w = s_weights[i];
                                for (int j = 0; j < D; ++j) out_d[j] += w * s_exp_y[j];
                                continue;
                            }
                        } catch (const exception& e) {
                            disable_gpu("routed expert", e);
                        }
                    }
                }
            }
            s_cpu_exp.push_back(eidx);
            s_cpu_w.push_back(s_weights[i]);
        }
        run_cpu_experts(s_cpu_exp.data(), s_cpu_w.data(), int(s_cpu_exp.size()));
        // 2-hit admission: record access / admit misses after CPU computed them.
        if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
            for (int eidx : s_cpu_exp) {
                if (gpu_failed) break;
                uint64_t key = (uint64_t(layer_idx) << 32) | uint64_t(eidx);
                if (!gpu_rt->expert_cache_contains(key)) {
                    if (sh_async) {
                        sh_async = false;
                        try {
                            gpu_rt->wait_batch(sh_batch);
                        } catch (const exception& e) {
                            disable_gpu("shared wait", e);
                            expert_cpu(p + "shared_expert.", x, s_sh_out.data(), 0, pq_x);
                            break;
                        }
                    }
                    try {
                        gpu_rt->expert_cache_get(key, eg, eu, ed, eidx, false);
                    } catch (const exception& e) {
                        disable_gpu("expert admit", e);
                        break;
                    }
                }
            }
        }
        if (sh_async) {
            try {
                gpu_rt->wait_batch(sh_batch);
            } catch (const exception& e) {
                disable_gpu("shared wait", e);
                expert_cpu(p + "shared_expert.", x, s_sh_out.data(), 0, pq_x);
            }
        }
#else
        run_cpu_experts(s_order.data(), s_weights.data(), K);
#endif
        axpy_f32(out_d, sh_gate, s_sh_out.data(), D);
        prof_add(prof.moe_routed, trtd);
    }

    int step_ex(int id, const uint64_t* ids, bool predict, const SampleParams& sp) {
        auto t0 = chrono::steady_clock::now();
        if (profile_enabled) prof.reset();
        auto& emb = get("embed_tokens");
        check(pos < context && id >= 0 && id < emb.rows && emb.cols == D, "token / context overflow");
        auto te = prof_now();
        emb.unpack(id, s_h.data());
        for (int j = 1; j < H; ++j) std::memcpy(s_h.data() + j * D, s_h.data(), size_t(D) * sizeof(float));
        prof_add(prof.embed, te);
        for (int i = 0; i < L; ++i) {
            S p = "layers." + to_string(i) + ".";
            if (layer_has_ple[i]) {
                auto tp = prof_now();
                ple(p + "ple.", s_h.data(), ids);
                prof_add(prof.ple, tp);
            }
            {
                auto th = prof_now();
                mix_into(p + "attn_hyper_connection.", s_h.data(), s_x.data(), s_inject.data());
                prof_add(prof.hc_mix, th);
            }
            if (layer_is_full_attn[i]) attention(p + "self_attn.", state[i], s_x.data(), s_out.data());
            else delta(p + "linear_attn.", state[i], s_x.data(), s_out.data());
            combine(s_h.data(), s_out.data(), s_inject.data());
            {
                auto th = prof_now();
                mix_into(p + "mlp_hyper_connection.", s_h.data(), s_x.data(), s_inject.data());
                prof_add(prof.hc_mix, th);
            }
            moe(i, p + "mlp.", s_x.data(), s_out.data());
            combine(s_h.data(), s_out.data(), s_inject.data());
        }
        ++pos;
        maybe_check_mem_pressure(1);
        if (!predict) return 0;
        {
            auto th = prof_now();
            mix_into("hyper_connection_mixer.", s_h.data(), s_x.data(), nullptr);
            prof_add(prof.hc_mix, th);
        }
        s_logits.resize(emb.rows);
        auto tlm = prof_now();
        mv_into("lm_head", s_x.data(), s_logits.data(), emb.rows);
        prof_add(prof.lm_head, tlm);
        check(all_of(s_logits.begin(), s_logits.end(), [](float t) { return std::isfinite(t); }),
              "invalid logits");
        int tok = sample_from_logits(s_logits, sp, rng_state);
        double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) last_decode_tps = 1.0 / sec;
        if (profile_enabled) prof.print("step", 1, sec * 1000.0);
        return tok;
    }

    // Batched prefill: processes chunks of tokens with GEMM projections and expert-grouped MoE.
    int prefill_ex(const int* tokens, const uint64_t* ple_ids_16xN, int n, bool predict_last,
                   const SampleParams& sp) {
        if (n <= 0) return 0;
        if (n == 1) return step_ex(tokens[0], ple_ids_16xN, predict_last, sp);
        auto t0 = chrono::steady_clock::now();
        if (profile_enabled) prof.reset();
        auto& emb = get("embed_tokens");
        check(pos + n <= context, "context overflow in prefill");
        const int HD = H * D;
        const int chunk_max = std::clamp(prefillChunk, 1, 64);

        int last_tok = 0;
        for (int off = 0; off < n; off += chunk_max) {
            int M = std::min(chunk_max, n - off);
            bool is_final_chunk = (off + M == n);
            pf.ensure(M, D, HD, H, R, A, F, B, N);
            V& H_buf = pf.H_buf;
            V& X_buf = pf.X_buf;
            V& Out_buf = pf.Out_buf;
            V& Inj_buf = pf.Inj_buf;

            auto te = prof_now();
            for (int t = 0; t < M; ++t) {
                int id = tokens[off + t];
                check(id >= 0 && id < emb.rows, "token overflow in prefill");
                float* hp = H_buf.data() + size_t(t) * HD;
                emb.unpack(id, hp);
                for (int j = 1; j < H; ++j) std::memcpy(hp + j * D, hp, size_t(D) * sizeof(float));
            }
            prof_add(prof.embed, te);

            int base_pos = pos;
            for (int i = 0; i < L; ++i) {
                S p = "layers." + to_string(i) + ".";
                if (layer_has_ple[i] && ple_ids_16xN) {
                    auto tp = prof_now();
                    for (int t = 0; t < M; ++t) {
                        ple(p + "ple.", H_buf.data() + size_t(t) * HD,
                            ple_ids_16xN + size_t(off + t) * 16);
                    }
                    prof_add(prof.ple, tp);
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
                    V& U = pf.U;
                    std::memcpy(U.data(), h_in.data(), size_t(M) * HD * sizeof(float));
                    for (int t = 0; t < M; ++t) {
                        norm_inplace(U.data() + size_t(t) * HD, HD, hpfx + "hc_norm", D);
                    }
                    int rank = get(hpfx + "input_mix_weight_down").rows;
                    check(rank == R || (inj_out && rank == R + H), "HC rank");
                    V& Z_all = pf.Z_all;
                    if (Z_all.size() < size_t(M) * rank) Z_all.resize(size_t(M) * rank);
                    gemm_into(hpfx + "input_mix_weight_down", U.data(), M, Z_all.data(), rank);
                    V& Inj_raw = pf.Inj_raw;
                    if (inj_out && rank == R) {
                        if (Inj_raw.size() < size_t(M) * H) Inj_raw.resize(size_t(M) * H);
                        gemm_into(hpfx + "block_inject_weight", U.data(), M, Inj_raw.data(), H);
                    }
                    V& Z_r = pf.Z_r;
                    for (int t = 0; t < M; ++t) {
                        if (inj_out) {
                            for (int h_i = 0; h_i < H; ++h_i) {
                                float raw = (rank == R) ? Inj_raw[t * H + h_i] : Z_all[t * rank + R + h_i];
                                (*inj_out)[t * H + h_i] = 2.f * sigmoid(raw / H);
                            }
                        }
                        for (int r = 0; r < R; ++r) Z_r[t * R + r] = silu(Z_all[t * rank + r] / H);
                    }
                    V& G_all = pf.G_all;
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

                {
                    auto th = prof_now();
                    mix_batch(p + "attn_hyper_connection.", H_buf, X_buf, &Inj_buf);
                    prof_add(prof.hc_mix, th);
                }

                if (layer_is_full_attn[i]) {
                    S ap = p + "self_attn.";
                    S ip = ap + "indexer.";
                    bool use_qsa = (context > 2048 && has_tensor(ip + "index_qk_proj"));
                    V& Q = pf.Q;
                    V& Kbuf = pf.Kbuf;
                    V& Vbuf = pf.Vbuf;
                    auto tap = prof_now();
                    gemm_into(ap + "q_proj", X_buf.data(), M, Q.data(), 2 * A * B);
                    gemm_into(ap + "k_proj", X_buf.data(), M, Kbuf.data(), F * B);
                    gemm_into(ap + "v_proj", X_buf.data(), M, Vbuf.data(), F * B);
                    const float* idx_qw = nullptr;
                    const float* idx_kw = nullptr;
                    if (use_qsa) {
                        gemm_into(ip + "index_qk_proj", X_buf.data(), M, pf.idx_proj.data(), 5 * QsaState::WIDTH);
                        idx_qw = vec_ref(ip + "q_layernorm", QsaState::WIDTH).data();
                        idx_kw = vec_ref(ip + "k_layernorm", QsaState::WIDTH).data();
                    }
                    prof_add(prof.attn_proj, tap);
                    auto tac = prof_now();
                    const auto& qw = vec_ref(ap + "q_norm", B);
                    const auto& kw = vec_ref(ap + "k_norm", B);
                    V& Y = pf.Y_attn;
                    const float inv_sqrt_b = 1.f / std::sqrt(float(B));
                    for (int t = 0; t < M; ++t) {
                        int cur_pos = base_pos + t;
                        float* qt = Q.data() + size_t(t) * 2 * A * B;
                        float* kt = Kbuf.data() + size_t(t) * F * B;
                        float* vt = Vbuf.data() + size_t(t) * F * B;
                        for (int h = 0; h < F; ++h) rotateHead(kt + h * B, kw, cur_pos);
                        state[i].kv.append(kt, vt);
                        const float* idx_p = use_qsa ? (pf.idx_proj.data() + size_t(t) * 5 * QsaState::WIDTH) : nullptr;
                        int nidx = qsa_select_keys(state[i].qsa, idx_p, idx_qw, idx_kw, offset,
                                                   rope_cos.data(), rope_sin.data(), rot, cur_pos, context, pool);
                        for (int h = 0; h < A; ++h) rotateHead(qt + h * 2 * B, qw, cur_pos);
                        float* yt = Y.data() + size_t(t) * A * B;
                        gqa_tiled_attention(qt, state[i].kv, state[i].qsa.indices.data(), nidx,
                                            A, F, B, yt, pool, inv_sqrt_b);
                    }
                    prof_add(prof.attn_core, tac);
                    auto tao = prof_now();
                    gemm_into(ap + "o_proj", Y.data(), M, Out_buf.data(), D);
                    prof_add(prof.attn_proj, tao);
                } else {
                    S dp = p + "linear_attn.";
                    V& QKV = pf.QKV;
                    V& Z = pf.Z;
                    V& Abuf = pf.Abuf;
                    V& Bbuf = pf.Bbuf;
                    auto tdp = prof_now();
                    gemm_into(dp + "in_proj_qkv", X_buf.data(), M, QKV.data(), 4 * D);
                    gemm_into(dp + "in_proj_z", X_buf.data(), M, Z.data(), 2 * D);
                    gemm_into(dp + "in_proj_a", X_buf.data(), M, Abuf.data(), 2 * N);
                    gemm_into(dp + "in_proj_b", X_buf.data(), M, Bbuf.data(), 2 * N);
                    prof_add(prof.delta_proj, tdp);

                    auto tdr = prof_now();
                    const auto& logA = vec_ref(dp + "A_log", 2 * N);
                    const auto& dt = vec_ref(dp + "dt_bias", 2 * N);
                    const auto& wn = vec_ref(dp + "norm", E);
                    if (state[i].memory.empty()) state[i].memory.assign(size_t(2 * N) * E * E, 0.f);
                    V& Y = pf.Y_delta;
                    std::fill_n(Y.data(), size_t(M) * 2 * D, 0.f);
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
                    prof_add(prof.delta_rec, tdr);
                    auto tdo = prof_now();
                    gemm_into(dp + "out_proj", Y.data(), M, Out_buf.data(), D);
                    prof_add(prof.delta_proj, tdo);
                }
                for (int t = 0; t < M; ++t) {
                    combine(H_buf.data() + size_t(t) * HD, Out_buf.data() + size_t(t) * D,
                            Inj_buf.data() + size_t(t) * H);
                }

                // MLP / MoE batched across chunk M
                {
                    auto th = prof_now();
                    mix_batch(p + "mlp_hyper_connection.", H_buf, X_buf, &Inj_buf);
                    prof_add(prof.hc_mix, th);
                }
                S mp = p + "mlp.";
                if (!layer_is_moe[i]) {
                    auto tm = prof_now();
                    int width = get(mp + "gate_proj").rows;
                    size_t need = size_t(M) * width;
                    if (pf.mlp_G.size() < need) pf.mlp_G.resize(need);
                    if (pf.mlp_U.size() < need) pf.mlp_U.resize(need);
                    gemm_into(mp + "gate_proj", X_buf.data(), M, pf.mlp_G.data(), width);
                    gemm_into(mp + "up_proj", X_buf.data(), M, pf.mlp_U.data(), width);
                    for (size_t k_i = 0; k_i < need; ++k_i) pf.mlp_G[k_i] = silu(pf.mlp_G[k_i]) * pf.mlp_U[k_i];
                    gemm_into(mp + "down_proj", pf.mlp_G.data(), M, Out_buf.data(), D);
                    prof_add(prof.moe_routed, tm);
                } else {
                    auto trtr = prof_now();
                    int total = get(mp + "gate").rows;
                    check(K <= total, "router width");
                    if (pf.Router.size() < size_t(M) * total) pf.Router.resize(size_t(M) * total);
                    if (pf.ShGate.size() < size_t(M)) pf.ShGate.resize(size_t(M));
                    if (pf.ShOut.size() < size_t(M) * D) pf.ShOut.resize(size_t(M) * D);
                    V& Router = pf.Router;
                    V& ShGate = pf.ShGate;
                    V& ShOut = pf.ShOut;
                    gemm_into(mp + "gate", X_buf.data(), M, Router.data(), total);
                    gemm_into(mp + "shared_expert_gate", X_buf.data(), M, ShGate.data(), 1);
                    prof_add(prof.moe_router, trtr);

                    auto tsh = prof_now();
                    // Batched shared_expert
                    int sh_w = get(mp + "shared_expert.gate_proj").rows;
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
                        size_t need = size_t(M) * sh_w;
                        if (pf.sh_G.size() < need) pf.sh_G.resize(need);
                        if (pf.sh_U.size() < need) pf.sh_U.resize(need);
                        gemm_into(mp + "shared_expert.gate_proj", X_buf.data(), M, pf.sh_G.data(), sh_w);
                        gemm_into(mp + "shared_expert.up_proj", X_buf.data(), M, pf.sh_U.data(), sh_w);
                        for (size_t k_i = 0; k_i < need; ++k_i) pf.sh_G[k_i] = silu(pf.sh_G[k_i]) * pf.sh_U[k_i];
                        gemm_into(mp + "shared_expert.down_proj", pf.sh_G.data(), M, ShOut.data(), D);
                    }

                    // Initialize Out_buf with gated shared expert output
                    for (int t = 0; t < M; ++t) {
                        float g = sigmoid(ShGate[t]);
                        const float* sp_t = ShOut.data() + size_t(t) * D;
                        float* op_t = Out_buf.data() + size_t(t) * D;
                        for (int j = 0; j < D; ++j) op_t[j] = g * sp_t[j];
                    }
                    prof_add(prof.moe_shared, tsh);

                    auto trtd = prof_now();
                    // Group routed tokens by expert ID using reusable buckets (zero heap allocs!).
                    if (int(pf.by_expert.size()) < total) pf.by_expert.resize(total);
                    for (int eidx : pf.active_experts) pf.by_expert[eidx].clear();
                    pf.active_experts.clear();
                    s_order.resize(total);
                    s_weights.resize(K);
                    for (int t = 0; t < M; ++t) {
                        float* rptr = Router.data() + size_t(t) * total;
                        check(all_of(rptr, rptr + total, [](float v) { return std::isfinite(v); }),
                              "router NaN");
                        iota(s_order.begin(), s_order.end(), 0);
                        partial_sort(s_order.begin(), s_order.begin() + K, s_order.end(),
                                     [&](int a, int b) { return rptr[a] > rptr[b]; });
                        for (int k_i = 0; k_i < K; ++k_i) s_weights[k_i] = rptr[s_order[k_i]];
                        softmax_inplace(s_weights.data(), K);
                        for (int k_i = 0; k_i < K; ++k_i) {
                            int eidx = s_order[k_i];
                            if (pf.by_expert[eidx].empty()) pf.active_experts.push_back(eidx);
                            pf.by_expert[eidx].emplace_back(t, s_weights[k_i]);
                        }
                    }

                    const auto& eg = get(mp + "switch_mlp.gate_proj");
                    const auto& eu = get(mp + "switch_mlp.up_proj");
                    const auto& ed = get(mp + "switch_mlp.down_proj");
                    int ew = eg.rows;
                    V& ExX = pf.ExX;
                    V& ExG = pf.ExG;
                    V& ExU = pf.ExU;
                    V& ExY = pf.ExY;
                    pf.cpu_experts.clear();
                    pf.cpu_off.clear();
                    size_t total_cpu_tok = 0;
                    for (int eidx : pf.active_experts) {
                        const auto& routes = pf.by_expert[eidx];
                        int bn = int(routes.size());
                        bool ran_gpu = false;
#ifdef DEARQWEN_VULKAN
                        if (!gpu_failed && gpu_rt && gpu_rt->expert_cache.enabled) {
                            uint64_t key = (uint64_t(i) << 32) | uint64_t(eidx);
                            try {
                                if (bn >= 2) {
                                    auto* slot = gpu_rt->expert_cache_get(key, eg, eu, ed, eidx, true);
                                    if (slot) {
                                        if (ExX.size() < size_t(bn) * D) ExX.resize(size_t(bn) * D);
                                        if (ExY.size() < size_t(bn) * D) ExY.resize(size_t(bn) * D);
                                        for (int k_i = 0; k_i < bn; ++k_i) {
                                            std::memcpy(ExX.data() + size_t(k_i) * D,
                                                        X_buf.data() + size_t(routes[k_i].first) * D,
                                                        size_t(D) * sizeof(float));
                                        }
                                        gpu_rt->run_expert_gemm(slot->gate, slot->up, slot->down,
                                                                ExX.data(), bn, ExY.data());
                                        for (int k_i = 0; k_i < bn; ++k_i) {
                                            int t = routes[k_i].first;
                                            float w = routes[k_i].second;
                                            const float* src = ExY.data() + size_t(k_i) * D;
                                            float* dst = Out_buf.data() + size_t(t) * D;
                                            for (int j = 0; j < D; ++j) dst[j] += w * src[j];
                                        }
                                        ran_gpu = true;
                                    }
                                } else {
                                    gpu_rt->expert_cache_record_access(key);
                                }
                            } catch (const exception& e) {
                                fprintf(stderr, "Vulkan expert GEMM: %s, disabling GPU\n", e.what());
                                gpu_rt->safe_reset_on_error();
                                gpu_failed = true;
                                vk_mats.clear();
                                gpu_offload_count = 0;
                                gpu_offload_bytes = 0;
                                ran_gpu = false;
                            }
                        }
#endif
                        if (!ran_gpu) {
                            pf.cpu_experts.push_back(eidx);
                            pf.cpu_off.push_back(total_cpu_tok);
                            total_cpu_tok += size_t(bn);
                        }
                    }
                    const int n_cpu = int(pf.cpu_experts.size());
                    if (n_cpu == 1 || (n_cpu > 0 && pool.threads() <= 1)) {
                        for (int ci = 0; ci < n_cpu; ++ci) {
                            int eidx = pf.cpu_experts[ci];
                            const auto& routes = pf.by_expert[eidx];
                            int bn = int(routes.size());
                            if (ExX.size() < size_t(bn) * D) ExX.resize(size_t(bn) * D);
                            if (ExY.size() < size_t(bn) * D) ExY.resize(size_t(bn) * D);
                            for (int k_i = 0; k_i < bn; ++k_i) {
                                std::memcpy(ExX.data() + size_t(k_i) * D,
                                            X_buf.data() + size_t(routes[k_i].first) * D,
                                            size_t(D) * sizeof(float));
                            }
                            size_t need = size_t(bn) * ew;
                            if (ExG.size() < need) ExG.resize(need);
                            if (ExU.size() < need) ExU.resize(need);
                            eg.gemm_into(ExX.data(), bn, ExG.data(), eidx, &pool, use_fast_sdot);
                            eu.gemm_into(ExX.data(), bn, ExU.data(), eidx, &pool, use_fast_sdot);
                            for (size_t k_i = 0; k_i < need; ++k_i) ExG[k_i] = silu(ExG[k_i]) * ExU[k_i];
                            ed.gemm_into(ExG.data(), bn, ExY.data(), eidx, &pool, use_fast_sdot);
                            for (int k_i = 0; k_i < bn; ++k_i) {
                                int t = routes[k_i].first;
                                float w = routes[k_i].second;
                                const float* src = ExY.data() + size_t(k_i) * D;
                                float* dst = Out_buf.data() + size_t(t) * D;
                                for (int j = 0; j < D; ++j) dst[j] += w * src[j];
                            }
                        }
                    } else if (n_cpu > 1) {
                        if (pf.ExAllY.size() < total_cpu_tok * D) pf.ExAllY.resize(total_cpu_tok * D);
                        pool.parallel_for(n_cpu, [&](int ib, int ie) {
                            thread_local V tl_X, tl_G, tl_U;
                            for (int ci = ib; ci < ie; ++ci) {
                                int eidx = pf.cpu_experts[ci];
                                const auto& routes = pf.by_expert[eidx];
                                int bn = int(routes.size());
                                size_t need_x = size_t(bn) * D;
                                size_t need_w = size_t(bn) * ew;
                                if (tl_X.size() < need_x) tl_X.resize(need_x);
                                if (tl_G.size() < need_w) tl_G.resize(need_w);
                                if (tl_U.size() < need_w) tl_U.resize(need_w);
                                for (int k_i = 0; k_i < bn; ++k_i) {
                                    std::memcpy(tl_X.data() + size_t(k_i) * D,
                                                X_buf.data() + size_t(routes[k_i].first) * D,
                                                size_t(D) * sizeof(float));
                                }
                                float* dst_y = pf.ExAllY.data() + pf.cpu_off[ci] * D;
                                eg.gemm_into(tl_X.data(), bn, tl_G.data(), eidx, nullptr, use_fast_sdot);
                                eu.gemm_into(tl_X.data(), bn, tl_U.data(), eidx, nullptr, use_fast_sdot);
                                for (size_t k_i = 0; k_i < need_w; ++k_i) tl_G[k_i] = silu(tl_G[k_i]) * tl_U[k_i];
                                ed.gemm_into(tl_G.data(), bn, dst_y, eidx, nullptr, use_fast_sdot);
                            }
                        }, 1);
                        for (int ci = 0; ci < n_cpu; ++ci) {
                            int eidx = pf.cpu_experts[ci];
                            const auto& routes = pf.by_expert[eidx];
                            int bn = int(routes.size());
                            const float* base_y = pf.ExAllY.data() + pf.cpu_off[ci] * D;
                            for (int k_i = 0; k_i < bn; ++k_i) {
                                int t = routes[k_i].first;
                                float w = routes[k_i].second;
                                const float* src = base_y + size_t(k_i) * D;
                                float* dst = Out_buf.data() + size_t(t) * D;
                                for (int j = 0; j < D; ++j) dst[j] += w * src[j];
                            }
                        }
                    }
                    prof_add(prof.moe_routed, trtd);
                }
                for (int t = 0; t < M; ++t) {
                    combine(H_buf.data() + size_t(t) * HD, Out_buf.data() + size_t(t) * D,
                            Inj_buf.data() + size_t(t) * H);
                }
            }
            pos += M;
            maybe_check_mem_pressure(M);
            if (is_final_chunk && predict_last) {
                {
                    auto th = prof_now();
                    mix_into("hyper_connection_mixer.", H_buf.data() + size_t(M - 1) * HD, s_x.data(), nullptr);
                    prof_add(prof.hc_mix, th);
                }
                s_logits.resize(emb.rows);
                auto tlm = prof_now();
                mv_into("lm_head", s_x.data(), s_logits.data(), emb.rows);
                prof_add(prof.lm_head, tlm);
                check(all_of(s_logits.begin(), s_logits.end(), [](float v) { return std::isfinite(v); }),
                      "invalid logits");
                last_tok = sample_from_logits(s_logits, sp, rng_state);
            }
        }
        double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) last_prefill_tps = double(n) / sec;
        if (profile_enabled) prof.print("prefill", n, sec * 1000.0);
        return last_tok;
    }

    int step(int id, const uint64_t* ids, bool predict) {
        SampleParams greedy;
        return step_ex(id, ids, predict, greedy);
    }

    void advise_cold_ple() {
        for (const auto& m : table) {
            size_t bytes = m.bits ? (size_t(m.rows) * size_t(m.cols) * size_t(m.bits) / 8)
                                  : (size_t(m.rows) * size_t(m.cols) * (m.weights.type < 2 ? 2 : 4));
            sysmon::advise_dontneed(m.weights.p, bytes);
        }
    }

    int relieve_memory() {
#ifdef DEARQWEN_VULKAN
        if (gpu_rt && !gpu_failed) {
            gpu_rt->trim_expert_cache(0);
        }
#endif
        ple_cache.trim(ple_cache.capacity / 2);
        advise_cold_ple();
        ++mem_pressure_events;
        return int(mem_pressure_events);
    }

    void maybe_check_mem_pressure(int tokens_added) {
        tokens_since_mem_check += uint64_t(std::max(0, tokens_added));
        if (tokens_since_mem_check >= 64) {
            tokens_since_mem_check = 0;
            auto sys = sysmon::read_stats();
            if (sys.mem_avail_mb > 0 && sys.mem_avail_mb < 1536) {
                relieve_memory();
            }
        }
    }

    int save_snapshot() {
        snap.layers.resize(L);
        for (int i = 0; i < L; ++i) {
            auto& dst = snap.layers[i];
            const auto& src = state[i];
            dst.conv.resize(src.conv.size());
            if (!src.conv.empty())
                std::memcpy(dst.conv.data(), src.conv.data(), src.conv.size() * sizeof(float));
            dst.memory.resize(src.memory.size());
            if (!src.memory.empty())
                std::memcpy(dst.memory.data(), src.memory.data(), src.memory.size() * sizeof(float));
            dst.kv_len = src.kv.len();
            if (layer_is_full_attn[i]) {
                src.qsa.snapshot_to(dst.qsa_snap);
            } else {
                dst.qsa_snap.valid = false;
            }
        }
        snap.lexical.resize(lexical.size());
        if (!lexical.empty())
            std::memcpy(snap.lexical.data(), lexical.data(), lexical.size() * sizeof(float));
        snap.pos = pos;
        snap.valid = true;
        return pos;
    }

    int restore_snapshot() {
        if (!snap.valid || int(snap.layers.size()) != L) return -1;
        for (int i = 0; i < L; ++i) {
            const auto& src = snap.layers[i];
            auto& dst = state[i];
            dst.conv.resize(src.conv.size());
            if (!src.conv.empty())
                std::memcpy(dst.conv.data(), src.conv.data(), src.conv.size() * sizeof(float));
            dst.memory.resize(src.memory.size());
            if (!src.memory.empty())
                std::memcpy(dst.memory.data(), src.memory.data(), src.memory.size() * sizeof(float));
            if (layer_is_full_attn[i]) {
                dst.kv.truncate(src.kv_len);
                if (src.qsa_snap.valid) dst.qsa.restore_from(src.qsa_snap);
            }
        }
        lexical.resize(snap.lexical.size());
        if (!snap.lexical.empty())
            std::memcpy(lexical.data(), snap.lexical.data(), snap.lexical.size() * sizeof(float));
        pos = snap.pos;
        return pos;
    }

    void reset() {
        for (auto& s : state) s.clear();
        lexical.clear();
        pos = 0;
        snap.valid = false;
        tokens_since_mem_check = 0;
    }

#ifdef DEARQWEN_VULKAN
    void populate_vulkan_tier(int tier, const S& mode, size_t vram_mb, bool release_mmap = true) {
        vk_mats.clear();
        gpu_offload_count = 0;
        gpu_offload_bytes = 0;
        gpu_hc_fused = 0;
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
                auto gm = gpu_rt->upload_matrix(m, true, release_mmap);
                gpu_offload_bytes += gm.gpu_bytes;
                ++gpu_offload_count;
                vk_mats.emplace(name, std::move(gm));
                return true;
            } catch (const exception& e) {
                fprintf(stderr, "Vulkan upload skip %s: %s\n", name.c_str(), e.what());
                return false;
            }
        };

        // Tier 1: lm_head only (single large submit/token — beats CPU on Adreno 750!).
        if (tier >= 1) {
            try_upload("lm_head");
        }
        // Tier 2: attention projections + lm_head
        if (tier >= 2) {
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
        }
        // Tier 3: ALL dense Q8 projections (shared_expert, HC, PLE, gate, lm_head)
        if (tier >= 3) {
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
        }
        // Tier 4: ALL dense Q8 + Q2 ExpertCache
        if (tier >= 4 && layer_is_moe[0]) {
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
        return S(GPU_NAME) + "|" + cpu_isa_string() + "|" + to_string(cpu_features().cores) +
               "|D" + to_string(D) + "L" + to_string(L) + "K" + to_string(K);
    }

    void tune_ex(int requested_threads, const S& mode, size_t vram_mb,
                 const S& profile_path, bool retune) {
#ifndef DEARQWEN_VULKAN
        (void)vram_mb;
#endif
        init_metadata();
        graphs.clear();
        gpu_offload_count = 0;
        gpu_offload_bytes = 0;
        gpu_failed = false;

        // Check saved tuning profile first when in auto mode.
        int saved_threads = 0, saved_tier = -1, saved_chunk = 64;
        if (mode == "auto" && !retune && !profile_path.empty()) {
            ifstream f(profile_path);
            if (f.is_open()) {
                stringstream buf;
                buf << f.rdbuf();
                S content = buf.str();
                if (extract_json_str(content, "signature") == profile_signature()) {
                    saved_threads = extract_json_int(content, "threads", 0);
                    saved_tier = extract_json_int(content, "tier", -1);
                    saved_chunk = extract_json_int(content, "prefill_chunk", 64);
                    if (saved_threads >= 1) {
                        fprintf(stderr, "Loaded tuning profile: threads=%d tier=%d chunk=%d\n",
                                saved_threads, saved_tier, saved_chunk);
                    }
                }
            }
        }

        // Thread count selection (capped to fast_cores() to avoid little cores halving LPDDR5X BW!).
        const int fc = ThreadPool::fast_cores();
        vector<int> candidates;
        if (requested_threads > 0) {
            candidates = {requested_threads};
        } else if (saved_threads > 0) {
            candidates = {saved_threads};
        } else if (fc >= 6) {
            candidates = {4, 5, 6};
        } else if (fc >= 4) {
            candidates = {std::max(1, fc - 1), fc};
        } else {
            candidates = {1, std::max(1, std::min(2, fc))};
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
        prefillChunk = std::clamp(saved_chunk, 4, 64);
        if (string cenv = dq_getenv("DEARQWEN_PREFILL_CHUNK"); !cenv.empty()) {
            int cv = std::atoi(cenv.c_str());
            if (cv >= 1) prefillChunk = std::clamp(cv, 1, 64);
        }
        fprintf(stderr, "CPU selected: %d threads (ISA: %s)\n", chosen_threads, cpu_isa_string().c_str());

#ifdef DEARQWEN_VULKAN
        if (mode != "cpu" && mode != "npu") {
            int chosen_tier = 0;
            try {
                if (saved_tier >= 0 && mode == "auto" && !retune) {
                    populate_vulkan_tier(saved_tier, mode, vram_mb, true);
                    chosen_tier = saved_tier;
                } else if (mode == "gpu") {
                    populate_vulkan_tier(3, mode, vram_mb, true);
                    chosen_tier = 3;
                } else if (mode == "hybrid") {
                    populate_vulkan_tier(4, mode, vram_mb, true);
                    chosen_tier = 4;
                } else {
                    // End-to-end auto-tuning across CPU and Vulkan tiers!
                    // Keep release_mmap=false during speculative probing so Tier 0 keeps dense pages warm!
                    double cpu_ms = bench_end_to_end(8);
                    double best_ms = cpu_ms;
                    fprintf(stderr, "AutoTune tier 0 (CPU only): %.1f ms\n", cpu_ms);
                    for (int tier : {1, 2, 3, 4}) {
                        populate_vulkan_tier(tier, mode, vram_mb, false);
                        if (gpu_offload_count == 0) continue;
                        double ms = bench_end_to_end(8);
                        fprintf(stderr, "AutoTune tier %d (Vulkan, %zu mats, %.0f MiB): %.1f ms\n",
                                tier, gpu_offload_count, gpu_offload_bytes / (1024.0 * 1024.0), ms);
                        if (ms < best_ms * 0.97) {
                            best_ms = ms;
                            chosen_tier = tier;
                        }
                    }
                    if (chosen_tier != vk_tier) {
                        populate_vulkan_tier(chosen_tier, mode, vram_mb, chosen_tier > 0);
                    }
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
                    projections[name] = std::move(projection);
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
                    auto g = i ? make_unique<nn::Graph>() : std::move(first);
                    if (i) g->build(device, m);
                    check(nn::accurate(m.run(x), g->run(x)), "driver validation failed");
                    graphs[key] = std::move(g);
                }
            } catch (const exception& e) {
                fprintf(stderr, "%s: %s\n", label.c_str(), e.what());
            }
        }
        size_t total_offload = graphs.size() + gpu_offload_count;
        fprintf(stderr, "Offloaded projections: %zu\n", total_offload);
        warm_dense_weights();
    }

    void warm_dense_weights() {
#if defined(__linux__)
        if (active_backend != "cpu") return;
        if (dq_getenv("DEARQWEN_NO_WARM") == "1") return;
        auto sys = sysmon::read_stats();
        if (sys.mem_avail_mb <= 4096) return;
        for (const auto& [name, m] : tensors) {
            if (m.bits != 8 || m.banks != 1) continue;
            bool want = (name == "lm_head") ||
                        (name.find("linear_attn.") != S::npos) ||
                        (name.find("self_attn.") != S::npos) ||
                        (name.find("attn_hyper_connection.") != S::npos) ||
                        (name.find("mlp_hyper_connection.") != S::npos) ||
                        (name.find("hyper_connection_mixer.") != S::npos) ||
                        (name.find("mlp.shared_expert.") != S::npos);
            if (!want) continue;
            advise_matrix_bank(m, 0);
        }
#endif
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
        double kv_cache_mb = 0.0;
        for (const auto& s : state) {
            kv_cache_mb += double(s.kv.bytes()) / (1024.0 * 1024.0);
        }
        ostringstream os;
        os << "{"
           << "\"backend\":\"" << active_backend << "\","
           << "\"device\":\"" << gpu_device_name << "\","
           << "\"cpu_isa\":\"" << cpu_isa_string() << "\","
           << "\"cpu_threads\":" << cpuThreads << ","
           << "\"prefill_chunk\":" << prefillChunk << ","
           << "\"gpu_projections\":" << gpu_offload_count << ","
           << "\"gpu_mb\":" << (gpu_offload_bytes / (1024.0 * 1024.0)) << ","
           << "\"gpu_hc_fused\":" << gpu_hc_fused << ","
           << "\"nnapi_projections\":" << graphs.size() << ","
           << "\"q2_cache_slots\":" << q2_slots << ","
           << "\"q2_cache_hits\":" << q2_hits << ","
           << "\"q2_cache_misses\":" << q2_misses << ","
           << "\"ple_cache_hits\":" << ple_cache.hits << ","
           << "\"ple_cache_misses\":" << ple_cache.misses << ","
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

DQ_EXPORT Engine* sq_new_inkling(const int* ic, const float* fc, const uint8_t* sliding_mask) {
    try {
        auto* e = new Engine();
        e->inkling = make_unique<inkling2::InklingEngine>(ic, fc, sliding_mask);
        return e;
    } catch (const exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

DQ_EXPORT void sq_delete(Engine* e) { delete e; }

DQ_EXPORT int sq_add(Engine* e, const char* key, Matrix* m, int ple) {
    return protect([&] {
        check(e != nullptr && m != nullptr, "null pointer");
        check(m->rows > 0 && m->cols > 0 && m->banks > 0, "invalid dimensions");
        size_t count = size_t(m->rows) * size_t(m->cols) * m->banks;
        if (m->bits) {
            if (m->is_gguf()) {
                int be = 0, bb = 0;
                check(gguf_block_info(m->bits, be, bb) && m->cols % be == 0 &&
                          m->weights.type == 4 && m->weights.p != nullptr &&
                          m->weights.count == size_t(m->rows) * m->banks * gguf_row_bytes(m->bits, m->cols),
                      "invalid gguf packing");
            } else if (m->bits == 4 && m->scale.type == 4) {
                check(m->cols % 16 == 0 && m->weights.type == 3 &&
                          m->weights.count == count / 8 &&
                          m->scale.count == count / 16 &&
                          (m->bias.count == 0 || (m->bias.type == 2 && m->bias.count == m->banks)),
                      "invalid nvfp4 packing");
            } else {
                check((m->bits == 2 || m->bits == 4 || m->bits == 8) && m->cols % 64 == 0 &&
                          m->weights.type == 3 && m->weights.count == count / (32 / m->bits) &&
                          m->scale.type <= 2 && m->scale.count == count / 64 &&
                          m->bias.type <= 2 && m->bias.count == count / 64,
                      "invalid packing");
            }
        } else {
            check(count == m->weights.count && m->weights.type != 3, "invalid size");
        }
        if (e->inkling) {
            check(!ple && key != nullptr, "invalid inkling tensor key");
            check(e->inkling->tensors.emplace(key, *m).second, S("duplicate: ") + key);
            return 0;
        }
        if (ple) e->table.push_back(*m);
        else {
            check(key != nullptr, "null key");
            check(e->tensors.emplace(key, *m).second, S("duplicate: ") + key);
        }
        return 0;
    });
}

DQ_EXPORT int sq_tune(Engine* e, int threads, const char* mode) {
    return protect([&] {
        check(e != nullptr, "null engine");
        if (e->inkling) {
            e->inkling->tune_ex(threads > 0 ? threads : 0, mode ? mode : "auto", 0, "", false);
            return 0;
        }
        e->tune_ex(threads > 0 ? threads : 0, mode ? mode : "auto", 0, "", false);
        return 0;
    });
}

DQ_EXPORT int sq_tune_ex(Engine* e, int threads, const char* mode, int vram_mb,
                         const char* profile_path, int retune) {
    return protect([&] {
        check(e != nullptr, "null engine");
        if (e->inkling) {
            e->inkling->tune_ex(threads > 0 ? threads : 0, mode ? mode : "auto",
                                vram_mb > 0 ? size_t(vram_mb) : 0,
                                profile_path ? profile_path : "", retune != 0);
            return 0;
        }
        e->tune_ex(threads > 0 ? threads : 0, mode ? mode : "auto", vram_mb > 0 ? size_t(vram_mb) : 0,
                   profile_path ? profile_path : "", retune != 0);
        return 0;
    });
}

DQ_EXPORT int sq_reset(Engine* e) {
    return protect([&] {
        check(e != nullptr, "null engine");
        if (e->inkling) {
            e->inkling->reset();
            return 0;
        }
        e->reset();
        return 0;
    });
}

DQ_EXPORT int sq_snapshot(Engine* e) {
    return protect([&] {
        check(e != nullptr, "null engine");
        if (e->inkling) return e->inkling->save_snapshot();
        return e->save_snapshot();
    });
}

DQ_EXPORT int sq_restore(Engine* e) {
    return protect([&] {
        check(e != nullptr, "null engine");
        if (e->inkling) return e->inkling->restore_snapshot();
        return e->restore_snapshot();
    });
}

DQ_EXPORT int sq_relieve_memory(Engine* e) {
    return protect([&] {
        check(e != nullptr, "null engine");
        if (e->inkling) return e->inkling->relieve_memory();
        return e->relieve_memory();
    });
}

DQ_EXPORT int sq_step(Engine* e, int token, const uint64_t* indices, int predict) {
    return protect([&] {
        check(e != nullptr, "null engine");
        if (e->inkling) return e->inkling->step_sample(token, predict != 0, 0.f, 1.f, 0, 0);
        return e->step(token, indices, predict != 0);
    });
}

DQ_EXPORT int sq_step_ex(Engine* e, int token, const uint64_t* indices, int predict,
                         float temperature, float top_p, int top_k, uint64_t seed) {
    return protect([&] {
        check(e != nullptr, "null engine");
        SampleParams sp = sanitize_sample(temperature, top_p, top_k, seed);
        if (e->inkling) {
            return e->inkling->step_sample(token, predict != 0, sp.temperature, sp.top_p, sp.top_k, sp.seed);
        }
        if (seed != 0) e->rng_state = seed;
        return e->step_ex(token, indices, predict != 0, sp);
    });
}

DQ_EXPORT int sq_prefill(Engine* e, const int* tokens, const uint64_t* indices, int count,
                         int predict_last, float temperature, float top_p, int top_k, uint64_t seed) {
    return protect([&] {
        check(e != nullptr, "null engine");
        check(count >= 0, "negative count");
        if (count > 0) check(tokens != nullptr, "null tokens");
        SampleParams sp = sanitize_sample(temperature, top_p, top_k, seed);
        if (e->inkling) {
            return e->inkling->prefill_sample(tokens, count, predict_last != 0,
                                              sp.temperature, sp.top_p, sp.top_k, sp.seed);
        }
        if (seed != 0) e->rng_state = seed;
        return e->prefill_ex(tokens, indices, count, predict_last != 0, sp);
    });
}

DQ_EXPORT int sq_stats(Engine* e, char* buf, int buf_len) {
    return protect([&] {
        check(e != nullptr, "null engine");
        S s = e->inkling ? e->inkling->stats_json() : e->stats_json();
        if (!buf || buf_len <= 0) return int(s.size());
        size_t n = std::min(s.size(), size_t(buf_len - 1));
        std::memcpy(buf, s.data(), n);
        buf[n] = '\0';
        return int(n);
    });
}
