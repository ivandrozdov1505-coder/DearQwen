#include "../src/attention_opt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static void assert_true(bool cond, const char* msg) {
    if (!cond) fail(msg);
}

static float rms_error(const std::vector<float>& a, const std::vector<float>& b) {
    assert_true(a.size() == b.size(), "rms_error size mismatch");
    double ss = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        ss += d * d;
    }
    return a.empty() ? 0.f : float(std::sqrt(ss / double(a.size())));
}

// Precompute RoPE tables exactly matching Engine::precompute_rope().
static void make_rope(int max_ctx, int rot, float theta_base,
                      std::vector<float>& rope_cos, std::vector<float>& rope_sin) {
    int half = rot / 2;
    rope_cos.resize(size_t(max_ctx) * size_t(half));
    rope_sin.resize(size_t(max_ctx) * size_t(half));
    std::vector<float> inv_freq(half);
    for (int j = 0; j < half; ++j) {
        inv_freq[j] = std::pow(theta_base, -2.f * float(j) / float(rot));
    }
    for (int p = 0; p < max_ctx; ++p) {
        float* c = rope_cos.data() + size_t(p) * size_t(half);
        float* s = rope_sin.data() + size_t(p) * size_t(half);
        for (int j = 0; j < half; ++j) {
            float th = float(p) * inv_freq[j];
            c[j] = std::cos(th);
            s[j] = std::sin(th);
        }
    }
}

// Naive reference matching src/dearqwen.cpp attention_from_qkv() (per-head 2-pass softmax).
static void naive_gqa_attention(const float* q, const std::vector<uint16_t>& keys_pos_major,
                                const std::vector<uint16_t>& vals_pos_major,
                                const int* indices, int nidx, int A, int F, int B,
                                float* out_y, float inv_sqrt_b) {
    std::fill_n(out_y, size_t(A) * size_t(B), 0.f);
    std::vector<float> scores(size_t(nidx > 0 ? nidx : 1));
    const int G = A / F;
    for (int h = 0; h < A; ++h) {
        const float* query = q + size_t(h) * size_t(2 * B);
        int group = h / G;
        for (int t = 0; t < nidx; ++t) {
            const uint16_t* kp = keys_pos_major.data() + (size_t(indices[t]) * size_t(F) + size_t(group)) * size_t(B);
            scores[t] = dot_f16(query, kp, B) * inv_sqrt_b;
        }
        softmax_inplace(scores.data(), nidx);
        float* out = out_y + size_t(h) * size_t(B);
        for (int t = 0; t < nidx; ++t) {
            const uint16_t* vp = vals_pos_major.data() + (size_t(indices[t]) * size_t(F) + size_t(group)) * size_t(B);
            axpy_f16(out, scores[t], vp, B);
        }
        for (int j = 0; j < B; ++j) out[j] *= sigmoid(query[B + j]);
    }
}

// Naive reference matching src/dearqwen.cpp selectKeys().
struct NaiveQsaState {
    std::vector<float> partial;
    std::vector<float> compressed;
};

static std::vector<int> naive_qsa_select(NaiveQsaState& s, const float* proj_5x128,
                                         const float* q_norm_w, const float* k_norm_w,
                                         float norm_offset,
                                         const float* rope_cos, const float* rope_sin,
                                         int rot, int cur_pos, int context) {
    constexpr int width = 128, budget = 512;
    std::vector<int> indices;
    if (context <= 2048 || !proj_5x128) {
        indices.resize(size_t(cur_pos + 1));
        std::iota(indices.begin(), indices.end(), 0);
        return indices;
    }
    std::vector<float> proj(proj_5x128, proj_5x128 + 5 * width);
    if (s.partial.empty()) s.partial.assign(width, 0.f);
    for (int j = 0; j < width; ++j) s.partial[j] += proj[4 * width + j] * 0.25f;
    if (cur_pos % 4 == 3) {
        normalize(s.partial.data(), width, k_norm_w, norm_offset);
        dq_opt::rope_apply_ptr(s.partial.data(), rope_cos, rope_sin, rot, cur_pos - 3);
        s.compressed.insert(s.compressed.end(), s.partial.begin(), s.partial.end());
        std::fill(s.partial.begin(), s.partial.end(), 0.f);
    }
    int count = (cur_pos + 1) / 4;
    std::vector<int> groups(static_cast<size_t>(count));
    std::iota(groups.begin(), groups.end(), 0);
    if (count > budget) {
        std::vector<float> score(size_t(count), 0.f);
        for (int i = 0; i < 4; ++i) {
            float* q = proj.data() + i * width;
            normalize(q, width, q_norm_w, norm_offset);
            dq_opt::rope_apply_ptr(q, rope_cos, rope_sin, rot, cur_pos);
            for (int g = 0; g < count; ++g) {
                score[g] += std::max(0.f, dot(q, s.compressed.data() + size_t(g) * width, width));
            }
        }
        std::partial_sort(groups.begin(), groups.begin() + budget, groups.end(),
                          [&](int a, int b) { return score[a] > score[b]; });
        groups.resize(budget);
        std::sort(groups.begin(), groups.end());
    }
    indices.reserve(groups.size() * 4 + 4);
    for (int g : groups) {
        for (int j = 0; j < 4; ++j) indices.push_back(g * 4 + j);
    }
    for (int j = count * 4; j <= cur_pos; ++j) indices.push_back(j);
    return indices;
}

static void test_gqa_parity() {
    std::printf("[1/4] Testing gqa_tiled_attention parity across positions...\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const int A = 16, F = 2, B = 256;
    const int max_ctx = 4096;
    const float inv_sqrt_b = 1.f / std::sqrt(float(B));

    KvCacheF16 kv;
    kv.init(max_ctx, F, B);
    assert_true(kv.bytes() == size_t(F) * size_t(max_ctx) * size_t(B) * 2 * 2, "KvCacheF16::bytes mismatch");

    std::vector<uint16_t> keys_pm(size_t(max_ctx) * F * B);
    std::vector<uint16_t> vals_pm(size_t(max_ctx) * F * B);
    std::vector<float> k_row(size_t(F) * B), v_row(size_t(F) * B);
    for (int p = 0; p < max_ctx; ++p) {
        for (size_t i = 0; i < k_row.size(); ++i) {
            k_row[i] = dist(rng);
            v_row[i] = dist(rng);
            keys_pm[size_t(p) * F * B + i] = f32_to_f16(k_row[i]);
            vals_pm[size_t(p) * F * B + i] = f32_to_f16(v_row[i]);
        }
        kv.append(k_row.data(), v_row.data());
    }
    assert_true(kv.len() == max_ctx, "KvCacheF16::len mismatch");

    std::vector<float> q(size_t(A) * 2 * B);
    for (float& x : q) x = dist(rng);

    const int test_positions[] = {1, 63, 64, 129, 2051, 4096};
    ThreadPool pool1(1);
    ThreadPool pool4(4);
    ThreadPool pool8(8);

    float max_rms = 0.f;
    for (int npos : test_positions) {
        std::vector<int> idx(static_cast<size_t>(npos));
        if (npos <= 2051) {
            std::iota(idx.begin(), idx.end(), 0);
        } else {
            // Test sparse non-contiguous indices including max pos 4095.
            idx.resize(2051);
            for (int i = 0; i < 2050; ++i) idx[i] = (i * 2) % npos;
            idx[2050] = npos - 1;
        }
        const int nidx = int(idx.size());

        std::vector<float> ref(size_t(A) * B);
        std::vector<float> y1(size_t(A) * B), y4(size_t(A) * B), y8(size_t(A) * B);

        naive_gqa_attention(q.data(), keys_pm, vals_pm, idx.data(), nidx, A, F, B, ref.data(), inv_sqrt_b);
        gqa_tiled_attention(q.data(), kv, idx.data(), nidx, A, F, B, y1.data(), pool1, inv_sqrt_b);
        gqa_tiled_attention(q.data(), kv, idx.data(), nidx, A, F, B, y4.data(), pool4, inv_sqrt_b);
        gqa_tiled_attention(q.data(), kv, idx.data(), nidx, A, F, B, y8.data(), pool8, inv_sqrt_b);

        float e1 = rms_error(ref, y1);
        float e4 = rms_error(ref, y4);
        float e8 = rms_error(ref, y8);
        max_rms = std::max({max_rms, e1, e4, e8});
        std::printf("  pos=%4d nidx=%4d  rms(1T)=%.2e  rms(4T)=%.2e  rms(8T)=%.2e\n",
                    npos, nidx, e1, e4, e8);
        assert_true(e1 < 1e-4f && e4 < 1e-4f && e8 < 1e-4f, "GQA RMS error >= 1e-4");
    }

    // Edge case: non-multiple-of-8 group ratio and non-multiple-of-8 head_dim.
    {
        const int eA = 6, eF = 2, eB = 13, eN = 137;
        KvCacheF16 ekv;
        ekv.init(eN, eF, eB);
        std::vector<uint16_t> ek(size_t(eN) * eF * eB), ev(size_t(eN) * eF * eB);
        std::vector<float> kf(size_t(eF) * eB), vf(size_t(eF) * eB);
        for (int p = 0; p < eN; ++p) {
            for (size_t i = 0; i < kf.size(); ++i) {
                kf[i] = dist(rng);
                vf[i] = dist(rng);
                ek[size_t(p) * eF * eB + i] = f32_to_f16(kf[i]);
                ev[size_t(p) * eF * eB + i] = f32_to_f16(vf[i]);
            }
            ekv.append(kf.data(), vf.data());
        }
        std::vector<float> eq(size_t(eA) * 2 * eB);
        for (float& x : eq) x = dist(rng);
        std::vector<int> eidx(eN);
        std::iota(eidx.begin(), eidx.end(), 0);
        std::vector<float> eref(size_t(eA) * eB), eout(size_t(eA) * eB);
        naive_gqa_attention(eq.data(), ek, ev, eidx.data(), eN, eA, eF, eB, eref.data(), 1.f / std::sqrt(float(eB)));
        gqa_tiled_attention(eq.data(), ekv, eidx.data(), eN, eA, eF, eB, eout.data(), pool4, 1.f / std::sqrt(float(eB)));
        float ee = rms_error(eref, eout);
        std::printf("  edge A=%d F=%d B=%d nidx=%d  rms=%.2e\n", eA, eF, eB, eN, ee);
        assert_true(ee < 1e-4f, "GQA edge-case RMS error >= 1e-4");
    }

    // Edge case: nidx == 0.
    {
        std::vector<float> y(size_t(A) * B, 123.f);
        gqa_tiled_attention(q.data(), kv, nullptr, 0, A, F, B, y.data(), pool4, inv_sqrt_b);
        for (float v : y) assert_true(v == 0.f, "GQA nidx==0 did not zero output");
    }

    std::printf("  PASS (max RMS error = %.2e)\n", max_rms);
}

static void test_qsa_parity() {
    std::printf("[2/4] Testing qsa_select_keys parity across positions...\n");
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int max_ctx = 4097;
    const int rot = 64;
    const float norm_offset = 1.f;
    const int width = QsaState::WIDTH;

    std::vector<float> rope_cos, rope_sin;
    make_rope(max_ctx, rot, 1e7f, rope_cos, rope_sin);

    std::vector<float> q_norm_w(width), k_norm_w(width);
    for (int i = 0; i < width; ++i) {
        q_norm_w[i] = 0.5f + 0.5f * dist(rng);
        k_norm_w[i] = 0.5f + 0.5f * dist(rng);
    }

    QsaState qs;
    qs.init(max_ctx);
    NaiveQsaState nqs;
    ThreadPool pool(4);

    // Check positions 0..4096 (pos counts 1, 63, 64, 129, 2051, 4096 -> cur_pos = 0, 62, 63, 128, 2050, 4095, 4096).
    const int check_cur[] = {0, 1, 62, 63, 64, 128, 129, 2050, 2051, 4095, 4096};
    size_t next_check = 0;
    const size_t num_checks = sizeof(check_cur) / sizeof(check_cur[0]);

    float max_comp_rms = 0.f;
    for (int cur_pos = 0; cur_pos <= 4096; ++cur_pos) {
        std::vector<float> proj(5 * width);
        for (float& x : proj) x = dist(rng);
        const std::vector<float> proj_orig = proj;

        int nidx = qsa_select_keys(qs, proj.data(), q_norm_w.data(), k_norm_w.data(),
                                   norm_offset, rope_cos.data(), rope_sin.data(),
                                   rot, cur_pos, max_ctx, pool);
        // Verify proj_5x128 was NOT mutated.
        assert_true(std::memcmp(proj.data(), proj_orig.data(), proj.size() * sizeof(float)) == 0,
                    "qsa_select_keys mutated const proj_5x128");

        auto ref_idx = naive_qsa_select(nqs, proj_orig.data(), q_norm_w.data(), k_norm_w.data(),
                                        norm_offset, rope_cos.data(), rope_sin.data(),
                                        rot, cur_pos, max_ctx);

        if (next_check < num_checks && cur_pos == check_cur[next_check]) {
            assert_true(nidx == int(ref_idx.size()), "QSA nidx mismatch");
            for (int i = 0; i < nidx; ++i) {
                if (qs.indices[i] != ref_idx[i]) {
                    std::fprintf(stderr, "QSA mismatch at cur_pos=%d i=%d got=%d ref=%d\n",
                                 cur_pos, i, qs.indices[i], ref_idx[i]);
                    fail("QSA index mismatch");
                }
            }
            if (qs.compressed_groups > 0) {
                size_t cn = size_t(qs.compressed_groups) * width;
                std::vector<float> got_c(qs.compressed.begin(), qs.compressed.begin() + cn);
                float cr = rms_error(got_c, nqs.compressed);
                max_comp_rms = std::max(max_comp_rms, cr);
                assert_true(cr < 1e-6f, "QSA compressed key RMS mismatch");
            }
            std::printf("  cur_pos=%4d groups=%4d nidx=%4d  EXACT match\n",
                        cur_pos, qs.compressed_groups, nidx);
            ++next_check;
        }
    }
    assert_true(next_check == num_checks, "Not all QSA check positions hit");

    // Verify context <= 2048 fallback returns [0..cur_pos].
    {
        qs.clear();
        int nidx = qsa_select_keys(qs, nullptr, nullptr, nullptr, 0.f, nullptr, nullptr, 0, 128, 2048, pool);
        assert_true(nidx == 129, "QSA fallback nidx mismatch");
        for (int i = 0; i < nidx; ++i) assert_true(qs.indices[i] == i, "QSA fallback index mismatch");
    }

    std::printf("  PASS (max compressed key RMS = %.2e)\n", max_comp_rms);
}

static void test_snapshot_restore_and_truncate() {
    std::printf("[3/4] Testing QsaState snapshot/restore and KvCacheF16 truncate...\n");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int F = 2, B = 256, max_ctx = 4096, rot = 64;
    const int width = QsaState::WIDTH;
    const float norm_offset = 1.f;

    std::vector<float> rope_cos, rope_sin;
    make_rope(max_ctx, rot, 1e7f, rope_cos, rope_sin);
    std::vector<float> qw(width, 1.f), kw(width, 1.f);

    // Pre-generate deterministic sequence of proj and k/v.
    const int snap_pos = 2051; // group-end (2051 % 4 == 3); 2050 is mid-group (2050 % 4 == 2)
    const int end_pos = 2200;
    std::vector<std::vector<float>> projs(end_pos + 1, std::vector<float>(5 * width));
    std::vector<std::vector<float>> ks(end_pos + 1, std::vector<float>(F * B));
    std::vector<std::vector<float>> vs(end_pos + 1, std::vector<float>(F * B));
    for (int p = 0; p <= end_pos; ++p) {
        for (float& x : projs[p]) x = dist(rng);
        for (float& x : ks[p]) x = dist(rng);
        for (float& x : vs[p]) x = dist(rng);
    }

    const int test_snaps[] = {5, 63, 129, 2050, snap_pos};
    ThreadPool pool(4);

    for (int sp : test_snaps) {
        QsaState qs;
        qs.init(max_ctx);
        KvCacheF16 kv;
        kv.init(max_ctx, F, B);

        // Run up to sp (inclusive).
        for (int p = 0; p <= sp; ++p) {
            kv.append(ks[p].data(), vs[p].data());
            qsa_select_keys(qs, projs[p].data(), qw.data(), kw.data(), norm_offset,
                            rope_cos.data(), rope_sin.data(), rot, p, max_ctx, pool);
        }

        QsaSnapshot snap;
        qs.snapshot_to(snap);
        int kv_snap_len = kv.len();

        // Advance branch A (overwrite several subsequent groups in compressed!).
        std::vector<int> branch_a_idx;
        for (int p = sp + 1; p <= sp + 25; ++p) {
            std::vector<float> ka(F * B), va(F * B), pa(5 * width);
            for (float& x : ka) x = dist(rng) * 3.f;
            for (float& x : va) x = dist(rng) * 3.f;
            for (float& x : pa) x = dist(rng) * 3.f;
            kv.append(ka.data(), va.data());
            qsa_select_keys(qs, pa.data(), qw.data(), kw.data(), norm_offset,
                            rope_cos.data(), rope_sin.data(), rot, p, max_ctx, pool);
        }

        // Restore snapshot and truncate KV cache.
        qs.restore_from(snap);
        kv.truncate(kv_snap_len);
        assert_true(kv.len() == kv_snap_len, "KvCacheF16::truncate len mismatch");
        assert_true(qs.compressed_groups == snap.compressed_groups, "QsaState restore groups mismatch");
        assert_true(std::memcmp(qs.partial, snap.partial, sizeof(qs.partial)) == 0,
                    "QsaState restore partial mismatch");

        // Run branch B on restored state.
        std::vector<int> got_idx;
        for (int p = sp + 1; p <= end_pos; ++p) {
            kv.append(ks[p].data(), vs[p].data());
            int nidx = qsa_select_keys(qs, projs[p].data(), qw.data(), kw.data(), norm_offset,
                                       rope_cos.data(), rope_sin.data(), rot, p, max_ctx, pool);
            if (p == end_pos) got_idx.assign(qs.indices.data(), qs.indices.data() + nidx);
        }

        // Run fresh reference from 0..end_pos.
        QsaState ref_qs;
        ref_qs.init(max_ctx);
        KvCacheF16 ref_kv;
        ref_kv.init(max_ctx, F, B);
        std::vector<int> ref_idx;
        for (int p = 0; p <= end_pos; ++p) {
            ref_kv.append(ks[p].data(), vs[p].data());
            int nidx = qsa_select_keys(ref_qs, projs[p].data(), qw.data(), kw.data(), norm_offset,
                                       rope_cos.data(), rope_sin.data(), rot, p, max_ctx, pool);
            if (p == end_pos) ref_idx.assign(ref_qs.indices.data(), ref_qs.indices.data() + nidx);
        }

        // Verify exact bitwise parity for both QsaState and KvCacheF16!
        assert_true(got_idx == ref_idx, "Restored QSA indices differ from fresh run");
        assert_true(qs.compressed_groups == ref_qs.compressed_groups, "Restored compressed_groups differ");
        size_t comp_n = size_t(qs.compressed_groups) * width;
        assert_true(std::memcmp(qs.compressed.data(), ref_qs.compressed.data(), comp_n * sizeof(float)) == 0,
                    "Restored compressed keys differ bitwise from fresh run");
        assert_true(std::memcmp(qs.partial, ref_qs.partial, sizeof(qs.partial)) == 0,
                    "Restored partial differs bitwise from fresh run");
        for (int h = 0; h < F; ++h) {
            for (int p = 0; p <= end_pos; ++p) {
                assert_true(std::memcmp(kv.key_ptr(h, p), ref_kv.key_ptr(h, p), size_t(B) * 2) == 0,
                            "Restored KV keys differ from fresh run");
                assert_true(std::memcmp(kv.val_ptr(h, p), ref_kv.val_ptr(h, p), size_t(B) * 2) == 0,
                            "Restored KV values differ from fresh run");
            }
        }
    }

    // Verify QsaState::truncate on 4-token boundary and 0.
    {
        QsaState qs;
        qs.init(max_ctx);
        for (int p = 0; p < 16; ++p) {
            qsa_select_keys(qs, projs[p].data(), qw.data(), kw.data(), norm_offset,
                            rope_cos.data(), rope_sin.data(), rot, p, max_ctx, pool);
        }
        assert_true(qs.compressed_groups == 4, "Expected 4 groups at 16 tokens");
        qs.truncate(8);
        assert_true(qs.compressed_groups == 2, "Expected 2 groups after truncate(8)");
        for (float v : qs.partial) assert_true(v == 0.f, "Expected zero partial after truncate(8)");
        qs.truncate(0);
        assert_true(qs.compressed_groups == 0, "Expected 0 groups after truncate(0)");
    }

    std::printf("  PASS (exact bitwise snapshot/restore & truncate parity)\n");
}

static void run_benchmarks() {
    std::printf("[4/4] Benchmarking GQA tiled attention + QSA (A=16, F=2, B=256, rot=64, budget=512)...\n");
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int A = 16, F = 2, B = 256, rot = 64;
    const int max_ctx = 16385;
    const int width = QsaState::WIDTH;
    const float inv_sqrt_b = 1.f / std::sqrt(float(B));
    const float norm_offset = 1.f;

    std::vector<float> rope_cos, rope_sin;
    make_rope(max_ctx, rot, 1e7f, rope_cos, rope_sin);

    KvCacheF16 kv;
    kv.init(max_ctx, F, B);
    QsaState qs;
    qs.init(max_ctx);

    std::vector<float> k_row(size_t(F) * B), v_row(size_t(F) * B);
    std::vector<float> proj(5 * width), qw(width, 1.f), kw(width, 1.f);
    std::vector<float> q(size_t(A) * 2 * B), out_y(size_t(A) * B);
    for (float& x : q) x = dist(rng);
    for (float& x : proj) x = dist(rng);

    const unsigned hw = std::thread::hardware_concurrency();
    const int nthreads = int(std::clamp(hw > 0 ? hw : 4u, 1u, 8u));
    ThreadPool pool(nthreads);

    std::printf("  Threads: %d  KvCacheF16: %.2f MiB\n", nthreads, double(kv.bytes()) / (1024.0 * 1024.0));
    std::printf("  %-8s %-6s %-11s %-11s %-11s\n", "Context", "nidx", "QSA (us)", "GQA (us)", "Total (us)");

    const int ctx_list[] = {64, 512, 2048, 4096, 8192, 16384};
    double total_2048 = 0.0, total_16384 = 0.0;
    int filled = 0;

    for (int ctx_len : ctx_list) {
        while (filled < ctx_len) {
            for (size_t i = 0; i < k_row.size(); ++i) {
                k_row[i] = dist(rng);
                v_row[i] = dist(rng);
            }
            for (float& x : proj) x = dist(rng);
            kv.append(k_row.data(), v_row.data());
            qsa_select_keys(qs, proj.data(), qw.data(), kw.data(), norm_offset,
                            rope_cos.data(), rope_sin.data(), rot, filled, max_ctx, pool);
            ++filled;
        }
        // Snapshot taken after ctx_len tokens: compressed_groups == ctx_len / 4, partial == 0.
        // Bench at bench_pos == ctx_len (ctx_len % 4 == 0) so each iteration adds 1 partial token
        // cleanly without advancing compressed_groups.
        const int bench_pos = ctx_len;
        QsaSnapshot snap;
        qs.snapshot_to(snap);

        // Warmup
        int nidx = 0;
        for (int w = 0; w < 5; ++w) {
            qs.restore_from(snap);
            nidx = qsa_select_keys(qs, proj.data(), qw.data(), kw.data(), norm_offset,
                                   rope_cos.data(), rope_sin.data(), rot, bench_pos, max_ctx, pool);
            for (int k = nidx - 1; k >= 0 && qs.indices[k] >= ctx_len; --k) qs.indices[k] = ctx_len - 1;
            gqa_tiled_attention(q.data(), kv, qs.indices.data(), nidx, A, F, B, out_y.data(), pool, inv_sqrt_b);
        }

        const int iters = (ctx_len <= 2048) ? 60 : 40;
        std::vector<double> qsa_us(iters), gqa_us(iters), tot_us(iters);
        for (int it = 0; it < iters; ++it) {
            qs.restore_from(snap);
            auto t0 = std::chrono::steady_clock::now();
            nidx = qsa_select_keys(qs, proj.data(), qw.data(), kw.data(), norm_offset,
                                   rope_cos.data(), rope_sin.data(), rot, bench_pos, max_ctx, pool);
            auto t1 = std::chrono::steady_clock::now();
            for (int k = nidx - 1; k >= 0 && qs.indices[k] >= ctx_len; --k) qs.indices[k] = ctx_len - 1;
            gqa_tiled_attention(q.data(), kv, qs.indices.data(), nidx, A, F, B, out_y.data(), pool, inv_sqrt_b);
            auto t2 = std::chrono::steady_clock::now();
            qsa_us[it] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            gqa_us[it] = std::chrono::duration<double, std::micro>(t2 - t1).count();
            tot_us[it] = std::chrono::duration<double, std::micro>(t2 - t0).count();
        }
        qs.restore_from(snap);

        auto median = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        double mq = median(qsa_us);
        double mg = median(gqa_us);
        double mt = median(tot_us);
        std::printf("  %-8d %-6d %-11.1f %-11.1f %-11.1f\n", ctx_len, nidx, mq, mg, mt);

        if (ctx_len == 2048) total_2048 = mt;
        if (ctx_len == 16384) total_16384 = mt;
    }

    double ratio = (total_2048 > 0.0) ? (total_16384 / total_2048) : 999.0;
    std::printf("  Ratio (16384 / 2048) = %.2fx  (threshold < 2.00x)\n", ratio);
    assert_true(ratio < 2.0, "Latency ratio 16384 / 2048 >= 2.0x");
    std::printf("  PASS\n");
}

int main() {
    test_gqa_parity();
    test_qsa_parity();
    test_snapshot_restore_and_truncate();
    run_benchmarks();
    std::printf("\nALL TESTS PASSED.\n");
    return 0;
}
