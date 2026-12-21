#include "../src/vulkan.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static void fill_bf16(std::vector<uint16_t>& out, const V& in) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = f32_to_bf16(in[i]);
}

int main() {
    try {
        gpu::Runtime rt;
        rt.init(256);

        constexpr int rows = 512, cols = 2048;
        // 1. Validate Q8 matvec + GEMM (FP32 factors & packed BF16 factors)
        {
            std::vector<uint8_t> packed(rows * cols);
            V s(rows * cols / 64), b(s.size()), x(cols);
            for (size_t i = 0; i < packed.size(); ++i) packed[i] = uint8_t((i * 17 + i / 64) % 251);
            for (size_t i = 0; i < s.size(); ++i) {
                s[i] = (1 + i % 9) * 0.0007f;
                b[i] = -(int(i % 31) * 0.009f);
            }
            Matrix m_f32{{packed.data(), packed.size() / 4, 3},
                         {reinterpret_cast<uint8_t*>(s.data()), s.size(), 2},
                         {reinterpret_cast<uint8_t*>(b.data()), b.size(), 2},
                         rows, cols, 8, 1};
            gpu::Projection vk(rt);
            vk.build(m_f32);
            for (int pass = 0; pass < 3; ++pass) {
                for (int i = 0; i < cols; ++i) x[i] = std::sin((i + pass * 47) * 0.013f);
                check(nn::accurate(m_f32.run(x), vk.run(x)), "Q8 F32 matvec mismatch");
            }
            std::vector<uint16_t> sb, bb;
            fill_bf16(sb, s);
            fill_bf16(bb, b);
            Matrix m_bf16{{packed.data(), packed.size() / 4, 3},
                          {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                          {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                          rows, cols, 8, 1};
            gpu::Projection vk_bf16(rt);
            vk_bf16.build(m_bf16);
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < cols; ++i) x[i] = std::cos((i + pass * 31) * 0.019f);
                check(nn::accurate(m_bf16.run(x), vk_bf16.run(x)), "Q8 BF16 matvec mismatch");
            }
            // GEMM validation
            for (int batch : {1, 3, 4, 7, 16}) {
                V X(size_t(batch) * cols), ref(size_t(batch) * rows);
                for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(i * 0.017f);
                m_bf16.gemm_into(X.data(), batch, ref.data(), 0, nullptr, false);
                V got = vk_bf16.run_batch(X, batch);
                check(nn::accurate(ref, got), "Q8 GEMM mismatch batch=" + std::to_string(batch));
            }
            double cpu_us = nn::median([&] { return m_bf16.run(x); });
            double gpu_us = nn::median([&] { return vk_bf16.run(x); });
            printf("Vulkan Q8 validation passed (GPU %.1f us vs CPU %.1f us)\n", gpu_us, cpu_us);
        }

        // 2. Validate Q2 matvec + GEMM (packed BF16 factors)
        {
            std::vector<uint8_t> packed(rows * cols / 4);
            V s(rows * cols / 64), b(s.size()), x(cols);
            for (size_t i = 0; i < packed.size(); ++i) packed[i] = uint8_t((i * 53 + i / 16) & 0xFF);
            for (size_t i = 0; i < s.size(); ++i) {
                s[i] = (1 + i % 11) * 0.008f;
                b[i] = -(int(i % 19) * 0.012f);
            }
            std::vector<uint16_t> sb, bb;
            fill_bf16(sb, s);
            fill_bf16(bb, b);
            Matrix m2{{packed.data(), packed.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                      {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                      rows, cols, 2, 1};
            gpu::Projection vk2(rt);
            vk2.build(m2);
            for (int pass = 0; pass < 3; ++pass) {
                for (int i = 0; i < cols; ++i) x[i] = std::sin((i + pass * 29) * 0.011f);
                check(nn::accurate(m2.run(x), vk2.run(x)), "Q2 BF16 matvec mismatch");
            }
            for (int batch : {1, 3, 4, 7, 16}) {
                V X(size_t(batch) * cols), ref(size_t(batch) * rows);
                for (size_t i = 0; i < X.size(); ++i) X[i] = std::cos(i * 0.023f);
                m2.gemm_into(X.data(), batch, ref.data(), 0, nullptr, false);
                V got = vk2.run_batch(X, batch);
                check(nn::accurate(ref, got), "Q2 GEMM mismatch batch=" + std::to_string(batch));
            }
            double cpu_us = nn::median([&] { return m2.run(x); });
            double gpu_us = nn::median([&] { return vk2.run(x); });
            printf("Vulkan Q2 validation passed (GPU %.1f us vs CPU %.1f us)\n", gpu_us, cpu_us);

            // 3. Fused silu_mul
            V g(1024), u(1024), ref_g(1024);
            for (int i = 0; i < 1024; ++i) {
                g[i] = std::sin(i * 0.1f) * 3.f;
                u[i] = std::cos(i * 0.07f) * 2.f;
                ref_g[i] = silu(g[i]) * u[i];
            }
            rt.run_fused_silu_mul(g.data(), u.data(), 1024);
            check(nn::accurate(ref_g, g), "Vulkan fused silu_mul mismatch");
            puts("Vulkan fused silu_mul validation passed");

            // 4. Async fused expert (gate+up -> silu_mul -> down)
            std::vector<uint8_t> p_down(cols * rows / 4);
            for (size_t i = 0; i < p_down.size(); ++i) p_down[i] = uint8_t((i * 29 + 7) & 0xFF);
            Matrix md{{p_down.data(), p_down.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                      {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                      cols, rows, 2, 1};
            auto gm_d = rt.upload_matrix(md, true, false);
            V cpu_g = m2.run(x), cpu_u = m2.run(x);
            for (int i = 0; i < rows; ++i) cpu_g[i] = silu(cpu_g[i]) * cpu_u[i];
            V cpu_y = md.run(cpu_g);
            V gpu_y(cols);
            auto ab = rt.submit_expert_async(vk2.mat, vk2.mat, gm_d, x.data(), cols, gpu_y.data());
            rt.wait_batch(ab);
            check(nn::accurate(cpu_y, gpu_y), "Vulkan async expert mismatch");
            puts("Vulkan async fused expert validation passed");
        }

        // 5. Multi-chunk matrix (>2 chunks) validation
        {
            constexpr int cr = 259, cc = 128; // non-multiple of 4 rows!
            std::vector<uint8_t> pk(cr * cc);
            V sc(cr * cc / 64), bi(sc.size()), xv(cc);
            for (size_t i = 0; i < pk.size(); ++i) pk[i] = uint8_t((i * 41 + 3) % 253);
            for (size_t i = 0; i < sc.size(); ++i) { sc[i] = 0.002f; bi[i] = -0.1f; }
            for (int i = 0; i < cc; ++i) xv[i] = std::sin(i * 0.13f);
            Matrix mc{{pk.data(), pk.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sc.data()), sc.size(), 2},
                      {reinterpret_cast<uint8_t*>(bi.data()), bi.size(), 2},
                      cr, cc, 8, 1};
            auto gm = rt.upload_matrix(mc, true, false);
            V got(cr);
            rt.run_matvec(gm, xv.data(), got.data());
            check(nn::accurate(mc.run(xv), got), "Vulkan tail-row Q8 mismatch");
            puts("Vulkan tail-row & multi-feature validation passed");
        }

        // 6. Small-K (cols=256) Q8 & Q2 matvec + GEMM validation
        {
            static_assert(gpu::Runtime::kMaxDispatchRows == 16384u, "watchdog row cap mismatch");
            constexpr int sr = 131, sc_cols = 256; // cols < 1024 and non-multiple-of-4 rows
            std::vector<uint8_t> pk8(sr * sc_cols), pk2(sr * sc_cols / 4);
            V sc(sr * sc_cols / 64), bi(sc.size()), x256(sc_cols);
            for (size_t i = 0; i < pk8.size(); ++i) pk8[i] = uint8_t((i * 37 + 11) % 251);
            for (size_t i = 0; i < pk2.size(); ++i) pk2[i] = uint8_t((i * 73 + 5) & 0xFF);
            for (size_t i = 0; i < sc.size(); ++i) {
                sc[i] = (1 + i % 7) * 0.003f;
                bi[i] = -(int(i % 13) * 0.01f);
            }
            for (int i = 0; i < sc_cols; ++i) x256[i] = std::sin(i * 0.09f) * 1.5f;
            std::vector<uint16_t> sb, bb;
            fill_bf16(sb, sc);
            fill_bf16(bb, bi);
            Matrix m8{{pk8.data(), pk8.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                      {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                      sr, sc_cols, 8, 1};
            Matrix m2{{pk2.data(), pk2.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                      {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                      sr, sc_cols, 2, 1};
            auto gm8 = rt.upload_matrix(m8, true, false);
            auto gm2 = rt.upload_matrix(m2, true, false);
            V y8(sr), y2(sr);
            rt.run_matvec(gm8, x256.data(), y8.data());
            rt.run_matvec(gm2, x256.data(), y2.data());
            check(nn::accurate(m8.run(x256), y8), "Vulkan cols=256 Q8 matvec mismatch");
            check(nn::accurate(m2.run(x256), y2), "Vulkan cols=256 Q2 matvec mismatch");
            V Xb(size_t(5) * sc_cols), ref8(size_t(5) * sr), got8(size_t(5) * sr);
            V ref2(size_t(5) * sr), got2(size_t(5) * sr);
            for (size_t i = 0; i < Xb.size(); ++i) Xb[i] = std::cos(i * 0.07f);
            m8.gemm_into(Xb.data(), 5, ref8.data(), 0, nullptr, false);
            m2.gemm_into(Xb.data(), 5, ref2.data(), 0, nullptr, false);
            rt.run_gemm(gm8, Xb.data(), 5, got8.data());
            rt.run_gemm(gm2, Xb.data(), 5, got2.data());
            check(nn::accurate(ref8, got8), "Vulkan cols=256 Q8 GEMM mismatch");
            check(nn::accurate(ref2, got2), "Vulkan cols=256 Q2 GEMM mismatch");
            puts("Vulkan cols=256 small-K validation passed");
        }

        // 7. Fused Hyper-Connection mix (rank==R with inject_opt AND rank==R+H fused modes)
        {
            constexpr int H = 4, D = 64, HD = H * D, R = 64;
            std::vector<uint8_t> p_down_r(R * HD), p_down_rh((R + H) * HD), p_inj(H * HD), p_up(HD * R);
            V s_d(R * HD / 64), b_d(s_d.size());
            V s_drh((R + H) * HD / 64), b_drh(s_drh.size());
            V s_i(H * HD / 64), b_i(s_i.size());
            V s_u(HD * R / 64), b_u(s_u.size());
            V u_vec(HD);
            for (size_t i = 0; i < p_down_r.size(); ++i) p_down_r[i] = uint8_t((i * 19 + 3) % 251);
            for (size_t i = 0; i < p_down_rh.size(); ++i) p_down_rh[i] = uint8_t((i * 23 + 7) % 251);
            for (size_t i = 0; i < p_inj.size(); ++i) p_inj[i] = uint8_t((i * 31 + 1) % 251);
            for (size_t i = 0; i < p_up.size(); ++i) p_up[i] = uint8_t((i * 13 + 5) % 251);
            for (size_t i = 0; i < s_d.size(); ++i) { s_d[i] = 0.0012f; b_d[i] = -0.05f; }
            for (size_t i = 0; i < s_drh.size(); ++i) { s_drh[i] = 0.0015f; b_drh[i] = -0.04f; }
            for (size_t i = 0; i < s_i.size(); ++i) { s_i[i] = 0.0018f; b_i[i] = -0.06f; }
            for (size_t i = 0; i < s_u.size(); ++i) { s_u[i] = 0.0011f; b_u[i] = -0.03f; }
            for (int i = 0; i < HD; ++i) u_vec[i] = std::sin(i * 0.05f) * 2.0f;

            Matrix m_down_r{{p_down_r.data(), p_down_r.size() / 4, 3},
                            {reinterpret_cast<uint8_t*>(s_d.data()), s_d.size(), 2},
                            {reinterpret_cast<uint8_t*>(b_d.data()), b_d.size(), 2},
                            R, HD, 8, 1};
            Matrix m_down_rh{{p_down_rh.data(), p_down_rh.size() / 4, 3},
                             {reinterpret_cast<uint8_t*>(s_drh.data()), s_drh.size(), 2},
                             {reinterpret_cast<uint8_t*>(b_drh.data()), b_drh.size(), 2},
                             R + H, HD, 8, 1};
            Matrix m_inj{{p_inj.data(), p_inj.size() / 4, 3},
                         {reinterpret_cast<uint8_t*>(s_i.data()), s_i.size(), 2},
                         {reinterpret_cast<uint8_t*>(b_i.data()), b_i.size(), 2},
                         H, HD, 8, 1};
            Matrix m_up{{p_up.data(), p_up.size() / 4, 3},
                        {reinterpret_cast<uint8_t*>(s_u.data()), s_u.size(), 2},
                        {reinterpret_cast<uint8_t*>(b_u.data()), b_u.size(), 2},
                        HD, R, 8, 1};

            auto gm_down_r = rt.upload_matrix(m_down_r, true, false);
            auto gm_down_rh = rt.upload_matrix(m_down_rh, true, false);
            auto gm_inj = rt.upload_matrix(m_inj, true, false);
            auto gm_up = rt.upload_matrix(m_up, true, false);

            // Mode A: rank == R with separate inject_opt
            V ref_z = m_down_r.run(u_vec);
            for (int i = 0; i < R; ++i) ref_z[i] = silu(ref_z[i] / float(H));
            V ref_gate_a = m_up.run(ref_z);
            V ref_inj_a = m_inj.run(u_vec);
            V got_gate_a(HD), got_inj_a(H);
            auto ab_a = rt.submit_hc_mix_async(gm_down_r, &gm_inj, gm_up, u_vec.data(),
                                               HD, R, H, got_gate_a.data(), got_inj_a.data());
            rt.wait_batch(ab_a);
            check(nn::accurate(ref_gate_a, got_gate_a), "HC mix (rank==R) gate mismatch");
            check(nn::accurate(ref_inj_a, got_inj_a), "HC mix (rank==R) raw inject mismatch");

            // Mode B: rank == R + H fused down+inject
            V ref_zrh = m_down_rh.run(u_vec);
            V ref_inj_b(ref_zrh.begin() + R, ref_zrh.end()); // raw logits BEFORE sigmoid
            V ref_zb(R);
            for (int i = 0; i < R; ++i) ref_zb[i] = silu(ref_zrh[i] / float(H));
            V ref_gate_b = m_up.run(ref_zb);
            V got_gate_b(HD), got_inj_b(H);
            auto ab_b = rt.submit_hc_mix_async(gm_down_rh, nullptr, gm_up, u_vec.data(),
                                               HD, R, H, got_gate_b.data(), got_inj_b.data());
            rt.wait_batch(ab_b);
            check(nn::accurate(ref_gate_b, got_gate_b), "HC mix (rank==R+H) gate mismatch");
            check(nn::accurate(ref_inj_b, got_inj_b), "HC mix (rank==R+H) raw inject mismatch");

            // Mode C: rank == R without inject_opt / inject_out
            V got_gate_c(HD);
            auto ab_c = rt.submit_hc_mix_async(gm_down_r, nullptr, gm_up, u_vec.data(),
                                               HD, R, H, got_gate_c.data(), nullptr);
            rt.wait_batch(ab_c);
            check(nn::accurate(ref_gate_a, got_gate_c), "HC mix (no inject) gate mismatch");
            puts("Vulkan fused HC mix validation passed (rank==R, rank==R+H, no-inject)");
        }

        // 8. 2-hit ExpertCache admission + trim_expert_cache validation
        {
            constexpr int n_exp = 8, er = 64, ec = 256;
            const size_t total_rows = size_t(n_exp) * er;
            std::vector<uint8_t> pg(total_rows * ec / 4), pu(total_rows * ec / 4), pd(total_rows * ec / 4);
            V sc(total_rows * ec / 64), bi(sc.size());
            for (size_t i = 0; i < pg.size(); ++i) {
                pg[i] = uint8_t((i * 17 + 1) & 0xFF);
                pu[i] = uint8_t((i * 29 + 3) & 0xFF);
                pd[i] = uint8_t((i * 43 + 7) & 0xFF);
            }
            for (size_t i = 0; i < sc.size(); ++i) { sc[i] = 0.004f; bi[i] = -0.02f; }
            std::vector<uint16_t> sb, bb;
            fill_bf16(sb, sc);
            fill_bf16(bb, bi);
            Matrix mg{{pg.data(), pg.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                      {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                      er, ec, 2, 1};
            Matrix mu{{pu.data(), pu.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                      {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                      er, ec, 2, 1};
            Matrix md{{pd.data(), pd.size() / 4, 3},
                      {reinterpret_cast<uint8_t*>(sb.data()), sb.size(), 0},
                      {reinterpret_cast<uint8_t*>(bb.data()), bb.size(), 0},
                      er, ec, 2, 1};
            check(rt.init_expert_cache(mg, md, 1024ull * 1024ull), "init_expert_cache failed");

            // First access without force_admit -> skipped (not admitted)
            const uint64_t k0 = 100, k1 = 101, k2 = 102;
            check(!rt.expert_cache_contains(k0), "unexpected pre-cached k0");
            check(rt.expert_cache_get(k0, mg, mu, md, 0, false) == nullptr, "k0 admitted on 1st hit");
            check(!rt.expert_cache_contains(k0), "k0 should not be indexed after 1st hit");
            check(rt.expert_cache.admission_skips == 1, "expected admission_skips == 1");

            // Second access -> admitted!
            check(rt.expert_cache_get(k0, mg, mu, md, 0, false) != nullptr, "k0 not admitted on 2nd hit");
            check(rt.expert_cache_contains(k0), "k0 should be indexed after 2nd hit");

            // Third access -> cache hit!
            uint64_t prev_hits = rt.expert_cache.hits;
            check(rt.expert_cache_get(k0, mg, mu, md, 0, false) != nullptr, "k0 hit failed");
            check(rt.expert_cache.hits == prev_hits + 1, "hits did not increment");

            // force_admit == true -> admitted on 1st access!
            check(rt.expert_cache_get(k1, mg, mu, md, 1, true) != nullptr, "k1 force_admit failed");
            check(rt.expert_cache_contains(k1), "k1 should be indexed after force_admit");

            // Pre-recording two accesses enables admission on next get
            rt.expert_cache_record_access(k2);
            rt.expert_cache_record_access(k2);
            check(rt.expert_cache_get(k2, mg, mu, md, 2, false) != nullptr, "k2 pre-recorded admit failed");
            check(rt.expert_cache_contains(k2), "k2 should be indexed");

            // Trim to 2 slots keeps MRU (k2, k1) and evicts LRU (k0)
            rt.trim_expert_cache(2);
            check(rt.expert_cache.index.size() == 2, "trim(2) wrong size");
            check(!rt.expert_cache_contains(k0), "trim(2) should evict LRU k0");
            check(rt.expert_cache_contains(k1) && rt.expert_cache_contains(k2), "trim(2) dropped MRU");

            // Trim to 0 clears everything cleanly and allows re-admission
            rt.trim_expert_cache(0);
            check(rt.expert_cache.index.empty(), "trim(0) did not clear index");
            check(rt.expert_cache.freq.empty(), "trim(0) did not clear freq");
            check(rt.expert_cache_get(k0, mg, mu, md, 0, true) != nullptr, "re-admit after trim(0) failed");
            check(rt.expert_cache_contains(k0), "k0 should be indexed after re-admit");
            puts("Vulkan 2-hit ExpertCache admission & trim validation passed");
        }

        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "GPU check failed: %s\n", e.what());
        return 1;
    }
}
