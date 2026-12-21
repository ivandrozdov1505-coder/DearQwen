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

        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "GPU check failed: %s\n", e.what());
        return 1;
    }
}
