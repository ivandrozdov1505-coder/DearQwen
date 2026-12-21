#include "../src/math.hpp"
#include "../src/sysmon.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static double rms_rel(const V& ref, const V& got) {
    double err = 0.0, mag = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = double(ref[i]) - double(got[i]);
        err += d * d;
        mag += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(err / (mag + 1e-12));
}

int main() {
    // 1. IEEE-754 half & bfloat16 conversion tests
    {
        float vals[] = {0.f, -0.f, 1.f, -1.f, 0.5f, 3.140625f, -0.0001f, 123.5f, 65504.f};
        for (float v : vals) {
            float h = f16_to_f32(f32_to_f16(v));
            float rel = std::fabs(v) > 1e-3f ? std::fabs(h - v) / std::fabs(v) : std::fabs(h - v);
            assert(rel < 2e-3f);
            float b = bf16_to_f32(f32_to_bf16(v));
            float brel = std::fabs(v) > 1e-3f ? std::fabs(b - v) / std::fabs(v) : std::fabs(b - v);
            assert(brel < 1e-2f);
        }
        // Check subnormal f16
        float sub = f16_to_f32(0x0001u);
        assert(sub > 0.f && std::fabs(sub - 5.9604645e-8f) < 1e-10f);
    }

    // 2. Exact Q2 / Q8 unpack & matvec (original test)
    for (int bits : {2, 8}) {
        constexpr int n = 128, rows = 2, banks = 2;
        uint8_t bytes[n * rows * banks] = {};
        float scales[8], biases[8];
        V x(n), expected(n * rows * banks), row(n);
        for (int i = 0; i < 8; i++) {
            scales[i] = (i + 1) / 64.f;
            biases[i] = -i / 32.f;
        }
        for (int i = 0; i < n; i++) x[i] = (i % 7 - 3) * .125f;
        for (int i = 0; i < int(expected.size()); ++i) {
            unsigned q = (i * 17 + 3) % (1 << bits);
            bytes[i * bits / 8] |= uint8_t(q << ((i * bits) % 8));
            expected[i] = q * scales[i / 64] + biases[i / 64];
        }
        Matrix m{{bytes, expected.size() * bits / 32, 3},
                 {reinterpret_cast<uint8_t*>(scales), 8, 2},
                 {reinterpret_cast<uint8_t*>(biases), 8, 2},
                 rows, n, bits, banks};
        for (int b = 0; b < banks; b++) {
            V y = m.run(x, b);
            for (int r = 0; r < rows; r++) {
                m.unpack(b * rows + r, row.data());
                double sum = 0;
                for (int j = 0; j < n; j++) {
                    assert(row[j] == expected[(b * rows + r) * n + j]);
                    sum += row[j] * x[j];
                }
                assert(std::fabs(y[r] - sum) < 1e-4);
            }
        }
    }

    // 3. SDOT quantized path accuracy (< 0.5% RMS) & 4-row + tail-row coverage
    ThreadPool pool(4);
    for (int bits : {2, 8}) {
        constexpr int rows = 131, cols = 512, banks = 2; // non-multiple of 4 rows!
        size_t total = size_t(rows) * cols * banks;
        std::vector<uint8_t> pk(total * bits / 8, 0);
        V sc(total / 64), bi(total / 64), x(cols);
        for (size_t i = 0; i < sc.size(); ++i) {
            sc[i] = (bits == 2 ? 0.05f : 0.002f) * float(1 + (i % 7));
            bi[i] = -(bits == 2 ? 0.075f : 0.25f) * float(1 + (i % 5));
        }
        for (size_t i = 0; i < total; ++i) {
            unsigned q = unsigned((i * 29 + i / 17 + 5) % (size_t(1) << bits));
            pk[i * bits / 8] |= uint8_t(q << ((i * bits) % 8));
        }
        for (int j = 0; j < cols; ++j) x[j] = std::sin(j * 0.037f) + 0.3f * std::cos(j * 0.11f);
        Matrix m{{pk.data(), total * bits / 32, 3},
                 {reinterpret_cast<uint8_t*>(sc.data()), sc.size(), 2},
                 {reinterpret_cast<uint8_t*>(bi.data()), bi.size(), 2},
                 rows, cols, bits, banks};
        QuantizedVec qv;
        for (int bank = 0; bank < banks; ++bank) {
            V ref(rows), got(rows);
            m.run_into(x.data(), ref.data(), bank, &pool);
            m.run_sdot_into(x.data(), got.data(), bank, &pool, qv, true);
            double err = rms_rel(ref, got);
            if (err >= 0.005) {
                fprintf(stderr, "FAIL: bits=%d bank=%d SDOT rms_rel=%.6f\n", bits, bank, err);
                return 1;
            }
            // 4. Batched GEMM vs single-token exact matvec
            for (int batch : {1, 3, 4, 7, 16}) {
                V X(size_t(batch) * cols), Y(size_t(batch) * rows);
                for (size_t k = 0; k < X.size(); ++k) X[k] = std::sin(k * 0.019f);
                m.gemm_into(X.data(), batch, Y.data(), bank, &pool, false);
                for (int t = 0; t < batch; ++t) {
                    V rt(rows);
                    m.run_into(X.data() + size_t(t) * cols, rt.data(), bank, nullptr);
                    double gerr = rms_rel(rt, V(Y.begin() + size_t(t) * rows, Y.begin() + size_t(t + 1) * rows));
                    assert(gerr < 1e-5);
                }
            }
        }
    }

    // 5. ThreadPool parallel_for across thread counts
    for (int th : {1, 2, 4, 6}) {
        pool.set_threads(th);
        std::vector<int> out(1024, 0);
        pool.parallel_for(1024, [&](int b, int e) {
            for (int i = b; i < e; ++i) out[i] = i * 3 + 1;
        }, 17);
        for (int i = 0; i < 1024; ++i) assert(out[i] == i * 3 + 1);
    }

    // 6. Sysmon smoke check
    auto st = sysmon::read_stats();
    size_t budget = sysmon::compute_gpu_budget_bytes(0);
    assert(budget >= 64ull * 1024 * 1024);
    (void)st;

    printf("math-test passed (ISA: %s, cores: %d)\n", cpu_isa_string().c_str(), cpu_features().cores);
    return 0;
}
