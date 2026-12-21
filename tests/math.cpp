#include "../src/math.hpp"
#include "../src/sysmon.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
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
            // 3b. run_sdot_range split parity vs run_sdot_prequant_into (non-multiple-of-4 splits)
            {
                V ref_pq(rows, -999.f), split_out(rows, -999.f);
                m.run_sdot_prequant_into(qv, ref_pq.data(), bank, &pool);
                m.run_sdot_range(qv, split_out.data(), bank, 0, 3);
                m.run_sdot_range(qv, split_out.data(), bank, 3, 131);
                m.run_sdot_range(qv, split_out.data(), bank, 5, 5); // empty range no-op
                for (int r = 0; r < rows; ++r) {
                    assert(std::fabs(split_out[r] - ref_pq[r]) < 1e-4f);
                }
                V split3(rows, -999.f);
                m.run_sdot_range(qv, split3.data(), bank, 0, 1);
                m.run_sdot_range(qv, split3.data(), bank, 1, 65);
                m.run_sdot_range(qv, split3.data(), bank, 65, rows);
                for (int r = 0; r < rows; ++r) {
                    assert(std::fabs(split3[r] - ref_pq[r]) < 1e-4f);
                }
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

    // 5. ThreadPool parallel_for across thread counts + adaptive spin-wait stress
    for (int th : {1, 2, 4, 6}) {
        pool.set_threads(th);
        std::vector<int> out(1024, 0);
        pool.parallel_for(1024, [&](int b, int e) {
            for (int i = b; i < e; ++i) out[i] = i * 3 + 1;
        }, 17);
        for (int i = 0; i < 1024; ++i) assert(out[i] == i * 3 + 1);

        // 200 rapid dispatches -> 10ms idle gap (forces workers to sleep) -> 200 more dispatches.
        for (int phase = 0; phase < 2; ++phase) {
            if (phase == 1) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            for (int iter = 0; iter < 200; ++iter) {
                const int n = (iter % 11 == 0) ? 34 : 257; // exercises wake_limit_ < workers_.size() too
                const int grain = (iter % 11 == 0) ? 17 : 13;
                std::vector<int> buf(n, -1);
                std::atomic<int64_t> sum{0};
                pool.parallel_for(n, [&](int b, int e) {
                    int64_t local = 0;
                    for (int i = b; i < e; ++i) {
                        int val = i + iter * 7 + phase * 1000;
                        buf[i] = val;
                        local += val;
                    }
                    sum.fetch_add(local, std::memory_order_relaxed);
                }, grain);
                int64_t expected_sum = 0;
                for (int i = 0; i < n; ++i) {
                    int exp = i + iter * 7 + phase * 1000;
                    assert(buf[i] == exp);
                    expected_sum += exp;
                }
                assert(sum.load() == expected_sum);
            }
        }
    }

    // 5b. Tight back-to-back 2-thread 2000-dispatch stress (catches epoch-skip / double-claim races)
    for (int th : {2, 4, 6}) {
        pool.set_threads(th);
        for (int iter = 0; iter < 2000; ++iter) {
            int n = (iter % 5 == 0) ? 2 : 8;
            std::atomic<int> done{0};
            pool.parallel_for(n, [&](int b, int e) {
                done.fetch_add(e - b, std::memory_order_relaxed);
            }, 1);
            assert(done.load(std::memory_order_relaxed) == n);
        }
    }

    // 6. Numerically safe sigmoid / silu / softmax on extreme, NaN, Inf inputs
    {
        constexpr float inf = std::numeric_limits<float>::infinity();
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        assert(sigmoid(0.f) == 0.5f);
        assert(sigmoid(1000.f) == 1.f);
        assert(sigmoid(-1000.f) == 0.f);
        assert(sigmoid(inf) == 1.f);
        assert(sigmoid(-inf) == 0.f);
        assert(std::isfinite(sigmoid(nan)));
        assert(sigmoid(80.f) == 1.f);
        assert(sigmoid(-80.f) == 0.f);

        assert(silu(0.f) == 0.f);
        assert(silu(-1000.f) == 0.f);
        assert(silu(-inf) == 0.f);
        assert(silu(nan) == 0.f);
        assert(std::fabs(silu(1000.f) - 1000.f) < 1e-3f);
        assert(std::isinf(silu(inf)) && silu(inf) > 0.f);
        float s1 = silu(1.5f);
        assert(std::fabs(s1 - 1.5f / (1.f + std::exp(-1.5f))) < 1e-6f);

        // fast_sigmoid_f32 accuracy (< 1e-4 across [-80, 80] + extreme/NaN/Inf)
        {
            assert(fast_sigmoid_f32(inf) == 1.f);
            assert(fast_sigmoid_f32(-inf) == 0.f);
            assert(fast_sigmoid_f32(80.f) == 1.f);
            assert(fast_sigmoid_f32(-80.f) == 0.f);
            assert(std::isfinite(fast_sigmoid_f32(nan)));
            float max_err = 0.f;
            for (int i = -800; i <= 800; ++i) {
                float x = float(i) * 0.1f;
                float err = std::fabs(fast_sigmoid_f32(x) - sigmoid(x));
                if (err > max_err) max_err = err;
            }
            if (max_err >= 1e-4f) {
                fprintf(stderr, "FAIL: fast_sigmoid_f32 max_err=%.8f\n", max_err);
                return 1;
            }
            // sigmoid_add_mul parity
            V dst(17, 0.25f), ref_dst(17, 0.25f), gate(17), u(17);
            for (int i = 0; i < 17; ++i) {
                gate[i] = (i - 8) * 1.3f;
                u[i] = std::sin(i * 0.7f);
                ref_dst[i] += sigmoid(gate[i]) * u[i] * 0.25f;
            }
            sigmoid_add_mul(dst.data(), gate.data(), u.data(), 0.25f, 17);
            for (int i = 0; i < 17; ++i) {
                assert(std::fabs(dst[i] - ref_dst[i]) < 1e-4f);
            }

            // fast_silu_inplace, fast_silu_mul_inplace, fast_sigmoid_mul_inplace, axpy_f32
            // Accuracy < 1e-4 across [-80, 80]
            {
                constexpr int M = 1601;
                V s_in(M), s_mul_g(M), s_mul_u(M), sig_out(M), sig_z(M), ax_dst(M), ax_src(M);
                V ax_ref(M);
                for (int i = 0; i < M; ++i) {
                    float x = float(i - 800) * 0.1f;
                    s_in[i] = x;
                    s_mul_g[i] = x;
                    s_mul_u[i] = std::cos(i * 0.13f);
                    sig_out[i] = std::sin(i * 0.17f);
                    sig_z[i] = x;
                    ax_dst[i] = std::sin(i * 0.05f);
                    ax_src[i] = std::cos(i * 0.09f);
                    ax_ref[i] = ax_dst[i] + (-1.75f) * ax_src[i];
                }
                fast_silu_inplace(s_in.data(), M);
                fast_silu_mul_inplace(s_mul_g.data(), s_mul_u.data(), M);
                fast_sigmoid_mul_inplace(sig_out.data(), sig_z.data(), M);
                axpy_f32(ax_dst.data(), -1.75f, ax_src.data(), M);
                for (int i = 0; i < M; ++i) {
                    float x = float(i - 800) * 0.1f;
                    float ref_silu = silu(x);
                    assert(std::fabs(s_in[i] - ref_silu) < 1e-4f);
                    assert(std::fabs(s_mul_g[i] - ref_silu * s_mul_u[i]) < 1e-4f);
                    float ref_sig_mul = std::sin(i * 0.17f) * sigmoid(x);
                    assert(std::fabs(sig_out[i] - ref_sig_mul) < 1e-4f);
                    assert(std::fabs(ax_dst[i] - ax_ref[i]) < 1e-5f);
                }
                // Note: check relative tolerance at x=80 where |x|=80
                // Edge values: NaN, +Inf, -Inf, -80, 80, 0
                float edge_vals[] = {nan, inf, -inf, -80.f, 80.f, 0.f, 1.5f, -1.5f};
                for (int len : {1, 3, 4, 7, 15, 64}) {
                    V a(len), b(len), c(len), d(len), e(len), f(len);
                    for (int i = 0; i < len; ++i) {
                        float ev = edge_vals[i % 8];
                        a[i] = ev;
                        b[i] = ev;
                        c[i] = 2.5f;
                        d[i] = 3.0f;
                        e[i] = ev;
                        f[i] = float(i) * 0.25f;
                    }
                    V f_ref = f;
                    fast_silu_inplace(a.data(), len);
                    fast_silu_mul_inplace(b.data(), c.data(), len);
                    fast_sigmoid_mul_inplace(d.data(), e.data(), len);
                    axpy_f32(f.data(), 2.0f, c.data(), len);
                    for (int i = 0; i < len; ++i) {
                        float ev = edge_vals[i % 8];
                        if (std::isnan(ev)) {
                            assert(a[i] == 0.f);
                            assert(b[i] == 0.f);
                            assert(std::fabs(d[i] - 3.0f * 0.5f) < 1e-6f);
                        } else if (ev == inf) {
                            assert(std::isinf(a[i]) && a[i] > 0.f);
                            assert(std::isinf(b[i]) && b[i] > 0.f);
                            assert(std::fabs(d[i] - 3.0f) < 1e-6f);
                        } else if (ev == -inf || ev <= -80.f) {
                            assert(a[i] == 0.f);
                            assert(b[i] == 0.f);
                            assert(d[i] == 0.f);
                        } else if (ev >= 80.f) {
                            assert(a[i] == ev);
                            assert(b[i] == ev * 2.5f);
                            assert(std::fabs(d[i] - 3.0f) < 1e-6f);
                        } else {
                            assert(std::fabs(a[i] - silu(ev)) < 1e-4f);
                            assert(std::fabs(b[i] - silu(ev) * 2.5f) < 1e-4f);
                            assert(std::fabs(d[i] - 3.0f * sigmoid(ev)) < 1e-4f);
                        }
                        assert(std::fabs(f[i] - (f_ref[i] + 5.0f)) < 1e-6f);
                    }
                }
                // Zero-length safety
                fast_silu_inplace(nullptr, 0);
                fast_silu_mul_inplace(nullptr, nullptr, 0);
                fast_sigmoid_mul_inplace(nullptr, nullptr, 0);
                axpy_f32(nullptr, 1.f, nullptr, 0);
            }
        }

        // softmax_inplace: all NaN -> uniform
        {
            float a[4] = {nan, nan, nan, nan};
            softmax_inplace(a, 4);
            for (float v : a) assert(std::isfinite(v) && std::fabs(v - 0.25f) < 1e-6f);
        }
        // softmax_inplace: all -Inf -> uniform
        {
            float a[3] = {-inf, -inf, -inf};
            softmax_inplace(a, 3);
            for (float v : a) assert(std::isfinite(v) && std::fabs(v - (1.f / 3.f)) < 1e-6f);
        }
        // softmax_inplace: masked -Inf and NaN mixed with finite
        {
            float a[4] = {0.f, -inf, nan, 0.f};
            softmax_inplace(a, 4);
            assert(std::fabs(a[0] - 0.5f) < 1e-6f);
            assert(a[1] == 0.f);
            assert(a[2] == 0.f);
            assert(std::fabs(a[3] - 0.5f) < 1e-6f);
        }
        // softmax_inplace: huge equal values
        {
            float a[3] = {10000.f, 10000.f, 10000.f};
            softmax_inplace(a, 3);
            float sum = 0.f;
            for (float v : a) {
                assert(std::isfinite(v) && std::fabs(v - (1.f / 3.f)) < 1e-6f);
                sum += v;
            }
            assert(std::fabs(sum - 1.f) < 1e-5f);
        }
        // softmax_inplace: huge negative values
        {
            float a[3] = {-10000.f, -10000.f, -10000.f};
            softmax_inplace(a, 3);
            for (float v : a) assert(std::isfinite(v) && std::fabs(v - (1.f / 3.f)) < 1e-6f);
        }
        // softmax_inplace: zero/negative length safety
        softmax_inplace(nullptr, 0);
        softmax_inplace(nullptr, -3);
        // softmax_inplace: +Inf mixed with finite -> finite, sums to 1
        {
            float a[3] = {inf, 1.f, 1.f};
            softmax_inplace(a, 3);
            float sum = a[0] + a[1] + a[2];
            for (float v : a) assert(std::isfinite(v) && v >= 0.f);
            assert(std::fabs(sum - 1.f) < 1e-5f);
        }
    }

    // 7. Sysmon smoke check
    auto st = sysmon::read_stats();
    size_t budget = sysmon::compute_gpu_budget_bytes(0);
    assert(budget >= 64ull * 1024 * 1024);
    (void)st;

    printf("math-test passed (ISA: %s, cores: %d)\n", cpu_isa_string().c_str(), cpu_features().cores);
    return 0;
}
