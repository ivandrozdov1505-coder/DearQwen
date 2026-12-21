#pragma once
#include "cpu_features.hpp"
#include "threadpool.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(DEARQWEN_HAVE_I8MM) && defined(__aarch64__)
extern "C" {
void dq_i8mm_q8_gemm_2x2(
    const uint8_t* w0, const uint8_t* w1,
    const float* s0, const float* b0,
    const float* s1, const float* b1,
    const int8_t* x0, const int8_t* x1,
    const float* xs0, const float* sum0,
    const float* xs1, const float* sum1,
    int cols, float out[4]);
void dq_i8mm_q2_gemm_2x2(
    const uint8_t* w0, const uint8_t* w1,
    const float* s0, const float* b0,
    const float* s1, const float* b1,
    const int8_t* xq0, const int8_t* xq1,
    const float* xs0, const float* sum0,
    const float* xs1, const float* sum1,
    int cols, float out[4]);
}
#endif

using V = std::vector<float>;
using S = std::string;

inline void check(bool valid, const S& message) {
    if (!valid) throw std::runtime_error(message);
}

// IEEE-754 binary16 <-> binary32 helpers (hardware _Float16 when available, exact bit fallback otherwise).
inline float f16_to_f32(uint16_t h) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 f;
    std::memcpy(&f, &h, 2);
    return float(f);
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
#endif
}

inline uint16_t f32_to_f16(float f) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
#else
    uint32_t bits = std::bit_cast<uint32_t>(f);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        if (mant & 0x00001000u) mant += 0x00002000u;
        return uint16_t(sign | (mant >> 13));
    }
    if (exp >= 31) {
        if ((bits & 0x7F800000u) == 0x7F800000u && mant) return uint16_t(sign | 0x7E00u);
        return uint16_t(sign | 0x7C00u);
    }
    if ((mant & 0x00001000u) && ((mant & 0x00002000u) || (mant & 0x00000FFFu))) {
        mant += 0x00001000u;
        if (mant & 0x00800000u) {
            mant = 0;
            if (++exp >= 31) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
#endif
}

inline float bf16_to_f32(uint16_t u) {
    return std::bit_cast<float>(uint32_t(u) << 16);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

// Exact OCP FP8 E4M3FN lookup table (NaN encodings 0x7F/0xFF map to 0.f).
inline constexpr std::array<float, 256> make_fp8_e4m3_lut() {
    constexpr float exp_pow[16] = {
        1.f / 64.f,
        1.f / 64.f, 1.f / 32.f, 1.f / 16.f, 1.f / 8.f,
        1.f / 4.f,  1.f / 2.f,  1.f,        2.f,
        4.f,        8.f,        16.f,       32.f,
        64.f,       128.f,      256.f
    };
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
        uint8_t b = uint8_t(i);
        if ((b & 0x7Fu) == 0x7Fu) {
            t[i] = 0.f;
            continue;
        }
        float sign = (b & 0x80u) ? -1.f : 1.f;
        int e = (b >> 3) & 0xF;
        int m = b & 0x7;
        if (e == 0) {
            t[i] = sign * (float(m) * (1.f / 8.f)) * (1.f / 64.f);
        } else {
            t[i] = sign * (1.f + float(m) * (1.f / 8.f)) * exp_pow[e];
        }
    }
    return t;
}

inline float fp8_e4m3_to_f32(uint8_t b) {
    static constexpr std::array<float, 256> kLut = make_fp8_e4m3_lut();
    return kLut[b];
}

// Exact OCP FP4 E2M1 tables (MLX U32 packing: low nibble = even col, high nibble = odd col).
inline constexpr float FP4_E2M1[16] = {
    0.f,  0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
   -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};
inline constexpr int8_t FP4_E2M1_X2[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline float sigmoid(float x) {
    if (std::isnan(x)) return 0.5f;
    if (x >= 80.f) return 1.f;
    if (x <= -80.f) return 0.f;
    return 1.f / (1.f + std::exp(-x));
}

// Fast accurate sigmoid using range-reduced degree-5 polynomial exp (< 1e-5 abs err across [-inf, inf]).
inline float fast_sigmoid_f32(float x) {
    if (std::isnan(x)) return 0.5f;
    if (x >= 80.f) return 1.f;
    if (x <= -80.f) return 0.f;
    float z = -x;
    float t = z * 1.4426950408889634f; // log2(e)
    float kf = std::floor(t + 0.5f);
    int k = int(kf);
    float u = (t - kf) * 0.6931471805599453f; // ln(2), |u| <= 0.3466
    float p = 1.f + u * (1.f + u * (0.5f + u * (0.16666667f + u * (0.041666668f + u * 0.008333334f))));
    float pow2k = std::bit_cast<float>(uint32_t(k + 127) << 23);
    return 1.f / (1.f + p * pow2k);
}

#if defined(__aarch64__)
inline float32x4_t fast_sigmoid_f32x4(float32x4_t x) {
    const float32x4_t v_lo = vdupq_n_f32(-80.f);
    const float32x4_t v_hi = vdupq_n_f32(80.f);
    const float32x4_t v_zero = vdupq_n_f32(0.f);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_one = vdupq_n_f32(1.f);
    const float32x4_t v_log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t v_ln2 = vdupq_n_f32(0.6931471805599453f);
    const float32x4_t v_c3 = vdupq_n_f32(0.16666667f);
    const float32x4_t v_c4 = vdupq_n_f32(0.041666668f);
    const float32x4_t v_c5 = vdupq_n_f32(0.008333334f);
    const int32x4_t v_bias = vdupq_n_s32(127);
    uint32x4_t is_valid = vceqq_f32(x, x);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, v_lo), v_hi);
    float32x4_t t = vmulq_f32(vnegq_f32(xc), v_log2e);
    int32x4_t ki = vcvtnq_s32_f32(t);
    float32x4_t kf = vcvtq_f32_s32(ki);
    float32x4_t u_r = vmulq_f32(vsubq_f32(t, kf), v_ln2);
    float32x4_t p = vfmaq_f32(v_c4, u_r, v_c5);
    p = vfmaq_f32(v_c3, u_r, p);
    p = vfmaq_f32(v_half, u_r, p);
    p = vfmaq_f32(v_one, u_r, p);
    p = vfmaq_f32(v_one, u_r, p);
    float32x4_t pow2k = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, v_bias), 23));
    float32x4_t denom = vaddq_f32(v_one, vmulq_f32(p, pow2k));
    float32x4_t sig = vdivq_f32(v_one, denom);
    sig = vbslq_f32(vcgeq_f32(x, v_hi), v_one, sig);
    sig = vbslq_f32(vcleq_f32(x, v_lo), v_zero, sig);
    sig = vbslq_f32(is_valid, sig, v_half);
    return sig;
}
#endif

inline float fast_silu_f32(float x) {
    if (std::isnan(x)) return 0.f;
    if (x <= -80.f) return 0.f;
    if (x >= 80.f) return x;
    return x * fast_sigmoid_f32(x);
}

inline void sigmoid_add_mul(float* dst, const float* gate, const float* u, float scale, int n) {
#if defined(__aarch64__)
    const float32x4_t v_scale = vdupq_n_f32(scale);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t sig = fast_sigmoid_f32x4(vld1q_f32(gate + j));
        float32x4_t uv = vmulq_f32(vld1q_f32(u + j), v_scale);
        vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), sig, uv));
    }
    for (; j < n; ++j) {
        dst[j] += fast_sigmoid_f32(gate[j]) * u[j] * scale;
    }
#else
    for (int j = 0; j < n; ++j) {
        dst[j] += fast_sigmoid_f32(gate[j]) * u[j] * scale;
    }
#endif
}

inline void fast_silu_inplace(float* x, int n) {
#if defined(__aarch64__)
    const float32x4_t v_lo = vdupq_n_f32(-80.f);
    const float32x4_t v_hi = vdupq_n_f32(80.f);
    const float32x4_t v_zero = vdupq_n_f32(0.f);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t xv = vld1q_f32(x + j);
        float32x4_t r = vmulq_f32(xv, fast_sigmoid_f32x4(xv));
        r = vbslq_f32(vcgeq_f32(xv, v_hi), xv, r);
        r = vbslq_f32(vcleq_f32(xv, v_lo), v_zero, r);
        r = vbslq_f32(vceqq_f32(xv, xv), r, v_zero);
        vst1q_f32(x + j, r);
    }
    for (; j < n; ++j) x[j] = fast_silu_f32(x[j]);
#else
    for (int j = 0; j < n; ++j) x[j] = fast_silu_f32(x[j]);
#endif
}

inline void fast_silu_mul_inplace(float* g, const float* u, int n) {
#if defined(__aarch64__)
    const float32x4_t v_lo = vdupq_n_f32(-80.f);
    const float32x4_t v_hi = vdupq_n_f32(80.f);
    const float32x4_t v_zero = vdupq_n_f32(0.f);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t gv = vld1q_f32(g + j);
        float32x4_t r = vmulq_f32(gv, fast_sigmoid_f32x4(gv));
        r = vbslq_f32(vcgeq_f32(gv, v_hi), gv, r);
        r = vbslq_f32(vcleq_f32(gv, v_lo), v_zero, r);
        r = vbslq_f32(vceqq_f32(gv, gv), r, v_zero);
        vst1q_f32(g + j, vmulq_f32(r, vld1q_f32(u + j)));
    }
    for (; j < n; ++j) g[j] = fast_silu_f32(g[j]) * u[j];
#else
    for (int j = 0; j < n; ++j) g[j] = fast_silu_f32(g[j]) * u[j];
#endif
}

inline void fast_sigmoid_mul_inplace(float* out, const float* z, int n) {
#if defined(__aarch64__)
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t sig = fast_sigmoid_f32x4(vld1q_f32(z + j));
        vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), sig));
    }
    for (; j < n; ++j) out[j] *= fast_sigmoid_f32(z[j]);
#else
    for (int j = 0; j < n; ++j) out[j] *= fast_sigmoid_f32(z[j]);
#endif
}

inline void axpy_f32(float* dst, float alpha, const float* src, int n) {
#if defined(__aarch64__)
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        vst1q_f32(dst + j, vfmaq_n_f32(vld1q_f32(dst + j), vld1q_f32(src + j), alpha));
        vst1q_f32(dst + j + 4, vfmaq_n_f32(vld1q_f32(dst + j + 4), vld1q_f32(src + j + 4), alpha));
    }
    for (; j + 4 <= n; j += 4) {
        vst1q_f32(dst + j, vfmaq_n_f32(vld1q_f32(dst + j), vld1q_f32(src + j), alpha));
    }
    for (; j < n; ++j) dst[j] += alpha * src[j];
#else
    for (int j = 0; j < n; ++j) dst[j] += alpha * src[j];
#endif
}
inline float silu(float x) {
    if (std::isnan(x)) return 0.f;
    if (x <= -80.f) return 0.f;
    if (x >= 80.f) return x;
    return x * sigmoid(x);
}

inline float softcap_f32(float x, float beta) {
    if (std::isnan(x)) return 0.f;
    return beta > 0.f ? beta * std::tanh(x / beta) : x;
}

inline float situ_f32(float x, float beta) {
    if (std::isnan(x)) return 0.f;
    if (x <= -80.f) return 0.f;
    float c = beta > 0.f ? beta * std::tanh(x / beta) : x;
    if (x >= 80.f) return c;
    return c * sigmoid(x);
}

inline float dot(const float* a, const float* b, int n) {
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + j), vld1q_f32(b + j));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
    }
    for (; j + 4 <= n; j += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + j), vld1q_f32(b + j));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < n; ++j) sum += a[j] * b[j];
    return sum;
#else
    float sum = 0;
    for (int j = 0; j < n; ++j) sum += a[j] * b[j];
    return sum;
#endif
}

inline float dot_f16(const float* a, const uint16_t* b, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(b + j));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + j), vcvt_f32_f16(vget_low_f16(h)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + j + 4), vcvt_high_f32_f16(h));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < n; ++j) sum += a[j] * f16_to_f32(b[j]);
    return sum;
#else
    float sum = 0;
    for (int j = 0; j < n; ++j) sum += a[j] * f16_to_f32(b[j]);
    return sum;
#endif
}

inline void axpy_f16(float* out, float alpha, const uint16_t* v, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t av = vdupq_n_f32(alpha);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(v + j));
        vst1q_f32(out + j, vfmaq_f32(vld1q_f32(out + j), av, vcvt_f32_f16(vget_low_f16(h))));
        vst1q_f32(out + j + 4, vfmaq_f32(vld1q_f32(out + j + 4), av, vcvt_high_f32_f16(h)));
    }
    for (; j < n; ++j) out[j] += alpha * f16_to_f32(v[j]);
#else
    for (int j = 0; j < n; ++j) out[j] += alpha * f16_to_f32(v[j]);
#endif
}

inline void softmax_inplace(float* x, int n) {
    if (n <= 0 || !x) return;
    float m = -std::numeric_limits<float>::infinity();
    int finite_count = 0;
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(x[i])) {
            if (x[i] > m) m = x[i];
            ++finite_count;
        }
    }
    if (finite_count == 0) {
        float u = 1.f / float(n);
        for (int i = 0; i < n; ++i) x[i] = u;
        return;
    }
    float s = 0.f;
    for (int i = 0; i < n; ++i) {
        float v = 0.f;
        if (std::isfinite(x[i])) {
            float d = x[i] - m;
            if (d > -88.f) v = std::exp(d);
            if (!std::isfinite(v)) v = 0.f;
        }
        x[i] = v;
        s += v;
    }
    if (!std::isfinite(s) || s <= 0.f) {
        float u = 1.f / float(n);
        for (int i = 0; i < n; ++i) x[i] = u;
        return;
    }
    float inv = 1.f / s;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

inline void softmax(V& x) { softmax_inplace(x.data(), int(x.size())); }

inline void normalize(float* x, int n, const float* w, float offset) {
    float scale = 1.f / std::sqrt(dot(x, x, n) / n + 1e-6f);
#if defined(__aarch64__)
    float32x4_t sv = vdupq_n_f32(scale);
    float32x4_t ov = vdupq_n_f32(offset);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t xv = vld1q_f32(x + j);
        float32x4_t wv = vaddq_f32(vld1q_f32(w + j), ov);
        vst1q_f32(x + j, vmulq_f32(vmulq_f32(xv, sv), wv));
    }
    for (; j < n; ++j) x[j] *= scale * (w[j] + offset);
#else
    for (int j = 0; j < n; ++j) x[j] *= scale * (w[j] + offset);
#endif
}

// Pre-quantized input vector for fast SDOT/I8MM group-64 dot products.
struct QuantizedVec {
    int cols = 0;
    int groups = 0;
    bool has_q2 = false;
    bool has_q4 = false;
    std::vector<float> sum_x;
    std::vector<float> x_scale;
    std::vector<int8_t> xq_lin; // linear order for Q8 / NVFP4 SDOT
    std::vector<int8_t> xq_q2;  // stride-4 deinterleaved planes (4x16 per group) for Q2 SDOT
    std::vector<int8_t> xq_q4;  // stride-2 deinterleaved planes (2x32 per group) for Affine Q4 SDOT

    void ensure(int c) {
        if (cols == c) return;
        cols = c;
        groups = c / 64;
        sum_x.resize(groups);
        x_scale.resize(groups);
        xq_lin.resize(c);
        xq_q2.resize(c);
        xq_q4.resize(c);
    }
};

inline void quantize_input(const float* x, int cols, QuantizedVec& qv,
                           bool need_q2 = true, bool need_q4 = false) {
    qv.ensure(cols);
    qv.has_q2 = need_q2;
    qv.has_q4 = need_q4;
    const int groups = cols / 64;
    for (int g = 0; g < groups; ++g) {
        const float* xg = x + g * 64;
        int8_t* ql = qv.xq_lin.data() + g * 64;
        int8_t* qq = qv.xq_q2.data() + g * 64;
        int8_t* qq4 = qv.xq_q4.data() + g * 64;
        float max_abs = 0.f;
        float s = 0.f;
#if defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(0.f);
        float32x4_t vsum = vdupq_n_f32(0.f);
        for (int j = 0; j < 64; j += 4) {
            float32x4_t v = vld1q_f32(xg + j);
            vsum = vaddq_f32(vsum, v);
            vmax = vmaxq_f32(vmax, vabsq_f32(v));
        }
        max_abs = vmaxvq_f32(vmax);
        s = vaddvq_f32(vsum);
#else
        for (int j = 0; j < 64; ++j) {
            float v = xg[j];
            s += v;
            float av = std::fabs(v);
            if (av > max_abs) max_abs = av;
        }
#endif
        qv.sum_x[g] = s;
        float scale = max_abs > 0.f ? (max_abs / 127.f) : 0.f;
        float inv = max_abs > 0.f ? (127.f / max_abs) : 0.f;
        qv.x_scale[g] = scale;
        if (max_abs == 0.f) {
            std::memset(ql, 0, 64);
            if (need_q2) std::memset(qq, 0, 64);
            if (need_q4) std::memset(qq4, 0, 64);
            continue;
        }
#if defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv);
        const int8x16_t vlo = vdupq_n_s8(-127);
        const int8x16_t vhi = vdupq_n_s8(127);
        for (int j = 0; j < 64; j += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 12), vinv));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t b = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
            b = vminq_s8(vmaxq_s8(b, vlo), vhi);
            vst1q_s8(ql + j, b);
        }
        if (need_q2) {
            int8x16x4_t d = vld4q_s8(ql);
            vst1q_s8(qq + 0, d.val[0]);
            vst1q_s8(qq + 16, d.val[1]);
            vst1q_s8(qq + 32, d.val[2]);
            vst1q_s8(qq + 48, d.val[3]);
        }
        if (need_q4) {
            int8x16x2_t d0 = vld2q_s8(ql);
            int8x16x2_t d1 = vld2q_s8(ql + 32);
            vst1q_s8(qq4 + 0, d0.val[0]);
            vst1q_s8(qq4 + 16, d1.val[0]);
            vst1q_s8(qq4 + 32, d0.val[1]);
            vst1q_s8(qq4 + 48, d1.val[1]);
        }
#else
        for (int j = 0; j < 64; ++j) {
            int q = int(std::lrintf(xg[j] * inv));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            int8_t qb = static_cast<int8_t>(q);
            ql[j] = qb;
            if (need_q2) qq[(j & 3) * 16 + (j >> 2)] = qb;
            if (need_q4) qq4[(j & 1) * 32 + (j >> 1)] = qb;
        }
#endif
    }
}

#include "gguf_quants.hpp"

// Borrowed immutable slices of memory-mapped SafeTensors. Keep mappings alive.
// C-ABI layout MUST match engine.py.
struct Array {
    const uint8_t* p{};
    size_t count{};
    int type{}; // 0=BF16, 1=F16, 2=F32, 3=packed U32, 4=OCP FP8 E4M3FN
    float at(size_t i) const {
        if (type == 0) {
            uint16_t u;
            std::memcpy(&u, p + 2 * i, 2);
            return bf16_to_f32(u);
        }
        if (type == 1) {
            uint16_t u;
            std::memcpy(&u, p + 2 * i, 2);
            return f16_to_f32(u);
        }
        if (type == 4) {
            return fp8_e4m3_to_f32(p[i]);
        }
        float f;
        std::memcpy(&f, p + 4 * i, 4);
        return f;
    }
};

// One affine group has 64 consecutive values (NVFP4: 16 values per E4M3 scale).
// Within a word the least significant bits correspond to the earliest column.
// C-ABI layout MUST match engine.py.
struct Matrix {
    Array weights, scale, bias;
    int rows{}, cols{}, bits{};
    size_t banks{};

    bool is_nvfp4() const { return bits == 4 && scale.type == 4; }
    bool is_gguf() const { return is_gguf_bits(bits); }

    size_t row_bytes() const {
        if (is_gguf()) return gguf_row_bytes(bits, cols);
        return size_t(cols) * size_t(bits) / 8;
    }

    float nvfp4_global_scale(size_t bank) const {
        if (bias.p != nullptr && bank < bias.count) {
            float gs = 1.f;
            std::memcpy(&gs, bias.p + bank * 4, 4);
            return gs;
        }
        return 1.f;
    }

    void unpack(size_t r, float* y) const {
        size_t start = r * size_t(cols);
        if (!bits) {
            for (int j = 0; j < cols; ++j) y[j] = weights.at(start + j);
            return;
        }
        if (is_gguf()) {
            const size_t rb = gguf_row_bytes(bits, cols);
            dq_gguf::unpack_row(bits, weights.p + r * rb, cols, y);
            return;
        }
        auto p = weights.p + start * size_t(bits) / 8;
        if (is_nvfp4()) {
            const float gs = nvfp4_global_scale(r / size_t(rows));
            for (int k = 0; k < cols; k += 16) {
                const size_t g16 = (start + k) / 16;
                const float s = fp8_e4m3_to_f32(scale.p[g16]) * gs;
                const uint8_t* pg = p + k / 2;
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = pg[j];
                    y[k + 2 * j + 0] = FP4_E2M1[byte & 0xFu] * s;
                    y[k + 2 * j + 1] = FP4_E2M1[byte >> 4] * s;
                }
            }
            return;
        }
        for (int k = 0; k < cols; k += 64) {
            auto g = (start + k) / 64;
            float a = scale.at(g), b = bias.at(g);
            if (bits == 8) {
                for (int j = 0; j < 64; ++j) y[k + j] = a * p[k + j] + b;
            } else if (bits == 4) {
                const uint8_t* pg = p + k / 2;
                for (int j = 0; j < 32; ++j) {
                    uint8_t byte = pg[j];
                    y[k + 2 * j + 0] = a * float(byte & 0xFu) + b;
                    y[k + 2 * j + 1] = a * float(byte >> 4) + b;
                }
            } else {
                const uint8_t* pg = p + k / 4;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = pg[j];
                    y[k + 4 * j + 0] = a * (byte & 3u) + b;
                    y[k + 4 * j + 1] = a * ((byte >> 2) & 3u) + b;
                    y[k + 4 * j + 2] = a * ((byte >> 4) & 3u) + b;
                    y[k + 4 * j + 3] = a * ((byte >> 6) & 3u) + b;
                }
            }
        }
    }

    // Exact FP32 dot product (matches unpack() reference closely).
    float product(size_t r, const float* x) const {
        size_t start = r * size_t(cols);
        float sum = 0;
        if (!bits) {
            if (weights.type == 2) {
                return dot(reinterpret_cast<const float*>(weights.p) + start, x, cols);
            }
            if (weights.type == 1) {
                return dot_f16(x, reinterpret_cast<const uint16_t*>(weights.p) + start, cols);
            }
            for (int i = 0; i < cols; ++i) sum += weights.at(start + i) * x[i];
            return sum;
        }
        if (is_gguf()) {
            const size_t rb = gguf_row_bytes(bits, cols);
            return dq_gguf::dot_f32(bits, weights.p + r * rb, cols, x);
        }
        auto p = weights.p + start * size_t(bits) / 8;
        if (is_nvfp4()) {
            const float gs = nvfp4_global_scale(r / size_t(rows));
            for (int k = 0; k < cols; k += 16) {
                const size_t g16 = (start + k) / 16;
                const float s = fp8_e4m3_to_f32(scale.p[g16]) * gs;
                const uint8_t* pg = p + k / 2;
                float wdot = 0.f;
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = pg[j];
                    wdot += FP4_E2M1[byte & 0xFu] * x[k + 2 * j + 0] +
                            FP4_E2M1[byte >> 4] * x[k + 2 * j + 1];
                }
                sum += s * wdot;
            }
            return sum;
        }
        for (int k = 0; k < cols; k += 64) {
            auto g = (start + k) / 64;
            float a = scale.at(g), b = bias.at(g);
#if defined(__aarch64__)
            float32x4_t acc = vdupq_n_f32(0);
            float32x4_t xsum = vdupq_n_f32(0);
            if (bits == 2) {
                const uint8_t* pg = p + k / 4;
                for (int j = 0; j < 64; j += 4) {
                    uint32_t bv = pg[j / 4];
                    float32x4_t xv = vld1q_f32(x + k + j);
                    xsum = vaddq_f32(xsum, xv);
                    float wf[4] = {
                        float(bv & 3u),
                        float((bv >> 2) & 3u),
                        float((bv >> 4) & 3u),
                        float((bv >> 6) & 3u),
                    };
                    acc = vfmaq_f32(acc, vld1q_f32(wf), xv);
                }
            } else if (bits == 4) {
                const uint8_t* pg = p + k / 2;
                for (int j = 0; j < 64; j += 8) {
                    uint32_t b0 = pg[j / 2 + 0], b1 = pg[j / 2 + 1];
                    uint32_t b2 = pg[j / 2 + 2], b3 = pg[j / 2 + 3];
                    float32x4_t x0 = vld1q_f32(x + k + j);
                    float32x4_t x1 = vld1q_f32(x + k + j + 4);
                    xsum = vaddq_f32(xsum, vaddq_f32(x0, x1));
                    float wf0[4] = {float(b0 & 0xFu), float(b0 >> 4), float(b1 & 0xFu), float(b1 >> 4)};
                    float wf1[4] = {float(b2 & 0xFu), float(b2 >> 4), float(b3 & 0xFu), float(b3 >> 4)};
                    acc = vfmaq_f32(acc, vld1q_f32(wf0), x0);
                    acc = vfmaq_f32(acc, vld1q_f32(wf1), x1);
                }
            } else {
                const uint8_t* pg = p + k;
                for (int j = 0; j < 64; j += 8) {
                    uint8x8_t bytes = vld1_u8(pg + j);
                    uint16x8_t u16 = vmovl_u8(bytes);
                    float32x4_t x0 = vld1q_f32(x + k + j);
                    float32x4_t x1 = vld1q_f32(x + k + j + 4);
                    xsum = vaddq_f32(xsum, vaddq_f32(x0, x1));
                    acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))), x0);
                    acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16))), x1);
                }
            }
            sum += a * vaddvq_f32(acc) + b * vaddvq_f32(xsum);
#else
            float wdot = 0, xsum = 0;
            if (bits == 8) {
                const uint8_t* pg = p + k;
                for (int j = 0; j < 64; ++j) {
                    float xj = x[k + j];
                    wdot += float(pg[j]) * xj;
                    xsum += xj;
                }
            } else if (bits == 4) {
                const uint8_t* pg = p + k / 2;
                for (int j = 0; j < 32; ++j) {
                    uint8_t byte = pg[j];
                    const float* xj = x + k + 2 * j;
                    wdot += float(byte & 0xFu) * xj[0] + float(byte >> 4) * xj[1];
                    xsum += xj[0] + xj[1];
                }
            } else {
                const uint8_t* pg = p + k / 4;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = pg[j];
                    const float* xj = x + k + 4 * j;
                    wdot += float(byte & 3u) * xj[0] + float((byte >> 2) & 3u) * xj[1] +
                            float((byte >> 4) & 3u) * xj[2] + float((byte >> 6) & 3u) * xj[3];
                    xsum += xj[0] + xj[1] + xj[2] + xj[3];
                }
            }
            sum += a * wdot + b * xsum;
#endif
        }
        return sum;
    }

    // Portable / SDOT quantized dot product for one row (Q2, Affine Q4, NVFP4, or Q8).
    // Uses int8 activations (QuantizedVec) and exact algebraic bias factoring.
    float product_sdot(size_t r, const QuantizedVec& qv) const {
        if (is_gguf()) {
            const size_t rb = gguf_row_bytes(bits, cols);
            return dq_gguf::dot_sdot(bits, weights.p + r * rb, cols, qv);
        }
        const int groups = cols / 64;
        const size_t start = r * size_t(cols);
        const size_t gbase = start / 64;
        const uint8_t* p = weights.p + start * size_t(bits) / 8;
        float sum = 0.f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        if (bits == 8) {
            const uint8x16_t sign_mask = vdupq_n_u8(0x80);
            for (int g = 0; g < groups; ++g) {
                const uint8_t* pg = p + g * 64;
                const int8_t* xg = qv.xq_lin.data() + g * 64;
                int32x4_t d = vdupq_n_s32(0);
                d = vdotq_s32(d, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 0), sign_mask)), vld1q_s8(xg + 0));
                d = vdotq_s32(d, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 16), sign_mask)), vld1q_s8(xg + 16));
                d = vdotq_s32(d, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 32), sign_mask)), vld1q_s8(xg + 32));
                d = vdotq_s32(d, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 48), sign_mask)), vld1q_s8(xg + 48));
                float a = scale.at(gbase + g);
                float b = bias.at(gbase + g);
                sum += a * qv.x_scale[g] * float(vaddvq_s32(d)) + (128.f * a + b) * qv.sum_x[g];
            }
            return sum;
        } else if (bits == 4) {
            if (is_nvfp4()) {
                const float half_gs = 0.5f * nvfp4_global_scale(r / size_t(rows));
                const size_t gbase16 = start / 16;
                const int8x16_t lut = vld1q_s8(FP4_E2M1_X2);
                const uint8x8_t mask15 = vdup_n_u8(0x0F);
                for (int g = 0; g < groups; ++g) {
                    float gsum = 0.f;
                    for (int sg = 0; sg < 4; ++sg) {
                        uint8x8_t raw = vld1_u8(p + g * 32 + sg * 8);
                        uint8x8_t lo = vand_u8(raw, mask15);
                        uint8x8_t hi = vshr_n_u8(raw, 4);
                        uint8x16_t idx = vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi));
                        int8x16_t w = vqtbl1q_s8(lut, idx);
                        int32x4_t d = vdotq_s32(vdupq_n_s32(0), w, vld1q_s8(qv.xq_lin.data() + g * 64 + sg * 16));
                        gsum += fp8_e4m3_to_f32(scale.p[gbase16 + size_t(g) * 4 + size_t(sg)]) * float(vaddvq_s32(d));
                    }
                    sum += half_gs * qv.x_scale[g] * gsum;
                }
                return sum;
            } else {
                const uint8x16_t mask15 = vdupq_n_u8(0x0F);
                for (int g = 0; g < groups; ++g) {
                    uint8x16_t raw0 = vld1q_u8(p + g * 32);
                    uint8x16_t raw1 = vld1q_u8(p + g * 32 + 16);
                    const int8_t* xg = qv.xq_q4.data() + g * 64;
                    int32x4_t d = vdupq_n_s32(0);
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(raw0, mask15)), vld1q_s8(xg + 0));
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(raw1, mask15)), vld1q_s8(xg + 16));
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), vld1q_s8(xg + 32));
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), vld1q_s8(xg + 48));
                    float a = scale.at(gbase + g);
                    float b = bias.at(gbase + g);
                    sum += a * qv.x_scale[g] * float(vaddvq_s32(d)) + b * qv.sum_x[g];
                }
                return sum;
            }
        } else {
            const uint8x16_t mask3 = vdupq_n_u8(3);
            for (int g = 0; g < groups; ++g) {
                uint8x16_t raw = vld1q_u8(p + g * 16);
                const int8_t* xg = qv.xq_q2.data() + g * 64;
                int32x4_t d = vdupq_n_s32(0);
                d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(raw, mask3)), vld1q_s8(xg + 0));
                d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), mask3)), vld1q_s8(xg + 16));
                d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), mask3)), vld1q_s8(xg + 32));
                d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), vld1q_s8(xg + 48));
                float a = scale.at(gbase + g);
                float b = bias.at(gbase + g);
                sum += a * qv.x_scale[g] * float(vaddvq_s32(d)) + b * qv.sum_x[g];
            }
            return sum;
        }
#else
        if (bits == 8) {
            for (int g = 0; g < groups; ++g) {
                const uint8_t* pg = p + g * 64;
                const int8_t* xg = qv.xq_lin.data() + g * 64;
                int32_t d = 0;
                for (int j = 0; j < 64; ++j) {
                    int8_t w = static_cast<int8_t>(pg[j] ^ 0x80u);
                    d += int32_t(w) * int32_t(xg[j]);
                }
                float a = scale.at(gbase + g);
                float b = bias.at(gbase + g);
                sum += a * qv.x_scale[g] * float(d) + (128.f * a + b) * qv.sum_x[g];
            }
        } else if (bits == 4) {
            if (is_nvfp4()) {
                const float half_gs = 0.5f * nvfp4_global_scale(r / size_t(rows));
                const size_t gbase16 = start / 16;
                for (int g = 0; g < groups; ++g) {
                    float gsum = 0.f;
                    for (int sg = 0; sg < 4; ++sg) {
                        const uint8_t* pg = p + g * 32 + sg * 8;
                        const int8_t* xg = qv.xq_lin.data() + g * 64 + sg * 16;
                        int32_t d = 0;
                        for (int j = 0; j < 8; ++j) {
                            uint8_t byte = pg[j];
                            d += int32_t(FP4_E2M1_X2[byte & 0xFu]) * int32_t(xg[2 * j + 0]);
                            d += int32_t(FP4_E2M1_X2[byte >> 4]) * int32_t(xg[2 * j + 1]);
                        }
                        gsum += fp8_e4m3_to_f32(scale.p[gbase16 + size_t(g) * 4 + size_t(sg)]) * float(d);
                    }
                    sum += half_gs * qv.x_scale[g] * gsum;
                }
            } else {
                for (int g = 0; g < groups; ++g) {
                    const uint8_t* pg = p + g * 32;
                    const int8_t* xg = qv.xq_q4.data() + g * 64;
                    int32_t d = 0;
                    for (int j = 0; j < 32; ++j) {
                        uint8_t byte = pg[j];
                        d += int32_t(byte & 0xFu) * int32_t(xg[0 + j]);
                        d += int32_t(byte >> 4) * int32_t(xg[32 + j]);
                    }
                    float a = scale.at(gbase + g);
                    float b = bias.at(gbase + g);
                    sum += a * qv.x_scale[g] * float(d) + b * qv.sum_x[g];
                }
            }
        } else {
            for (int g = 0; g < groups; ++g) {
                const uint8_t* pg = p + g * 16;
                const int8_t* xg = qv.xq_q2.data() + g * 64;
                int32_t d = 0;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = pg[j];
                    d += int32_t(byte & 3u) * int32_t(xg[0 + j]);
                    d += int32_t((byte >> 2) & 3u) * int32_t(xg[16 + j]);
                    d += int32_t((byte >> 4) & 3u) * int32_t(xg[32 + j]);
                    d += int32_t((byte >> 6) & 3u) * int32_t(xg[48 + j]);
                }
                float a = scale.at(gbase + g);
                float b = bias.at(gbase + g);
                sum += a * qv.x_scale[g] * float(d) + b * qv.sum_x[g];
            }
        }
        return sum;
#endif
    }

    // 4-row simultaneous SDOT kernel (reuses loaded xq vectors across 4 rows!).
    void product_sdot_4rows(size_t r0, const QuantizedVec& qv, float out[4]) const {
        if (is_gguf()) {
            const size_t rb = gguf_row_bytes(bits, cols);
            dq_gguf::dot_4rows_sdot(bits, weights.p + r0 * rb, rb, cols, qv, out);
            return;
        }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const int groups = cols / 64;
        const size_t row_bytes = size_t(cols) * size_t(bits) / 8;
        const uint8_t* wp[4] = {
            weights.p + (r0 + 0) * row_bytes,
            weights.p + (r0 + 1) * row_bytes,
            weights.p + (r0 + 2) * row_bytes,
            weights.p + (r0 + 3) * row_bytes,
        };
        const size_t gb[4] = {
            (r0 + 0) * size_t(groups),
            (r0 + 1) * size_t(groups),
            (r0 + 2) * size_t(groups),
            (r0 + 3) * size_t(groups),
        };
        const bool bf16_sb = (scale.type == 0 && bias.type == 0);
        auto load_4_bf16 = [](const uint8_t* ptr, size_t g0, size_t g1, size_t g2, size_t g3) -> float32x4_t {
            uint16_t u[4];
            std::memcpy(&u[0], ptr + 2 * g0, 2);
            std::memcpy(&u[1], ptr + 2 * g1, 2);
            std::memcpy(&u[2], ptr + 2 * g2, 2);
            std::memcpy(&u[3], ptr + 2 * g3, 2);
            return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(u)), 16));
        };
        float32x4_t acc_v = vdupq_n_f32(0.f);
        if (bits == 8) {
            const uint8x16_t sign_mask = vdupq_n_u8(0x80);
            const float32x4_t v128 = vdupq_n_f32(128.f);
            for (int g = 0; g < groups; ++g) {
#if defined(__clang__) || defined(__GNUC__)
                if (g + 2 < groups) {
                    const size_t pf_off = size_t(g + 2) * 64;
                    __builtin_prefetch(wp[0] + pf_off, 0, 1);
                    __builtin_prefetch(wp[1] + pf_off, 0, 1);
                    __builtin_prefetch(wp[2] + pf_off, 0, 1);
                    __builtin_prefetch(wp[3] + pf_off, 0, 1);
                }
#endif
                const int8_t* xg = qv.xq_lin.data() + g * 64;
                int8x16_t x0 = vld1q_s8(xg + 0);
                int8x16_t x1 = vld1q_s8(xg + 16);
                int8x16_t x2 = vld1q_s8(xg + 32);
                int8x16_t x3 = vld1q_s8(xg + 48);
                // Issue all 4 row vdot chains before pairwise horizontal reduction (4x ILP).
                const uint8_t* p0 = wp[0] + g * 64;
                const uint8_t* p1 = wp[1] + g * 64;
                const uint8_t* p2 = wp[2] + g * 64;
                const uint8_t* p3 = wp[3] + g * 64;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p0 + 0), sign_mask)), x0);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p1 + 0), sign_mask)), x0);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p2 + 0), sign_mask)), x0);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p3 + 0), sign_mask)), x0);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p0 + 16), sign_mask)), x1);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p1 + 16), sign_mask)), x1);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p2 + 16), sign_mask)), x1);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p3 + 16), sign_mask)), x1);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p0 + 32), sign_mask)), x2);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p1 + 32), sign_mask)), x2);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p2 + 32), sign_mask)), x2);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p3 + 32), sign_mask)), x2);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p0 + 48), sign_mask)), x3);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p1 + 48), sign_mask)), x3);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p2 + 48), sign_mask)), x3);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p3 + 48), sign_mask)), x3);
                int32x4_t d01 = vpaddq_s32(d0, d1);
                int32x4_t d23 = vpaddq_s32(d2, d3);
                int32x4_t d0123 = vpaddq_s32(d01, d23);
                float32x4_t df = vcvtq_f32_s32(d0123);
                float32x4_t va, vb;
                if (bf16_sb) {
                    va = load_4_bf16(scale.p, gb[0] + g, gb[1] + g, gb[2] + g, gb[3] + g);
                    vb = load_4_bf16(bias.p, gb[0] + g, gb[1] + g, gb[2] + g, gb[3] + g);
                } else {
                    float af[4] = {
                        scale.at(gb[0] + g), scale.at(gb[1] + g),
                        scale.at(gb[2] + g), scale.at(gb[3] + g)
                    };
                    float bf[4] = {
                        bias.at(gb[0] + g), bias.at(gb[1] + g),
                        bias.at(gb[2] + g), bias.at(gb[3] + g)
                    };
                    va = vld1q_f32(af);
                    vb = vld1q_f32(bf);
                }
                acc_v = vfmaq_f32(acc_v, vmulq_n_f32(va, qv.x_scale[g]), df);
                acc_v = vfmaq_n_f32(acc_v, vfmaq_f32(vb, va, v128), qv.sum_x[g]);
            }
        } else if (bits == 4) {
            if (is_nvfp4()) {
                const int groups16 = cols / 16;
                const size_t gb16[4] = {
                    (r0 + 0) * size_t(groups16),
                    (r0 + 1) * size_t(groups16),
                    (r0 + 2) * size_t(groups16),
                    (r0 + 3) * size_t(groups16),
                };
                const float half_gs = 0.5f * nvfp4_global_scale(r0 / size_t(rows));
                const int8x16_t lut = vld1q_s8(FP4_E2M1_X2);
                const uint8x8_t mask15 = vdup_n_u8(0x0F);
                auto decode_16 = [&](const uint8_t* ptr) -> int8x16_t {
                    uint8x8_t raw = vld1_u8(ptr);
                    uint8x8_t lo = vand_u8(raw, mask15);
                    uint8x8_t hi = vshr_n_u8(raw, 4);
                    uint8x16_t idx = vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi));
                    return vqtbl1q_s8(lut, idx);
                };
                for (int g = 0; g < groups; ++g) {
#if defined(__clang__) || defined(__GNUC__)
                    if (g + 2 < groups) {
                        const size_t pf_off = size_t(g + 2) * 32;
                        __builtin_prefetch(wp[0] + pf_off, 0, 1);
                        __builtin_prefetch(wp[1] + pf_off, 0, 1);
                        __builtin_prefetch(wp[2] + pf_off, 0, 1);
                        __builtin_prefetch(wp[3] + pf_off, 0, 1);
                    }
#endif
                    float32x4_t gsum = vdupq_n_f32(0.f);
                    for (int sg = 0; sg < 4; ++sg) {
                        int8x16_t xv = vld1q_s8(qv.xq_lin.data() + g * 64 + sg * 16);
                        const size_t off = size_t(g) * 32 + size_t(sg) * 8;
                        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), decode_16(wp[0] + off), xv);
                        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), decode_16(wp[1] + off), xv);
                        int32x4_t d2 = vdotq_s32(vdupq_n_s32(0), decode_16(wp[2] + off), xv);
                        int32x4_t d3 = vdotq_s32(vdupq_n_s32(0), decode_16(wp[3] + off), xv);
                        int32x4_t d0123 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                        const size_t g16 = size_t(g) * 4 + size_t(sg);
                        float sf[4] = {
                            fp8_e4m3_to_f32(scale.p[gb16[0] + g16]),
                            fp8_e4m3_to_f32(scale.p[gb16[1] + g16]),
                            fp8_e4m3_to_f32(scale.p[gb16[2] + g16]),
                            fp8_e4m3_to_f32(scale.p[gb16[3] + g16]),
                        };
                        gsum = vfmaq_f32(gsum, vld1q_f32(sf), vcvtq_f32_s32(d0123));
                    }
                    acc_v = vfmaq_n_f32(acc_v, gsum, half_gs * qv.x_scale[g]);
                }
            } else {
                const uint8x16_t mask15 = vdupq_n_u8(0x0F);
                for (int g = 0; g < groups; ++g) {
#if defined(__clang__) || defined(__GNUC__)
                    if (g + 2 < groups) {
                        const size_t pf_off = size_t(g + 2) * 32;
                        __builtin_prefetch(wp[0] + pf_off, 0, 1);
                        __builtin_prefetch(wp[1] + pf_off, 0, 1);
                        __builtin_prefetch(wp[2] + pf_off, 0, 1);
                        __builtin_prefetch(wp[3] + pf_off, 0, 1);
                    }
#endif
                    const int8_t* xg = qv.xq_q4.data() + g * 64;
                    int8x16_t x0 = vld1q_s8(xg + 0);
                    int8x16_t x1 = vld1q_s8(xg + 16);
                    int8x16_t x2 = vld1q_s8(xg + 32);
                    int8x16_t x3 = vld1q_s8(xg + 48);
                    const size_t off = size_t(g) * 32;
                    uint8x16_t a0 = vld1q_u8(wp[0] + off);
                    uint8x16_t a1 = vld1q_u8(wp[1] + off);
                    uint8x16_t a2 = vld1q_u8(wp[2] + off);
                    uint8x16_t a3 = vld1q_u8(wp[3] + off);
                    uint8x16_t b0 = vld1q_u8(wp[0] + off + 16);
                    uint8x16_t b1 = vld1q_u8(wp[1] + off + 16);
                    uint8x16_t b2 = vld1q_u8(wp[2] + off + 16);
                    uint8x16_t b3 = vld1q_u8(wp[3] + off + 16);
                    int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                    int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                    d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(a0, mask15)), x0);
                    d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vandq_u8(a1, mask15)), x0);
                    d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vandq_u8(a2, mask15)), x0);
                    d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vandq_u8(a3, mask15)), x0);
                    d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(b0, mask15)), x1);
                    d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vandq_u8(b1, mask15)), x1);
                    d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vandq_u8(b2, mask15)), x1);
                    d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vandq_u8(b3, mask15)), x1);
                    d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), x2);
                    d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), x2);
                    d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vshrq_n_u8(a2, 4)), x2);
                    d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vshrq_n_u8(a3, 4)), x2);
                    d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), x3);
                    d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), x3);
                    d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), x3);
                    d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), x3);
                    int32x4_t d01 = vpaddq_s32(d0, d1);
                    int32x4_t d23 = vpaddq_s32(d2, d3);
                    float32x4_t df = vcvtq_f32_s32(vpaddq_s32(d01, d23));
                    float32x4_t va, vb;
                    if (bf16_sb) {
                        va = load_4_bf16(scale.p, gb[0] + g, gb[1] + g, gb[2] + g, gb[3] + g);
                        vb = load_4_bf16(bias.p, gb[0] + g, gb[1] + g, gb[2] + g, gb[3] + g);
                    } else {
                        float af[4] = {
                            scale.at(gb[0] + g), scale.at(gb[1] + g),
                            scale.at(gb[2] + g), scale.at(gb[3] + g)
                        };
                        float bf[4] = {
                            bias.at(gb[0] + g), bias.at(gb[1] + g),
                            bias.at(gb[2] + g), bias.at(gb[3] + g)
                        };
                        va = vld1q_f32(af);
                        vb = vld1q_f32(bf);
                    }
                    acc_v = vfmaq_f32(acc_v, vmulq_n_f32(va, qv.x_scale[g]), df);
                    acc_v = vfmaq_n_f32(acc_v, vb, qv.sum_x[g]);
                }
            }
        } else {
            const uint8x16_t mask3 = vdupq_n_u8(3);
            for (int g = 0; g < groups; ++g) {
#if defined(__clang__) || defined(__GNUC__)
                if (g + 2 < groups) {
                    const size_t pf_off = size_t(g + 2) * 16;
                    __builtin_prefetch(wp[0] + pf_off, 0, 1);
                    __builtin_prefetch(wp[1] + pf_off, 0, 1);
                    __builtin_prefetch(wp[2] + pf_off, 0, 1);
                    __builtin_prefetch(wp[3] + pf_off, 0, 1);
                }
#endif
                const int8_t* xg = qv.xq_q2.data() + g * 64;
                int8x16_t x0 = vld1q_s8(xg + 0);
                int8x16_t x1 = vld1q_s8(xg + 16);
                int8x16_t x2 = vld1q_s8(xg + 32);
                int8x16_t x3 = vld1q_s8(xg + 48);
                uint8x16_t r0 = vld1q_u8(wp[0] + g * 16);
                uint8x16_t r1 = vld1q_u8(wp[1] + g * 16);
                uint8x16_t r2 = vld1q_u8(wp[2] + g * 16);
                uint8x16_t r3 = vld1q_u8(wp[3] + g * 16);
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(r0, mask3)), x0);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vandq_u8(r1, mask3)), x0);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vandq_u8(r2, mask3)), x0);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vandq_u8(r3, mask3)), x0);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), mask3)), x1);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), mask3)), x1);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), mask3)), x1);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), mask3)), x1);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), mask3)), x2);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), mask3)), x2);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), mask3)), x2);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), mask3)), x2);
                d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), x3);
                d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)), x3);
                d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), x3);
                d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), x3);
                int32x4_t d01 = vpaddq_s32(d0, d1);
                int32x4_t d23 = vpaddq_s32(d2, d3);
                int32x4_t d0123 = vpaddq_s32(d01, d23);
                float32x4_t df = vcvtq_f32_s32(d0123);
                float32x4_t va, vb;
                if (bf16_sb) {
                    va = load_4_bf16(scale.p, gb[0] + g, gb[1] + g, gb[2] + g, gb[3] + g);
                    vb = load_4_bf16(bias.p, gb[0] + g, gb[1] + g, gb[2] + g, gb[3] + g);
                } else {
                    float af[4] = {
                        scale.at(gb[0] + g), scale.at(gb[1] + g),
                        scale.at(gb[2] + g), scale.at(gb[3] + g)
                    };
                    float bf[4] = {
                        bias.at(gb[0] + g), bias.at(gb[1] + g),
                        bias.at(gb[2] + g), bias.at(gb[3] + g)
                    };
                    va = vld1q_f32(af);
                    vb = vld1q_f32(bf);
                }
                acc_v = vfmaq_f32(acc_v, vmulq_n_f32(va, qv.x_scale[g]), df);
                acc_v = vfmaq_n_f32(acc_v, vb, qv.sum_x[g]);
            }
        }
        vst1q_f32(out, acc_v);
#else
        for (int r = 0; r < 4; ++r) out[r] = product_sdot(r0 + r, qv);
#endif
    }

    // Exact matvec into caller-provided buffer (no allocations).
    void run_into(const float* x, float* y, size_t bank = 0, ThreadPool* pool = nullptr) const {
        check(bank < banks, "matrix bank overflow");
        const size_t base = bank * size_t(rows);
        auto work = [&](int begin, int end) {
            for (int i = begin; i < end; ++i) y[i] = product(base + i, x);
        };
        if (pool && rows >= 64) {
            pool->parallel_for(rows, work, std::max(4, rows / (pool->threads() * 4)));
        } else {
            work(0, rows);
        }
    }

    // Fast matvec using SDOT quantized path on ARM64 (or when force_sdot=true for testing).
    void run_sdot_into(const float* x, float* y, size_t bank, ThreadPool* pool, QuantizedVec& qv,
                       bool force_sdot = false) const {
        check(bank < banks, "matrix bank overflow");
        if (!bits || (!force_sdot && !cpu_features().dotprod)) {
            run_into(x, y, bank, pool);
            return;
        }
        quantize_input(x, cols, qv, bits == 2 || bits == DQ_GGUF_Q2_0, bits == 4 && !is_nvfp4());
        run_sdot_prequant_into(qv, y, bank, pool);
    }

    void run_sdot_range(const QuantizedVec& qv, float* y, size_t bank,
                        int row_begin, int row_end) const {
        check(bank < banks && bits != 0 && qv.cols == cols &&
                  ((bits != 2 && bits != DQ_GGUF_Q2_0) || qv.has_q2) &&
                  (bits != 4 || is_nvfp4() || qv.has_q4), "sdot range shape");
        if (row_begin < 0) row_begin = 0;
        if (row_end > rows) row_end = rows;
        if (row_begin >= row_end) return;
        const size_t base = bank * size_t(rows);
        int i = row_begin;
        for (; i + 4 <= row_end; i += 4) {
            float out4[4];
            product_sdot_4rows(base + i, qv, out4);
            y[i + 0] = out4[0];
            y[i + 1] = out4[1];
            y[i + 2] = out4[2];
            y[i + 3] = out4[3];
        }
        for (; i < row_end; ++i) y[i] = product_sdot(base + i, qv);
    }

    void run_sdot_prequant_into(const QuantizedVec& qv, float* y, size_t bank = 0,
                                ThreadPool* pool = nullptr) const {
        check(bank < banks && bits != 0 && qv.cols == cols &&
                  ((bits != 2 && bits != DQ_GGUF_Q2_0) || qv.has_q2) &&
                  (bits != 4 || is_nvfp4() || qv.has_q4), "sdot prequant shape");
        const size_t base = bank * size_t(rows);
        auto work = [&](int begin, int end) {
            int i = begin;
            for (; i + 4 <= end; i += 4) {
                float out4[4];
                product_sdot_4rows(base + i, qv, out4);
                y[i + 0] = out4[0];
                y[i + 1] = out4[1];
                y[i + 2] = out4[2];
                y[i + 3] = out4[3];
            }
            for (; i < end; ++i) y[i] = product_sdot(base + i, qv);
        };
        if (pool && rows >= 64) {
            pool->parallel_for(rows, work, std::max(4, (rows / (pool->threads() * 4)) & ~3));
        } else {
            work(0, rows);
        }
    }

    // Batched matrix multiply: X is [batch x cols] row-major, Y is [batch x rows] row-major.
    // Reuses unpacked weights across all tokens in the batch (major prefill speedup!).
    void gemm_into(const float* X, int batch, float* Y, size_t bank = 0,
                   ThreadPool* pool = nullptr, bool fast_q = false) const {
        check(bank < banks && batch > 0, "gemm shape / expert index");
        if (batch == 1) {
            if (fast_q && bits && cpu_features().dotprod) {
                QuantizedVec qv;
                run_sdot_into(X, Y, bank, pool, qv, false);
            } else {
                run_into(X, Y, bank, pool);
            }
            return;
        }
        const size_t base = bank * size_t(rows);
        if (fast_q && bits && (cpu_features().dotprod || cpu_features().i8mm)) {
            if (is_gguf()) {
                int be = 0, bb = 0;
                if (gguf_block_info(bits, be, bb) && cols % 64 == 0 && cols % be == 0) {
                    const bool need_q2 = (bits == DQ_GGUF_Q2_0);
                    std::vector<QuantizedVec> qvs(batch);
                    for (int t = 0; t < batch; ++t) {
                        quantize_input(X + size_t(t) * cols, cols, qvs[t], need_q2, false);
                    }
                    const size_t rb = gguf_row_bytes(bits, cols);
                    auto work = [&](int begin, int end) {
                        int r = begin;
                        for (; r + 4 <= end; r += 4) {
                            const uint8_t* rp0 = weights.p + (base + size_t(r)) * rb;
                            for (int t = 0; t < batch; ++t) {
                                float out4[4];
                                dq_gguf::dot_4rows_sdot(bits, rp0, rb, cols, qvs[t], out4);
                                float* yt = Y + size_t(t) * rows + r;
                                yt[0] = out4[0]; yt[1] = out4[1]; yt[2] = out4[2]; yt[3] = out4[3];
                            }
                        }
                        for (; r < end; ++r) {
                            const uint8_t* rp = weights.p + (base + size_t(r)) * rb;
                            for (int t = 0; t < batch; ++t) {
                                Y[size_t(t) * rows + r] = dq_gguf::dot_sdot(bits, rp, cols, qvs[t]);
                            }
                        }
                    };
                    if (pool && rows >= 32) {
                        pool->parallel_for(rows, work, std::max(4, (rows / (pool->threads() * 4)) & ~3));
                    } else {
                        work(0, rows);
                    }
                    return;
                }
            }
            const bool nvfp4 = is_nvfp4();
            std::vector<QuantizedVec> qvs(batch);
            for (int t = 0; t < batch; ++t) {
                quantize_input(X + size_t(t) * cols, cols, qvs[t], bits == 2, bits == 4 && !nvfp4);
            }
            auto work = [&](int begin, int end) {
                const int groups = cols / 64;
#if defined(DEARQWEN_HAVE_I8MM) && defined(__aarch64__)
                if (cpu_features().i8mm && (bits == 8 || bits == 2)) {
                    std::vector<float> sbuf0(groups), bbuf0(groups), sbuf1(groups), bbuf1(groups);
                    int r = begin;
                    for (; r + 2 <= end; r += 2) {
                        size_t gb0 = (base + r) * size_t(groups);
                        size_t gb1 = (base + r + 1) * size_t(groups);
                        for (int g = 0; g < groups; ++g) {
                            sbuf0[g] = scale.at(gb0 + g);
                            bbuf0[g] = bias.at(gb0 + g);
                            sbuf1[g] = scale.at(gb1 + g);
                            bbuf1[g] = bias.at(gb1 + g);
                        }
                        const uint8_t* w0 = weights.p + (base + r) * size_t(cols) * size_t(bits) / 8;
                        const uint8_t* w1 = weights.p + (base + r + 1) * size_t(cols) * size_t(bits) / 8;
                        int t = 0;
                        for (; t + 2 <= batch; t += 2) {
                            float out2x2[4];
                            if (bits == 8) {
                                dq_i8mm_q8_gemm_2x2(
                                    w0, w1, sbuf0.data(), bbuf0.data(), sbuf1.data(), bbuf1.data(),
                                    qvs[t].xq_lin.data(), qvs[t + 1].xq_lin.data(),
                                    qvs[t].x_scale.data(), qvs[t].sum_x.data(),
                                    qvs[t + 1].x_scale.data(), qvs[t + 1].sum_x.data(),
                                    cols, out2x2);
                            } else {
                                dq_i8mm_q2_gemm_2x2(
                                    w0, w1, sbuf0.data(), bbuf0.data(), sbuf1.data(), bbuf1.data(),
                                    qvs[t].xq_q2.data(), qvs[t + 1].xq_q2.data(),
                                    qvs[t].x_scale.data(), qvs[t].sum_x.data(),
                                    qvs[t + 1].x_scale.data(), qvs[t + 1].sum_x.data(),
                                    cols, out2x2);
                            }
                            Y[size_t(t) * rows + r] = out2x2[0];
                            Y[size_t(t + 1) * rows + r] = out2x2[1];
                            Y[size_t(t) * rows + r + 1] = out2x2[2];
                            Y[size_t(t + 1) * rows + r + 1] = out2x2[3];
                        }
                        if (t < batch) {
                            Y[size_t(t) * rows + r] = product_sdot(base + r, qvs[t]);
                            Y[size_t(t) * rows + r + 1] = product_sdot(base + r + 1, qvs[t]);
                        }
                    }
                    for (; r < end; ++r) {
                        for (int t = 0; t < batch; ++t) {
                            Y[size_t(t) * rows + r] = product_sdot(base + r, qvs[t]);
                        }
                    }
                    return;
                }
#endif
                // SDOT row-reuse fallback: load weight row once across all tokens in tile of 4.
                const size_t row_bytes = size_t(cols) * size_t(bits) / 8;
                const int groups16 = cols / 16;
                const float half_gs = nvfp4 ? (0.5f * nvfp4_global_scale(bank)) : 0.f;
                for (int r = begin; r < end; ++r) {
                    const uint8_t* rp = weights.p + (base + r) * row_bytes;
                    const size_t gbase = (base + r) * size_t(groups);
                    const size_t gbase16 = (base + r) * size_t(groups16);
                    for (int t0 = 0; t0 < batch; t0 += 4) {
                        int tn = std::min(4, batch - t0);
                        float acc[4] = {};
                        for (int g = 0; g < groups; ++g) {
                            float a = nvfp4 ? 0.f : scale.at(gbase + g);
                            float b = nvfp4 ? 0.f : bias.at(gbase + g);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                            if (bits == 8) {
                                const uint8x16_t sm = vdupq_n_u8(0x80);
                                const uint8_t* pg = rp + g * 64;
                                int8x16_t w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 0), sm));
                                int8x16_t w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 16), sm));
                                int8x16_t w2 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 32), sm));
                                int8x16_t w3 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(pg + 48), sm));
                                float c = 128.f * a + b;
                                for (int k = 0; k < tn; ++k) {
                                    const int8_t* xg = qvs[t0 + k].xq_lin.data() + g * 64;
                                    int32x4_t d = vdupq_n_s32(0);
                                    d = vdotq_s32(d, w0, vld1q_s8(xg + 0));
                                    d = vdotq_s32(d, w1, vld1q_s8(xg + 16));
                                    d = vdotq_s32(d, w2, vld1q_s8(xg + 32));
                                    d = vdotq_s32(d, w3, vld1q_s8(xg + 48));
                                    acc[k] += a * qvs[t0 + k].x_scale[g] * float(vaddvq_s32(d)) + c * qvs[t0 + k].sum_x[g];
                                }
                            } else if (bits == 4) {
                                if (nvfp4) {
                                    const int8x16_t lut = vld1q_s8(FP4_E2M1_X2);
                                    const uint8x8_t mask15 = vdup_n_u8(0x0F);
                                    float gsum[4] = {};
                                    for (int sg = 0; sg < 4; ++sg) {
                                        uint8x8_t raw = vld1_u8(rp + g * 32 + sg * 8);
                                        uint8x8_t lo = vand_u8(raw, mask15);
                                        uint8x8_t hi = vshr_n_u8(raw, 4);
                                        uint8x16_t idx = vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi));
                                        int8x16_t w = vqtbl1q_s8(lut, idx);
                                        float sf = fp8_e4m3_to_f32(scale.p[gbase16 + size_t(g) * 4 + size_t(sg)]);
                                        for (int k = 0; k < tn; ++k) {
                                            const int8_t* xg = qvs[t0 + k].xq_lin.data() + g * 64 + sg * 16;
                                            int32x4_t d = vdotq_s32(vdupq_n_s32(0), w, vld1q_s8(xg));
                                            gsum[k] += sf * float(vaddvq_s32(d));
                                        }
                                    }
                                    for (int k = 0; k < tn; ++k) {
                                        acc[k] += half_gs * qvs[t0 + k].x_scale[g] * gsum[k];
                                    }
                                } else {
                                    const uint8x16_t mask15 = vdupq_n_u8(0x0F);
                                    uint8x16_t raw0 = vld1q_u8(rp + g * 32);
                                    uint8x16_t raw1 = vld1q_u8(rp + g * 32 + 16);
                                    int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask15));
                                    int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask15));
                                    int8x16_t w2 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                                    int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                                    for (int k = 0; k < tn; ++k) {
                                        const int8_t* xg = qvs[t0 + k].xq_q4.data() + g * 64;
                                        int32x4_t d = vdupq_n_s32(0);
                                        d = vdotq_s32(d, w0, vld1q_s8(xg + 0));
                                        d = vdotq_s32(d, w1, vld1q_s8(xg + 16));
                                        d = vdotq_s32(d, w2, vld1q_s8(xg + 32));
                                        d = vdotq_s32(d, w3, vld1q_s8(xg + 48));
                                        acc[k] += a * qvs[t0 + k].x_scale[g] * float(vaddvq_s32(d)) + b * qvs[t0 + k].sum_x[g];
                                    }
                                }
                            } else {
                                const uint8x16_t m3 = vdupq_n_u8(3);
                                uint8x16_t raw = vld1q_u8(rp + g * 16);
                                int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m3));
                                int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3));
                                int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3));
                                int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
                                for (int k = 0; k < tn; ++k) {
                                    const int8_t* xg = qvs[t0 + k].xq_q2.data() + g * 64;
                                    int32x4_t d = vdupq_n_s32(0);
                                    d = vdotq_s32(d, w0, vld1q_s8(xg + 0));
                                    d = vdotq_s32(d, w1, vld1q_s8(xg + 16));
                                    d = vdotq_s32(d, w2, vld1q_s8(xg + 32));
                                    d = vdotq_s32(d, w3, vld1q_s8(xg + 48));
                                    acc[k] += a * qvs[t0 + k].x_scale[g] * float(vaddvq_s32(d)) + b * qvs[t0 + k].sum_x[g];
                                }
                            }
#else
                            (void)rp; (void)a; (void)b; (void)gbase16; (void)half_gs;
                            if (g == 0) {
                                for (int k = 0; k < tn; ++k) {
                                    // Only reachable when ARM64 I8MM/DOTPROD is defined.
                                    acc[k] = product_sdot(base + r, qvs[t0 + k]);
                                }
                            }
#endif
                        }
                        for (int k = 0; k < tn; ++k) Y[size_t(t0 + k) * rows + r] = acc[k];
                    }
                }
            };
            if (pool && rows >= 32) {
                pool->parallel_for(rows, work, std::max(2, rows / (pool->threads() * 4)));
            } else {
                work(0, rows);
            }
            return;
        }

        // Exact FP32 GEMM: unpack weight row ONCE into L1 cache per thread, dot against all tokens.
        auto work = [&](int begin, int end) {
            V row_buf(cols);
            for (int r = begin; r < end; ++r) {
                unpack(base + r, row_buf.data());
                for (int t = 0; t < batch; ++t) {
                    Y[size_t(t) * rows + r] = dot(row_buf.data(), X + size_t(t) * cols, cols);
                }
            }
        };
        if (pool && rows >= 32) {
            pool->parallel_for(rows, work, std::max(2, rows / (pool->threads() * 4)));
        } else {
            work(0, rows);
        }
    }

    V run(const V& x, size_t bank = 0) const {
        check(bank < banks && x.size() == size_t(cols), "matrix shape / expert index");
        V y(rows);
        run_into(x.data(), y.data(), bank, nullptr);
        return y;
    }
};

// Fuse multiple sibling quantized matvecs sharing the same QuantizedVec into ONE ThreadPool dispatch.
// Each virtual chunk is up to 4 contiguous rows of a single matrix (zero cross-matrix boundary overhead).
inline void run_multi_sdot_prequant(const QuantizedVec& qv,
                                    const Matrix* const* mats,
                                    float* const* outs,
                                    int n_mats,
                                    ThreadPool* pool) {
    if (n_mats <= 0) return;
    check(n_mats <= 8, "run_multi_sdot_prequant max mats");
    int prefix[9];
    prefix[0] = 0;
    for (int m = 0; m < n_mats; ++m) {
        const Matrix* mat = mats[m];
        check(mat != nullptr && outs[m] != nullptr && mat->bits != 0 &&
                  mat->banks == 1 && qv.cols == mat->cols &&
                  ((mat->bits != 2 && mat->bits != DQ_GGUF_Q2_0) || qv.has_q2) &&
                  (mat->bits != 4 || mat->is_nvfp4() || qv.has_q4),
              "run_multi_sdot_prequant shape");
        int chunks = (mat->rows + 3) / 4;
        prefix[m + 1] = prefix[m] + chunks;
    }
    const int total_chunks = prefix[n_mats];
    auto work = [&](int c_begin, int c_end) {
        int m = 0;
        while (m < n_mats && prefix[m + 1] <= c_begin) ++m;
        for (int c = c_begin; c < c_end; ++c) {
            while (m < n_mats && prefix[m + 1] <= c) ++m;
            const Matrix& mat = *mats[m];
            float* out = outs[m];
            int r0 = (c - prefix[m]) * 4;
            if (r0 + 4 <= mat.rows) {
                float out4[4];
                mat.product_sdot_4rows(size_t(r0), qv, out4);
                out[r0 + 0] = out4[0];
                out[r0 + 1] = out4[1];
                out[r0 + 2] = out4[2];
                out[r0 + 3] = out4[3];
            } else {
                for (int r = r0; r < mat.rows; ++r) {
                    out[r] = mat.product_sdot(size_t(r), qv);
                }
            }
        }
    };
    if (pool && total_chunks >= 16) {
        pool->parallel_for(total_chunks, work, std::max(1, total_chunks / (pool->threads() * 4)));
    } else {
        work(0, total_chunks);
    }
}
