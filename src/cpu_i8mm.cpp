// Optional runtime-dispatched ARMv8.6-A I8MM (SMMLA) GEMM kernels.
// Compiled separately with -march=armv8.2-a+dotprod+fp16+i8mm when supported by the toolchain.
#include <cstdint>
#include <cstddef>

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>

extern "C" {

// Q8 SMMLA GEMM micro-kernel: computes 2 rows (r0, r0+1) x 2 tokens (t0, t0+1)
// using hardware vmmlaq_s32 (2x8 * 8x2 -> 2x2 int32 per instruction).
// Each group of 64 weights is split into 4 x 16-byte chunks (each chunk = two 8-element halves).
void dq_i8mm_q8_gemm_2x2(
    const uint8_t* w0, const uint8_t* w1,
    const float* s0, const float* b0,
    const float* s1, const float* b1,
    const int8_t* x0, const int8_t* x1,
    const float* xs0, const float* sum0,
    const float* xs1, const float* sum1,
    int cols, float out[4])
{
    const uint8x16_t sign_mask = vdupq_n_u8(0x80);
    float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
    const int groups = cols / 64;
    for (int g = 0; g < groups; ++g) {
        int32x4_t d = vdupq_n_s32(0); // [r0t0, r0t1, r1t0, r1t1]
        int off = g * 64;
        for (int k = 0; k < 64; k += 8) {
            uint8x8_t rw0 = veor_u8(vld1_u8(w0 + off + k), vget_low_u8(sign_mask));
            uint8x8_t rw1 = veor_u8(vld1_u8(w1 + off + k), vget_low_u8(sign_mask));
            int8x16_t lhs = vcombine_s8(vreinterpret_s8_u8(rw0), vreinterpret_s8_u8(rw1));
            int8x8_t rx0 = vld1_s8(x0 + off + k);
            int8x8_t rx1 = vld1_s8(x1 + off + k);
            int8x16_t rhs = vcombine_s8(rx0, rx1);
            d = vmmlaq_s32(d, lhs, rhs);
        }
        int32_t d00 = vgetq_lane_s32(d, 0);
        int32_t d01 = vgetq_lane_s32(d, 1);
        int32_t d10 = vgetq_lane_s32(d, 2);
        int32_t d11 = vgetq_lane_s32(d, 3);
        float a0 = s0[g], bb0 = b0[g];
        float a1 = s1[g], bb1 = b1[g];
        float c0 = 128.f * a0 + bb0;
        float c1 = 128.f * a1 + bb1;
        acc00 += a0 * xs0[g] * float(d00) + c0 * sum0[g];
        acc01 += a0 * xs1[g] * float(d01) + c0 * sum1[g];
        acc10 += a1 * xs0[g] * float(d10) + c1 * sum0[g];
        acc11 += a1 * xs1[g] * float(d11) + c1 * sum1[g];
    }
    out[0] = acc00;
    out[1] = acc01;
    out[2] = acc10;
    out[3] = acc11;
}

// Q2 SMMLA GEMM micro-kernel: computes 2 rows x 2 tokens using deinterleaved xq_q2
// (planes 0..3 x 16 bytes per 64-element group).
void dq_i8mm_q2_gemm_2x2(
    const uint8_t* w0, const uint8_t* w1,
    const float* s0, const float* b0,
    const float* s1, const float* b1,
    const int8_t* xq0, const int8_t* xq1,
    const float* xs0, const float* sum0,
    const float* xs1, const float* sum1,
    int cols, float out[4])
{
    const uint8x16_t mask3 = vdupq_n_u8(3);
    float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
    const int groups = cols / 64;
    for (int g = 0; g < groups; ++g) {
        int32x4_t d = vdupq_n_s32(0);
        uint8x16_t raw0 = vld1q_u8(w0 + g * 16);
        uint8x16_t raw1 = vld1q_u8(w1 + g * 16);
        const int8_t* xp0 = xq0 + g * 64;
        const int8_t* xp1 = xq1 + g * 64;
        for (int p = 0; p < 4; ++p) {
            uint8x16_t wp0 = (p == 0) ? vandq_u8(raw0, mask3)
                            : (p == 1) ? vandq_u8(vshrq_n_u8(raw0, 2), mask3)
                            : (p == 2) ? vandq_u8(vshrq_n_u8(raw0, 4), mask3)
                                       : vshrq_n_u8(raw0, 6);
            uint8x16_t wp1 = (p == 0) ? vandq_u8(raw1, mask3)
                            : (p == 1) ? vandq_u8(vshrq_n_u8(raw1, 2), mask3)
                            : (p == 2) ? vandq_u8(vshrq_n_u8(raw1, 4), mask3)
                                       : vshrq_n_u8(raw1, 6);
            // Low 8 elements
            int8x16_t lhs_lo = vcombine_s8(vreinterpret_s8_u8(vget_low_u8(wp0)),
                                           vreinterpret_s8_u8(vget_low_u8(wp1)));
            int8x16_t rhs_lo = vcombine_s8(vld1_s8(xp0 + p * 16), vld1_s8(xp1 + p * 16));
            d = vmmlaq_s32(d, lhs_lo, rhs_lo);
            // High 8 elements
            int8x16_t lhs_hi = vcombine_s8(vreinterpret_s8_u8(vget_high_u8(wp0)),
                                           vreinterpret_s8_u8(vget_high_u8(wp1)));
            int8x16_t rhs_hi = vcombine_s8(vld1_s8(xp0 + p * 16 + 8), vld1_s8(xp1 + p * 16 + 8));
            d = vmmlaq_s32(d, lhs_hi, rhs_hi);
        }
        float a0 = s0[g], bb0 = b0[g];
        float a1 = s1[g], bb1 = b1[g];
        acc00 += a0 * xs0[g] * float(vgetq_lane_s32(d, 0)) + bb0 * sum0[g];
        acc01 += a0 * xs1[g] * float(vgetq_lane_s32(d, 1)) + bb0 * sum1[g];
        acc10 += a1 * xs0[g] * float(vgetq_lane_s32(d, 2)) + bb1 * sum0[g];
        acc11 += a1 * xs1[g] * float(vgetq_lane_s32(d, 3)) + bb1 * sum1[g];
    }
    out[0] = acc00;
    out[1] = acc01;
    out[2] = acc10;
    out[3] = acc11;
}

}  // extern "C"

#endif
