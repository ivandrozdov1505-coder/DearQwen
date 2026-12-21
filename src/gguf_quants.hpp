#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Forward declaration from math.hpp (included after f16_to_f32 / QuantizedVec).
struct QuantizedVec;
inline float f16_to_f32(uint16_t h);

// Internal Matrix::bits tags for native zero-copy GGUF quantized formats.
enum DqGgufQuant : int {
    DQ_GGUF_Q8_0    = 108, // block 32,  34 bytes (fp16 d + int8 qs[32])
    DQ_GGUF_Q4_K    = 112, // block 256, 144 bytes
    DQ_GGUF_Q6_K    = 114, // block 256, 210 bytes
    DQ_GGUF_IQ2_XXS = 116, // block 256, 66 bytes
    DQ_GGUF_IQ4_NL  = 120, // block 32,  18 bytes
    DQ_GGUF_Q2_0    = 142, // block 64,  18 bytes (fp16 d + uint8 qs[16])
};

inline bool is_gguf_bits(int bits) {
    return bits == DQ_GGUF_Q8_0 || bits == DQ_GGUF_Q4_K || bits == DQ_GGUF_Q6_K ||
           bits == DQ_GGUF_IQ2_XXS || bits == DQ_GGUF_IQ4_NL || bits == DQ_GGUF_Q2_0;
}

inline bool gguf_block_info(int bits, int& block_elems, int& block_bytes) {
    switch (bits) {
        case DQ_GGUF_Q8_0:    block_elems = 32;  block_bytes = 34;  return true;
        case DQ_GGUF_Q4_K:    block_elems = 256; block_bytes = 144; return true;
        case DQ_GGUF_Q6_K:    block_elems = 256; block_bytes = 210; return true;
        case DQ_GGUF_IQ2_XXS: block_elems = 256; block_bytes = 66;  return true;
        case DQ_GGUF_IQ4_NL:  block_elems = 32;  block_bytes = 18;  return true;
        case DQ_GGUF_Q2_0:    block_elems = 64;  block_bytes = 18;  return true;
        default:              block_elems = 0;   block_bytes = 0;   return false;
    }
}

inline size_t gguf_row_bytes(int bits, int cols) {
    int be = 0, bb = 0;
    if (!gguf_block_info(bits, be, bb) || cols <= 0 || (cols % be) != 0) return 0;
    return size_t(cols / be) * size_t(bb);
}

namespace dq_gguf {

inline uint16_t read_u16_le(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float read_f16_le(const uint8_t* p) {
    return f16_to_f32(read_u16_le(p));
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = uint8_t((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline constexpr std::array<uint8_t, 128> make_ksigns_iq2xs() {
    std::array<uint8_t, 128> t{};
    for (int i = 0; i < 128; ++i) {
        int parity = 0;
        for (int b = 0; b < 7; ++b) parity ^= (i >> b) & 1;
        t[i] = uint8_t(i | (parity << 7));
    }
    return t;
}

inline constexpr std::array<uint8_t, 128> KSIGNS_IQ2XS = make_ksigns_iq2xs();

// Standard 256-entry 8-byte grid codebook for IQ2_XXS (bytes in {8, 25, 43}).
inline constexpr uint64_t IQ2XXS_GRID[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

inline void unpack_row(int bits, const uint8_t* rp, int cols, float* y) {
    switch (bits) {
        case DQ_GGUF_Q8_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 34;
                const float d = read_f16_le(blk);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) y[i * 32 + j] = d * float(qs[j]);
            }
            return;
        }
        case DQ_GGUF_Q2_0: {
            const int nb = cols / 64;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 18;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 64; ++j) {
                    const uint8_t q = uint8_t((qs[j >> 2] >> ((j & 3) * 2)) & 3u);
                    y[i * 64 + j] = float(int(q) - 1) * d;
                }
            }
            return;
        }
        case DQ_GGUF_IQ4_NL: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 18;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    y[i * 32 + j + 0]  = d * float(KVALUES_IQ4NL[qs[j] & 0xFu]);
                    y[i * 32 + j + 16] = d * float(KVALUES_IQ4NL[qs[j] >> 4]);
                }
            }
            return;
        }
        case DQ_GGUF_IQ2_XXS: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 66;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint32_t aux0 = read_u32_le(qs + 8 * ib32);
                    const uint32_t aux1 = read_u32_le(qs + 8 * ib32 + 4);
                    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
                    float* yo = y + i * 256 + ib32 * 32;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t g = IQ2XXS_GRID[(aux0 >> (8 * l)) & 0xFFu];
                        const uint8_t s = KSIGNS_IQ2XS[(aux1 >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            const float mag = float((g >> (8 * j)) & 0xFFu);
                            yo[l * 8 + j] = (s & (1u << j)) ? (-db * mag) : (db * mag);
                        }
                    }
                }
            }
            return;
        }
        case DQ_GGUF_Q4_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 144;
                const float d = read_f16_le(blk);
                const float dmin = read_f16_le(blk + 2);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                float* yo = y + i * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(is + 0, scales, sc0, m0);
                    get_scale_min_k4(is + 1, scales, sc1, m1);
                    const float d1 = d * float(sc0), min1 = dmin * float(m0);
                    const float d2 = d * float(sc1), min2 = dmin * float(m1);
                    for (int l = 0; l < 32; ++l) yo[l]      = d1 * float(q[l] & 0xFu) - min1;
                    for (int l = 0; l < 32; ++l) yo[l + 32] = d2 * float(q[l] >> 4)   - min2;
                    yo += 64;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case DQ_GGUF_Q6_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = read_f16_le(blk + 208);
                float* yo = y + i * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = int8_t(((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                        const int8_t q2 = int8_t(((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                        const int8_t q3 = int8_t(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32);
                        const int8_t q4 = int8_t(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32);
                        yo[l +  0] = d * float(sc[is + 0]) * float(q1);
                        yo[l + 32] = d * float(sc[is + 2]) * float(q2);
                        yo[l + 64] = d * float(sc[is + 4]) * float(q3);
                        yo[l + 96] = d * float(sc[is + 6]) * float(q4);
                    }
                    yo += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            std::fill_n(y, cols, 0.f);
            return;
    }
}

inline float dot_f32(int bits, const uint8_t* rp, int cols, const float* x) {
    float sum = 0.f;
    switch (bits) {
        case DQ_GGUF_Q8_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 34;
                const float d = read_f16_le(blk);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const float* xi = x + i * 32;
                float bsum = 0.f;
                for (int j = 0; j < 32; ++j) bsum += float(qs[j]) * xi[j];
                sum += d * bsum;
            }
            return sum;
        }
        case DQ_GGUF_Q2_0: {
            const int nb = cols / 64;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 18;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                const float* xi = x + i * 64;
                float bsum = 0.f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = qs[j];
                    const float* xj = xi + j * 4;
                    bsum += float(int(b & 3u) - 1) * xj[0] +
                            float(int((b >> 2) & 3u) - 1) * xj[1] +
                            float(int((b >> 4) & 3u) - 1) * xj[2] +
                            float(int((b >> 6) & 3u) - 1) * xj[3];
                }
                sum += d * bsum;
            }
            return sum;
        }
        case DQ_GGUF_IQ4_NL: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 18;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                const float* xi = x + i * 32;
                float bsum = 0.f;
                for (int j = 0; j < 16; ++j) {
                    bsum += float(KVALUES_IQ4NL[qs[j] & 0xFu]) * xi[j] +
                            float(KVALUES_IQ4NL[qs[j] >> 4]) * xi[j + 16];
                }
                sum += d * bsum;
            }
            return sum;
        }
        case DQ_GGUF_IQ2_XXS: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 66;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint32_t aux0 = read_u32_le(qs + 8 * ib32);
                    const uint32_t aux1 = read_u32_le(qs + 8 * ib32 + 4);
                    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
                    const float* xi = x + i * 256 + ib32 * 32;
                    float bsum = 0.f;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t g = IQ2XXS_GRID[(aux0 >> (8 * l)) & 0xFFu];
                        const uint8_t s = KSIGNS_IQ2XS[(aux1 >> (7 * l)) & 127u];
                        const float* xl = xi + l * 8;
                        for (int j = 0; j < 8; ++j) {
                            const float mag = float((g >> (8 * j)) & 0xFFu);
                            bsum += ((s & (1u << j)) ? -mag : mag) * xl[j];
                        }
                    }
                    sum += db * bsum;
                }
            }
            return sum;
        }
        case DQ_GGUF_Q4_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 144;
                const float d = read_f16_le(blk);
                const float dmin = read_f16_le(blk + 2);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                const float* xi = x + i * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(is + 0, scales, sc0, m0);
                    get_scale_min_k4(is + 1, scales, sc1, m1);
                    const float d1 = d * float(sc0), min1 = dmin * float(m0);
                    const float d2 = d * float(sc1), min2 = dmin * float(m1);
                    float wdot0 = 0.f, xsum0 = 0.f;
                    float wdot1 = 0.f, xsum1 = 0.f;
                    for (int l = 0; l < 32; ++l) {
                        const float x0 = xi[l];
                        const float x1 = xi[l + 32];
                        wdot0 += float(q[l] & 0xFu) * x0;
                        xsum0 += x0;
                        wdot1 += float(q[l] >> 4) * x1;
                        xsum1 += x1;
                    }
                    sum += (d1 * wdot0 - min1 * xsum0) + (d2 * wdot1 - min2 * xsum1);
                    xi += 64;
                    q += 32;
                    is += 2;
                }
            }
            return sum;
        }
        case DQ_GGUF_Q6_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = rp + size_t(i) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = read_f16_le(blk + 208);
                const float* xi = x + i * 256;
                float bsum = 0.f;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = int8_t(((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                        const int8_t q2 = int8_t(((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                        const int8_t q3 = int8_t(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32);
                        const int8_t q4 = int8_t(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32);
                        bsum += float(sc[is + 0]) * float(q1) * xi[l +  0] +
                                float(sc[is + 2]) * float(q2) * xi[l + 32] +
                                float(sc[is + 4]) * float(q3) * xi[l + 64] +
                                float(sc[is + 6]) * float(q4) * xi[l + 96];
                    }
                    xi += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
                sum += d * bsum;
            }
            return sum;
        }
        default:
            return 0.f;
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
inline int8x16_t neon_iq2xxs_decode16(uint32_t g0_idx, uint32_t g1_idx,
                                      uint8_t s0, uint8_t s1) {
    static constexpr uint8_t kBitMask[16] = {
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    };
    uint64_t pair[2] = {IQ2XXS_GRID[g0_idx], IQ2XXS_GRID[g1_idx]};
    int8x16_t w = vld1q_s8(reinterpret_cast<const int8_t*>(pair));
    uint8x16_t sv = vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1));
    uint8x16_t neg = vtstq_u8(sv, vld1q_u8(kBitMask));
    return vbslq_s8(neg, vnegq_s8(w), w);
}

inline int32_t neon_sum_s8x32(int8x16_t a, int8x16_t b) {
    return int32_t(vaddlvq_s8(a)) + int32_t(vaddlvq_s8(b));
}
#endif

// Quantized SDOT dot product over a single GGUF row.
// Requires cols % 64 == 0 (and cols % block_elems == 0).
template <typename QVec>
inline float dot_sdot(int bits, const uint8_t* rp, int cols, const QVec& qv) {
    const int groups = cols / 64;
    float sum = 0.f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    switch (bits) {
        case DQ_GGUF_Q8_0: {
            for (int g = 0; g < groups; ++g) {
                const uint8_t* b0 = rp + size_t(g * 2) * 34;
                const uint8_t* b1 = b0 + 34;
                const int8_t* xg = qv.xq_lin.data() + g * 64;
                int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(b0 + 2)),      vld1q_s8(xg + 0));
                d0           = vdotq_s32(d0,             vld1q_s8(reinterpret_cast<const int8_t*>(b0 + 18)),     vld1q_s8(xg + 16));
                int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(b1 + 2)),      vld1q_s8(xg + 32));
                d1           = vdotq_s32(d1,             vld1q_s8(reinterpret_cast<const int8_t*>(b1 + 18)),     vld1q_s8(xg + 48));
                const float sc0 = read_f16_le(b0);
                const float sc1 = read_f16_le(b1);
                sum += qv.x_scale[g] * (sc0 * float(vaddvq_s32(d0)) + sc1 * float(vaddvq_s32(d1)));
            }
            return sum;
        }
        case DQ_GGUF_Q2_0: {
            const uint8x16_t mask3 = vdupq_n_u8(3);
            for (int g = 0; g < groups; ++g) {
                const uint8_t* blk = rp + size_t(g) * 18;
                const uint8x16_t raw = vld1q_u8(blk + 2);
                const int8_t* xg = qv.xq_q2.data() + g * 64;
                int32x4_t d = vdupq_n_s32(0);
                d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(raw, mask3)), vld1q_s8(xg + 0));
                d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), mask3)), vld1q_s8(xg + 16));
                d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), mask3)), vld1q_s8(xg + 32));
                d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), vld1q_s8(xg + 48));
                const float sc = read_f16_le(blk);
                sum += sc * (qv.x_scale[g] * float(vaddvq_s32(d)) - qv.sum_x[g]);
            }
            return sum;
        }
        case DQ_GGUF_IQ4_NL: {
            const int8x16_t lut = vld1q_s8(KVALUES_IQ4NL);
            const uint8x16_t mask15 = vdupq_n_u8(0x0F);
            for (int g = 0; g < groups; ++g) {
                const uint8_t* b0 = rp + size_t(g * 2) * 18;
                const uint8_t* b1 = b0 + 18;
                const int8_t* xg = qv.xq_lin.data() + g * 64;
                uint8x16_t r0 = vld1q_u8(b0 + 2);
                uint8x16_t r1 = vld1q_u8(b1 + 2);
                int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0, mask15)), vld1q_s8(xg + 0));
                d0           = vdotq_s32(d0,             vqtbl1q_s8(lut, vshrq_n_u8(r0, 4)),    vld1q_s8(xg + 16));
                int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r1, mask15)), vld1q_s8(xg + 32));
                d1           = vdotq_s32(d1,             vqtbl1q_s8(lut, vshrq_n_u8(r1, 4)),    vld1q_s8(xg + 48));
                const float sc0 = read_f16_le(b0);
                const float sc1 = read_f16_le(b1);
                sum += qv.x_scale[g] * (sc0 * float(vaddvq_s32(d0)) + sc1 * float(vaddvq_s32(d1)));
            }
            return sum;
        }
        case DQ_GGUF_IQ2_XXS: {
            const int nb = cols / 256;
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t* blk = rp + size_t(sb) * 66;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                float sb_sum = 0.f;
                for (int g2 = 0; g2 < 4; ++g2) {
                    const int g = sb * 4 + g2;
                    const int8_t* xg = qv.xq_lin.data() + g * 64;
                    const int ib0 = g2 * 2;
                    const int ib1 = ib0 + 1;

                    const uint32_t a0_0 = read_u32_le(qs + 8 * ib0);
                    const uint32_t a1_0 = read_u32_le(qs + 8 * ib0 + 4);
                    const float db0 = (0.5f + float(a1_0 >> 28)) * 0.25f;
                    int8x16_t w00 = neon_iq2xxs_decode16(a0_0 & 0xFFu, (a0_0 >> 8) & 0xFFu,
                                                         KSIGNS_IQ2XS[a1_0 & 127u],
                                                         KSIGNS_IQ2XS[(a1_0 >> 7) & 127u]);
                    int8x16_t w01 = neon_iq2xxs_decode16((a0_0 >> 16) & 0xFFu, (a0_0 >> 24) & 0xFFu,
                                                         KSIGNS_IQ2XS[(a1_0 >> 14) & 127u],
                                                         KSIGNS_IQ2XS[(a1_0 >> 21) & 127u]);
                    int32x4_t dot0 = vdotq_s32(vdupq_n_s32(0), w00, vld1q_s8(xg + 0));
                    dot0           = vdotq_s32(dot0,            w01, vld1q_s8(xg + 16));

                    const uint32_t a0_1 = read_u32_le(qs + 8 * ib1);
                    const uint32_t a1_1 = read_u32_le(qs + 8 * ib1 + 4);
                    const float db1 = (0.5f + float(a1_1 >> 28)) * 0.25f;
                    int8x16_t w10 = neon_iq2xxs_decode16(a0_1 & 0xFFu, (a0_1 >> 8) & 0xFFu,
                                                         KSIGNS_IQ2XS[a1_1 & 127u],
                                                         KSIGNS_IQ2XS[(a1_1 >> 7) & 127u]);
                    int8x16_t w11 = neon_iq2xxs_decode16((a0_1 >> 16) & 0xFFu, (a0_1 >> 24) & 0xFFu,
                                                         KSIGNS_IQ2XS[(a1_1 >> 14) & 127u],
                                                         KSIGNS_IQ2XS[(a1_1 >> 21) & 127u]);
                    int32x4_t dot1 = vdotq_s32(vdupq_n_s32(0), w10, vld1q_s8(xg + 32));
                    dot1           = vdotq_s32(dot1,            w11, vld1q_s8(xg + 48));

                    sb_sum += qv.x_scale[g] * (db0 * float(vaddvq_s32(dot0)) + db1 * float(vaddvq_s32(dot1)));
                }
                sum += d * sb_sum;
            }
            return sum;
        }
        case DQ_GGUF_Q4_K: {
            const uint8x16_t mask15 = vdupq_n_u8(0x0F);
            const int nb = cols / 256;
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t* blk = rp + size_t(sb) * 144;
                const float d = read_f16_le(blk);
                const float dmin = read_f16_le(blk + 2);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                int is = 0;
                for (int g2 = 0; g2 < 4; ++g2) {
                    const int g = sb * 4 + g2;
                    const int8_t* xg = qv.xq_lin.data() + g * 64;
                    const float xs = qv.x_scale[g];
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(is + 0, scales, sc0, m0);
                    get_scale_min_k4(is + 1, scales, sc1, m1);
                    uint8x16_t q0 = vld1q_u8(q);
                    uint8x16_t q1 = vld1q_u8(q + 16);
                    int8x16_t x0 = vld1q_s8(xg + 0);
                    int8x16_t x1 = vld1q_s8(xg + 16);
                    int8x16_t x2 = vld1q_s8(xg + 32);
                    int8x16_t x3 = vld1q_s8(xg + 48);
                    int32x4_t dot0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, mask15)), x0);
                    dot0           = vdotq_s32(dot0,            vreinterpretq_s8_u8(vandq_u8(q1, mask15)), x1);
                    int32x4_t dot1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)),    x2);
                    dot1           = vdotq_s32(dot1,            vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)),    x3);
                    const int32_t sx0 = neon_sum_s8x32(x0, x1);
                    const int32_t sx1 = neon_sum_s8x32(x2, x3);
                    sum += xs * ((d * float(sc0) * float(vaddvq_s32(dot0)) - dmin * float(m0) * float(sx0)) +
                                 (d * float(sc1) * float(vaddvq_s32(dot1)) - dmin * float(m1) * float(sx1)));
                    q += 32;
                    is += 2;
                }
            }
            return sum;
        }
        case DQ_GGUF_Q6_K: {
            const uint8x16_t m15 = vdupq_n_u8(0x0F);
            const uint8x16_t m3 = vdupq_n_u8(0x03);
            const int8x16_t v32 = vdupq_n_s8(32);
            const int nb = cols / 256;
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t* blk = rp + size_t(sb) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = read_f16_le(blk + 208);
                float sb_sum = 0.f;
                for (int half = 0; half < 2; ++half) {
                    const int g0 = sb * 4 + half * 2;
                    const int g1 = g0 + 1;
                    const int8_t* xg0 = qv.xq_lin.data() + g0 * 64;
                    const int8_t* xg1 = qv.xq_lin.data() + g1 * 64;
                    int32_t h0_acc = 0, h1_acc = 0;
                    for (int is = 0; is < 2; ++is) {
                        const int l = is * 16;
                        uint8x16_t ql0 = vld1q_u8(ql + l);
                        uint8x16_t ql1 = vld1q_u8(ql + l + 32);
                        uint8x16_t qhv = vld1q_u8(qh + l);
                        int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m15), vshlq_n_u8(vandq_u8(qhv, m3), 4))), v32);
                        int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m15), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m3), 4))), v32);
                        int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4),  vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m3), 4))), v32);
                        int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4),  vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), v32);
                        h0_acc += int32_t(sc[is + 0]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xg0 + l)));
                        h0_acc += int32_t(sc[is + 2]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xg0 + l + 32)));
                        h1_acc += int32_t(sc[is + 4]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xg1 + l)));
                        h1_acc += int32_t(sc[is + 6]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xg1 + l + 32)));
                    }
                    sb_sum += qv.x_scale[g0] * float(h0_acc) + qv.x_scale[g1] * float(h1_acc);
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
                sum += d * sb_sum;
            }
            return sum;
        }
        default:
            return 0.f;
    }
#else
    switch (bits) {
        case DQ_GGUF_Q8_0: {
            for (int g = 0; g < groups; ++g) {
                const uint8_t* b0 = rp + size_t(g * 2) * 34;
                const uint8_t* b1 = b0 + 34;
                const int8_t* xg = qv.xq_lin.data() + g * 64;
                const int8_t* q0 = reinterpret_cast<const int8_t*>(b0 + 2);
                const int8_t* q1 = reinterpret_cast<const int8_t*>(b1 + 2);
                int32_t d0 = 0, d1 = 0;
                for (int j = 0; j < 32; ++j) {
                    d0 += int32_t(q0[j]) * int32_t(xg[j]);
                    d1 += int32_t(q1[j]) * int32_t(xg[j + 32]);
                }
                sum += qv.x_scale[g] * (read_f16_le(b0) * float(d0) + read_f16_le(b1) * float(d1));
            }
            return sum;
        }
        case DQ_GGUF_Q2_0: {
            for (int g = 0; g < groups; ++g) {
                const uint8_t* blk = rp + size_t(g) * 18;
                const uint8_t* qs = blk + 2;
                const int8_t* xg = qv.xq_q2.data() + g * 64;
                int32_t d = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = qs[j];
                    d += int32_t(b & 3u) * int32_t(xg[0 + j]);
                    d += int32_t((b >> 2) & 3u) * int32_t(xg[16 + j]);
                    d += int32_t((b >> 4) & 3u) * int32_t(xg[32 + j]);
                    d += int32_t((b >> 6) & 3u) * int32_t(xg[48 + j]);
                }
                sum += read_f16_le(blk) * (qv.x_scale[g] * float(d) - qv.sum_x[g]);
            }
            return sum;
        }
        case DQ_GGUF_IQ4_NL: {
            for (int g = 0; g < groups; ++g) {
                const uint8_t* b0 = rp + size_t(g * 2) * 18;
                const uint8_t* b1 = b0 + 18;
                const int8_t* xg = qv.xq_lin.data() + g * 64;
                int32_t d0 = 0, d1 = 0;
                for (int j = 0; j < 16; ++j) {
                    d0 += int32_t(KVALUES_IQ4NL[b0[2 + j] & 0xFu]) * int32_t(xg[j]) +
                          int32_t(KVALUES_IQ4NL[b0[2 + j] >> 4])   * int32_t(xg[j + 16]);
                    d1 += int32_t(KVALUES_IQ4NL[b1[2 + j] & 0xFu]) * int32_t(xg[j + 32]) +
                          int32_t(KVALUES_IQ4NL[b1[2 + j] >> 4])   * int32_t(xg[j + 48]);
                }
                sum += qv.x_scale[g] * (read_f16_le(b0) * float(d0) + read_f16_le(b1) * float(d1));
            }
            return sum;
        }
        case DQ_GGUF_IQ2_XXS: {
            const int nb = cols / 256;
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t* blk = rp + size_t(sb) * 66;
                const float d = read_f16_le(blk);
                const uint8_t* qs = blk + 2;
                float sb_sum = 0.f;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const int g = sb * 4 + (ib32 >> 1);
                    const int off = (ib32 & 1) * 32;
                    const int8_t* xi = qv.xq_lin.data() + g * 64 + off;
                    const uint32_t aux0 = read_u32_le(qs + 8 * ib32);
                    const uint32_t aux1 = read_u32_le(qs + 8 * ib32 + 4);
                    const float db = (0.5f + float(aux1 >> 28)) * 0.25f;
                    int32_t bdot = 0;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t gv = IQ2XXS_GRID[(aux0 >> (8 * l)) & 0xFFu];
                        const uint8_t s = KSIGNS_IQ2XS[(aux1 >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            const int32_t mag = int32_t((gv >> (8 * j)) & 0xFFu);
                            bdot += ((s & (1u << j)) ? -mag : mag) * int32_t(xi[l * 8 + j]);
                        }
                    }
                    sb_sum += qv.x_scale[g] * db * float(bdot);
                }
                sum += d * sb_sum;
            }
            return sum;
        }
        case DQ_GGUF_Q4_K: {
            const int nb = cols / 256;
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t* blk = rp + size_t(sb) * 144;
                const float d = read_f16_le(blk);
                const float dmin = read_f16_le(blk + 2);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                int is = 0;
                for (int g2 = 0; g2 < 4; ++g2) {
                    const int g = sb * 4 + g2;
                    const int8_t* xg = qv.xq_lin.data() + g * 64;
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(is + 0, scales, sc0, m0);
                    get_scale_min_k4(is + 1, scales, sc1, m1);
                    int32_t dot0 = 0, sx0 = 0, dot1 = 0, sx1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        const int32_t x0 = int32_t(xg[l]);
                        const int32_t x1 = int32_t(xg[l + 32]);
                        dot0 += int32_t(q[l] & 0xFu) * x0; sx0 += x0;
                        dot1 += int32_t(q[l] >> 4)   * x1; sx1 += x1;
                    }
                    sum += qv.x_scale[g] * ((d * float(sc0) * float(dot0) - dmin * float(m0) * float(sx0)) +
                                            (d * float(sc1) * float(dot1) - dmin * float(m1) * float(sx1)));
                    q += 32;
                    is += 2;
                }
            }
            return sum;
        }
        case DQ_GGUF_Q6_K: {
            const int nb = cols / 256;
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t* blk = rp + size_t(sb) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = read_f16_le(blk + 208);
                float sb_sum = 0.f;
                for (int half = 0; half < 2; ++half) {
                    const int g0 = sb * 4 + half * 2;
                    const int g1 = g0 + 1;
                    const int8_t* xg0 = qv.xq_lin.data() + g0 * 64;
                    const int8_t* xg1 = qv.xq_lin.data() + g1 * 64;
                    int32_t h0_acc = 0, h1_acc = 0;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int32_t q1 = int32_t(((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                        const int32_t q2 = int32_t(((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                        const int32_t q3 = int32_t(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32);
                        const int32_t q4 = int32_t(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32);
                        h0_acc += int32_t(sc[is + 0]) * q1 * int32_t(xg0[l]) +
                                  int32_t(sc[is + 2]) * q2 * int32_t(xg0[l + 32]);
                        h1_acc += int32_t(sc[is + 4]) * q3 * int32_t(xg1[l]) +
                                  int32_t(sc[is + 6]) * q4 * int32_t(xg1[l + 32]);
                    }
                    sb_sum += qv.x_scale[g0] * float(h0_acc) + qv.x_scale[g1] * float(h1_acc);
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
                sum += d * sb_sum;
            }
            return sum;
        }
        default:
            return 0.f;
    }
#endif
}

// 4-row simultaneous SDOT kernel for GGUF matrices (reuses loaded activations across 4 rows!).
template <typename QVec>
inline void dot_4rows_sdot(int bits, const uint8_t* rp0, size_t row_bytes, int cols,
                           const QVec& qv, float out[4]) {
    const uint8_t* wp[4] = {
        rp0 + 0 * row_bytes,
        rp0 + 1 * row_bytes,
        rp0 + 2 * row_bytes,
        rp0 + 3 * row_bytes,
    };
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int groups = cols / 64;
    float32x4_t acc_v = vdupq_n_f32(0.f);
    if (bits == DQ_GGUF_Q8_0) {
        for (int g = 0; g < groups; ++g) {
            const int8_t* xg = qv.xq_lin.data() + g * 64;
            int8x16_t x0 = vld1q_s8(xg + 0);
            int8x16_t x1 = vld1q_s8(xg + 16);
            int8x16_t x2 = vld1q_s8(xg + 32);
            int8x16_t x3 = vld1q_s8(xg + 48);
            const size_t off0 = size_t(g * 2) * 34;
#if defined(__clang__) || defined(__GNUC__)
            if (g + 2 < groups) {
                const size_t pf = size_t((g + 2) * 2) * 34;
                __builtin_prefetch(wp[0] + pf, 0, 1);
                __builtin_prefetch(wp[1] + pf, 0, 1);
                __builtin_prefetch(wp[2] + pf, 0, 1);
                __builtin_prefetch(wp[3] + pf, 0, 1);
            }
#endif
            const uint8_t* p0 = wp[0] + off0;
            const uint8_t* p1 = wp[1] + off0;
            const uint8_t* p2 = wp[2] + off0;
            const uint8_t* p3 = wp[3] + off0;
            int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 2)),  x0);
            int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 2)),  x0);
            int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 2)),  x0);
            int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 2)),  x0);
            a0 = vdotq_s32(a0, vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 18)), x1);
            a1 = vdotq_s32(a1, vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 18)), x1);
            a2 = vdotq_s32(a2, vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 18)), x1);
            a3 = vdotq_s32(a3, vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 18)), x1);
            int32x4_t b0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 36)), x2);
            int32x4_t b1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 36)), x2);
            int32x4_t b2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 36)), x2);
            int32x4_t b3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 36)), x2);
            b0 = vdotq_s32(b0, vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 52)), x3);
            b1 = vdotq_s32(b1, vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 52)), x3);
            b2 = vdotq_s32(b2, vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 52)), x3);
            b3 = vdotq_s32(b3, vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 52)), x3);
            float32x4_t da = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
            float32x4_t db = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(b0, b1), vpaddq_s32(b2, b3)));
            float s0[4] = {read_f16_le(p0), read_f16_le(p1), read_f16_le(p2), read_f16_le(p3)};
            float s1[4] = {read_f16_le(p0 + 34), read_f16_le(p1 + 34), read_f16_le(p2 + 34), read_f16_le(p3 + 34)};
            float32x4_t gsum = vfmaq_f32(vmulq_f32(vld1q_f32(s0), da), vld1q_f32(s1), db);
            acc_v = vfmaq_n_f32(acc_v, gsum, qv.x_scale[g]);
        }
        vst1q_f32(out, acc_v);
        return;
    }
    if (bits == DQ_GGUF_Q2_0) {
        const uint8x16_t mask3 = vdupq_n_u8(3);
        for (int g = 0; g < groups; ++g) {
            const int8_t* xg = qv.xq_q2.data() + g * 64;
            int8x16_t x0 = vld1q_s8(xg + 0);
            int8x16_t x1 = vld1q_s8(xg + 16);
            int8x16_t x2 = vld1q_s8(xg + 32);
            int8x16_t x3 = vld1q_s8(xg + 48);
            const size_t off = size_t(g) * 18;
            const uint8_t* p0 = wp[0] + off;
            const uint8_t* p1 = wp[1] + off;
            const uint8_t* p2 = wp[2] + off;
            const uint8_t* p3 = wp[3] + off;
            uint8x16_t r0 = vld1q_u8(p0 + 2);
            uint8x16_t r1 = vld1q_u8(p1 + 2);
            uint8x16_t r2 = vld1q_u8(p2 + 2);
            uint8x16_t r3 = vld1q_u8(p3 + 2);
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
            float32x4_t df = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)));
            float sc[4] = {read_f16_le(p0), read_f16_le(p1), read_f16_le(p2), read_f16_le(p3)};
            float32x4_t sv = vld1q_f32(sc);
            acc_v = vfmaq_f32(acc_v, sv, vsubq_f32(vmulq_n_f32(df, qv.x_scale[g]), vdupq_n_f32(qv.sum_x[g])));
        }
        vst1q_f32(out, acc_v);
        return;
    }
    if (bits == DQ_GGUF_IQ4_NL) {
        const int8x16_t lut = vld1q_s8(KVALUES_IQ4NL);
        const uint8x16_t mask15 = vdupq_n_u8(0x0F);
        for (int g = 0; g < groups; ++g) {
            const int8_t* xg = qv.xq_lin.data() + g * 64;
            int8x16_t x0 = vld1q_s8(xg + 0);
            int8x16_t x1 = vld1q_s8(xg + 16);
            int8x16_t x2 = vld1q_s8(xg + 32);
            int8x16_t x3 = vld1q_s8(xg + 48);
            const size_t off = size_t(g * 2) * 18;
            const uint8_t* p0 = wp[0] + off;
            const uint8_t* p1 = wp[1] + off;
            const uint8_t* p2 = wp[2] + off;
            const uint8_t* p3 = wp[3] + off;
            uint8x16_t r0 = vld1q_u8(p0 + 2), s0r = vld1q_u8(p0 + 20);
            uint8x16_t r1 = vld1q_u8(p1 + 2), s1r = vld1q_u8(p1 + 20);
            uint8x16_t r2 = vld1q_u8(p2 + 2), s2r = vld1q_u8(p2 + 20);
            uint8x16_t r3 = vld1q_u8(p3 + 2), s3r = vld1q_u8(p3 + 20);
            int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0, mask15)), x0);
            int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r1, mask15)), x0);
            int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r2, mask15)), x0);
            int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r3, mask15)), x0);
            a0 = vdotq_s32(a0, vqtbl1q_s8(lut, vshrq_n_u8(r0, 4)), x1);
            a1 = vdotq_s32(a1, vqtbl1q_s8(lut, vshrq_n_u8(r1, 4)), x1);
            a2 = vdotq_s32(a2, vqtbl1q_s8(lut, vshrq_n_u8(r2, 4)), x1);
            a3 = vdotq_s32(a3, vqtbl1q_s8(lut, vshrq_n_u8(r3, 4)), x1);
            int32x4_t b0 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(s0r, mask15)), x2);
            int32x4_t b1 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(s1r, mask15)), x2);
            int32x4_t b2 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(s2r, mask15)), x2);
            int32x4_t b3 = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(s3r, mask15)), x2);
            b0 = vdotq_s32(b0, vqtbl1q_s8(lut, vshrq_n_u8(s0r, 4)), x3);
            b1 = vdotq_s32(b1, vqtbl1q_s8(lut, vshrq_n_u8(s1r, 4)), x3);
            b2 = vdotq_s32(b2, vqtbl1q_s8(lut, vshrq_n_u8(s2r, 4)), x3);
            b3 = vdotq_s32(b3, vqtbl1q_s8(lut, vshrq_n_u8(s3r, 4)), x3);
            float32x4_t da = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
            float32x4_t db = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(b0, b1), vpaddq_s32(b2, b3)));
            float sc0[4] = {read_f16_le(p0), read_f16_le(p1), read_f16_le(p2), read_f16_le(p3)};
            float sc1[4] = {read_f16_le(p0 + 18), read_f16_le(p1 + 18), read_f16_le(p2 + 18), read_f16_le(p3 + 18)};
            float32x4_t gsum = vfmaq_f32(vmulq_f32(vld1q_f32(sc0), da), vld1q_f32(sc1), db);
            acc_v = vfmaq_n_f32(acc_v, gsum, qv.x_scale[g]);
        }
        vst1q_f32(out, acc_v);
        return;
    }
    if (bits == DQ_GGUF_IQ2_XXS) {
        const int nb = cols / 256;
        for (int sb = 0; sb < nb; ++sb) {
            const size_t off = size_t(sb) * 66;
            const uint8_t* p0 = wp[0] + off;
            const uint8_t* p1 = wp[1] + off;
            const uint8_t* p2 = wp[2] + off;
            const uint8_t* p3 = wp[3] + off;
#if defined(__clang__) || defined(__GNUC__)
            if (sb + 1 < nb) {
                const size_t pf = size_t(sb + 1) * 66;
                __builtin_prefetch(wp[0] + pf, 0, 1);
                __builtin_prefetch(wp[1] + pf, 0, 1);
                __builtin_prefetch(wp[2] + pf, 0, 1);
                __builtin_prefetch(wp[3] + pf, 0, 1);
            }
#endif
            float32x4_t sb_acc = vdupq_n_f32(0.f);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int g = sb * 4 + (ib32 >> 1);
                const int8_t* xi = qv.xq_lin.data() + g * 64 + (ib32 & 1) * 32;
                int8x16_t x0 = vld1q_s8(xi + 0);
                int8x16_t x1 = vld1q_s8(xi + 16);
                const size_t qoff = 2 + size_t(ib32) * 8;
                int32x4_t d_row[4];
                float db[4];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* pr = (r == 0 ? p0 : (r == 1 ? p1 : (r == 2 ? p2 : p3))) + qoff;
                    const uint32_t a0 = read_u32_le(pr);
                    const uint32_t a1 = read_u32_le(pr + 4);
                    db[r] = (0.5f + float(a1 >> 28)) * 0.25f;
                    int8x16_t w0 = neon_iq2xxs_decode16(a0 & 0xFFu, (a0 >> 8) & 0xFFu,
                                                        KSIGNS_IQ2XS[a1 & 127u],
                                                        KSIGNS_IQ2XS[(a1 >> 7) & 127u]);
                    int8x16_t w1 = neon_iq2xxs_decode16((a0 >> 16) & 0xFFu, (a0 >> 24) & 0xFFu,
                                                        KSIGNS_IQ2XS[(a1 >> 14) & 127u],
                                                        KSIGNS_IQ2XS[(a1 >> 21) & 127u]);
                    d_row[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                }
                float32x4_t df = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d_row[0], d_row[1]),
                                                          vpaddq_s32(d_row[2], d_row[3])));
                sb_acc = vfmaq_f32(sb_acc, vmulq_n_f32(vld1q_f32(db), qv.x_scale[g]), df);
            }
            float sd[4] = {read_f16_le(p0), read_f16_le(p1), read_f16_le(p2), read_f16_le(p3)};
            acc_v = vfmaq_f32(acc_v, vld1q_f32(sd), sb_acc);
        }
        vst1q_f32(out, acc_v);
        return;
    }
#endif
    for (int r = 0; r < 4; ++r) out[r] = dot_sdot(bits, wp[r], cols, qv);
}

} // namespace dq_gguf
