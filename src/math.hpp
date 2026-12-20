#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

using V = std::vector<float>;
using S = std::string;
inline void check(bool valid, const S& message) {
    if (!valid) throw std::runtime_error(message);
}
inline float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
inline float silu(float x) { return x*sigmoid(x); }
inline float dot(const float* a, const float* b, int n) {
    float sum=0;
    #pragma omp simd reduction(+:sum)
    for (int j=0;j<n;++j) sum+=a[j]*b[j];
    return sum;
}
inline void softmax(V& x) {
    float m=*std::max_element(x.begin(),x.end()), s=0;
    for (auto& f:x) s+=(f=std::exp(f-m));
    for (auto& f:x) f/=s;
}
inline void normalize(float* x,int n,const float* w,float offset) {
    float scale=1/std::sqrt(dot(x,x,n)/n+1e-6f);
    for(int j=0;j<n;++j) x[j]*=scale*(w[j]+offset);
}

// Borrowed immutable slices of memory-mapped SafeTensors. Keep mappings alive.
struct Array {
    const uint8_t* p{};
    size_t count{};
    int type{}; // BF16, F16, F32, packed U32
    float at(size_t i) const {
        if(type==0) {
            uint16_t u; std::memcpy(&u,p+2*i,2);
            return std::bit_cast<float>(uint32_t(u)<<16);
        }
        if(type==1) {
            _Float16 f; std::memcpy(&f,p+2*i,2); return float(f);
        }
        float f; std::memcpy(&f,p+4*i,4); return f;
    }
};

// One affine group has 64 consecutive values. Within a word the
// least significant bits correspond to the earliest column.
struct Matrix {
    Array weights,scale,bias;
    int rows{},cols{},bits{};
    size_t banks{};
    void unpack(size_t r,float* y) const {
        size_t start=r*cols;
        if(!bits) {
            for(int j=0;j<cols;++j) y[j]=weights.at(start+j);
            return;
        }
        auto p=weights.p+start*bits/8;
        for(int k=0;k<cols;k+=64) {
            auto g=(start+k)/64;
            float a=scale.at(g), b=bias.at(g);
            for(int j=0;j<64;++j) {
                unsigned v=bits==8?p[k+j]:((p[(k+j)/4]>>(2*(j%4)))&3);
                y[k+j]=a*v+b;
            }
        }
    }
    float product(size_t r,const float* x) const {
        size_t start=r*cols;
        float sum=0;
        if(!bits) {
            for(int i=0;i<cols;i++) sum+=weights.at(start+i)*x[i];
            return sum;
        }
        auto p=weights.p+start*bits/8;
        for(int k=0;k<cols;k+=64) {
            auto g=(start+k)/64;
            float a=scale.at(g), b=bias.at(g);
#ifdef __aarch64__
            float32x4_t acc=vdupq_n_f32(0);
            for(int j=k;j<k+64;j+=4) {
                uint32x4_t u;
                if(bits==2) {
                    const int32x4_t shifts={0,-2,-4,-6};
                    u=vandq_u32(vshlq_u32(vdupq_n_u32(p[j/4]),shifts),vdupq_n_u32(3));
                } else {
                    uint32_t word; std::memcpy(&word,p+j,4);
                    auto bytes=vreinterpret_u8_u32(vdup_n_u32(word));
                    u=vmovl_u16(vget_low_u16(vmovl_u8(bytes)));
                }
                auto w=vfmaq_n_f32(vdupq_n_f32(b),vcvtq_f32_u32(u),a);
                acc=vfmaq_f32(acc,w,vld1q_f32(x+j));
            }
            sum+=vaddvq_f32(acc);
#else
            float part=0;
            #pragma omp simd reduction(+:part)
            for(int j=k;j<k+64;++j) {
                unsigned v=bits==8?p[j]:((p[j/4]>>(2*(j%4)))&3);
                part+=(a*v+b)*x[j];
            }
            sum+=part;
#endif
        }
        return sum;
    }
    V run(const V& x,size_t bank=0) const {
        check(bank<banks && x.size()==size_t(cols),"matrix shape / expert index");
        V y(rows);
        #pragma omp parallel for schedule(static) if(rows>=128)
        for(int i=0;i<rows;++i) y[i]=product(bank*rows+i,x.data());
        return y;
    }
};
