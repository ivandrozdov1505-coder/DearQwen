#pragma once
#include <string>
#include <thread>

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1UL << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1UL << 14)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#endif

struct CpuFeatures {
    bool neon = false;
    bool fp16 = false;
    bool dotprod = false;
    bool i8mm = false;
    bool bf16 = false;
    int cores = 1;
};

inline const CpuFeatures& cpu_features() {
    static const CpuFeatures f = [] {
        CpuFeatures out;
        unsigned hc = std::thread::hardware_concurrency();
        out.cores = hc ? int(hc) : 1;
#if defined(__aarch64__)
        out.neon = true;
#if defined(__linux__)
        unsigned long hwcap = getauxval(AT_HWCAP);
        unsigned long hwcap2 = getauxval(AT_HWCAP2);
        out.fp16 = (hwcap & (HWCAP_FPHP | HWCAP_ASIMDHP)) != 0;
        out.dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
        out.i8mm = (hwcap2 & HWCAP2_I8MM) != 0;
        out.bf16 = (hwcap2 & HWCAP2_BF16) != 0;
#else
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        out.fp16 = true;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
        out.dotprod = true;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
        out.i8mm = true;
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        out.bf16 = true;
#endif
#endif
#endif
        return out;
    }();
    return f;
}

inline std::string cpu_isa_string() {
    const auto& f = cpu_features();
    std::string s;
    auto add = [&](bool has, const char* name) {
        if (!has) return;
        if (!s.empty()) s += ' ';
        s += name;
    };
    add(f.neon, "NEON");
    add(f.fp16, "FP16");
    add(f.dotprod, "DOTPROD");
    add(f.i8mm, "I8MM");
    add(f.bf16, "BF16");
    if (s.empty()) {
#if defined(__x86_64__) || defined(_M_X64)
        s = "x86_64";
#else
        s = "generic";
#endif
    }
    return s;
}
