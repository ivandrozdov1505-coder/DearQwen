#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <dirent.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace sysmon {

struct SysStats {
    uint64_t mem_total_mb = 0;
    uint64_t mem_avail_mb = 0;
    uint64_t rss_mb = 0;
    int max_temp_mc = -1;     // millidegrees Celsius, -1 if unavailable
    bool throttling = false;  // true if max temp >= 78 C
};

#if defined(__linux__)
inline uint64_t parse_kb_line(const char* path, const char* prefix) {
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char line[256];
    size_t plen = std::strlen(prefix);
    uint64_t value = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, prefix, plen) == 0) {
            const char* p = line + plen;
            while (*p == ' ' || *p == '\t') ++p;
            value = std::strtoull(p, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return value;
}

inline int read_max_thermal_mc() {
    DIR* dir = opendir("/sys/class/thermal");
    if (!dir) return -1;
    int max_mc = -1;
    while (auto* ent = readdir(dir)) {
        if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
        std::string path = std::string("/sys/class/thermal/") + ent->d_name + "/temp";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        long val = -1;
        if (std::fscanf(f, "%ld", &val) == 1) {
            // Some Android drivers report degrees instead of millidegrees.
            if (val > 0 && val < 200) val *= 1000;
            if (val >= 15000 && val <= 130000 && int(val) > max_mc) {
                max_mc = int(val);
            }
        }
        std::fclose(f);
    }
    closedir(dir);
    return max_mc;
}
#endif

inline SysStats read_stats() {
    SysStats s;
#if defined(__linux__)
    s.mem_total_mb = parse_kb_line("/proc/meminfo", "MemTotal:") / 1024;
    s.mem_avail_mb = parse_kb_line("/proc/meminfo", "MemAvailable:") / 1024;
    s.rss_mb = parse_kb_line("/proc/self/status", "VmRSS:") / 1024;
    s.max_temp_mc = read_max_thermal_mc();
    s.throttling = (s.max_temp_mc >= 78000);
#endif
    return s;
}

inline size_t compute_gpu_budget_bytes(size_t override_mb = 0) {
    constexpr size_t MiB = 1024ull * 1024ull;
    if (override_mb > 0) {
        return std::clamp<size_t>(override_mb, 64, 8192) * MiB;
    }
    auto s = read_stats();
    if (s.mem_avail_mb > 0) {
        // Leave >= 3.5 GiB for Android OS, Termux, KV cache, and active PLE/Q2 working set.
        const uint64_t reserve_mb = 3584;
        if (s.mem_avail_mb <= reserve_mb + 128) return 128 * MiB;
        uint64_t budget_mb = std::min<uint64_t>(s.mem_avail_mb - reserve_mb, 5120);
        return size_t(budget_mb) * MiB;
    }
    return 2048 * MiB;
}

// Hint the OS kernel to drop clean mmap page-cache copies after GPU upload or cold PLE reads.
inline void advise_dontneed(const void* ptr, size_t len) {
#if defined(__linux__)
    if (!ptr || len == 0) return;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t end = addr + len;
    uintptr_t start_aligned = (addr + size_t(page) - 1) & ~(uintptr_t(page) - 1);
    uintptr_t end_aligned = end & ~(uintptr_t(page) - 1);
    if (end_aligned > start_aligned) {
        madvise(reinterpret_cast<void*>(start_aligned), end_aligned - start_aligned, MADV_DONTNEED);
    }
#else
    (void)ptr;
    (void)len;
#endif
}

// Hint the OS kernel to start async readahead for soon-needed mmap weight pages (e.g. routed Q2 experts).
inline void advise_willneed(const void* ptr, size_t len) {
#if defined(__linux__)
    if (!ptr || len == 0) return;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    uintptr_t pmask = uintptr_t(page) - 1;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t end = addr + len;
    uintptr_t start_aligned = addr & ~pmask;
    uintptr_t end_aligned = (end + pmask) & ~pmask;
    if (end_aligned > start_aligned) {
        madvise(reinterpret_cast<void*>(start_aligned), end_aligned - start_aligned, MADV_WILLNEED);
    }
#else
    (void)ptr;
    (void)len;
#endif
}

}  // namespace sysmon
