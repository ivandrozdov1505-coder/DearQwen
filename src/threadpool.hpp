#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__aarch64__) || defined(__arm__)
#define DQ_CPU_PAUSE() asm volatile("yield" ::: "memory")
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#define DQ_CPU_PAUSE() _mm_pause()
#else
#define DQ_CPU_PAUSE() asm volatile("pause" ::: "memory")
#endif
#else
#define DQ_CPU_PAUSE() std::this_thread::yield()
#endif

// Lightweight persistent C++20 thread pool with zero heap allocation per dispatch.
// Supports dynamic thread count changes (1..16), atomic chunked work stealing,
// and adaptive spin-wait before sleeping on condition variables.
class ThreadPool {
public:
    explicit ThreadPool(int threads = 1) : spin_iters_(load_spin_iters()) { set_threads(threads); }
    ~ThreadPool() { stop(); }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    static int fast_cores() {
#if defined(__linux__)
        int ncores = int(std::thread::hardware_concurrency());
        if (ncores <= 0) return 1;
        ncores = std::min(ncores, 64);
        std::vector<unsigned long long> freqs(size_t(ncores), 0);
        unsigned long long peak = 0;
        for (int cpu = 0; cpu < ncores; ++cpu) {
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
            FILE* f = std::fopen(path, "r");
            if (f) {
                (void)std::fscanf(f, "%llu", &freqs[size_t(cpu)]);
                std::fclose(f);
            }
            if (freqs[size_t(cpu)] > peak) peak = freqs[size_t(cpu)];
        }
        if (peak == 0) return ncores;
        int count = 0;
        for (unsigned long long fr : freqs) {
            // Count prime + performance cores (>= 85% of peak frequency); skips little cores.
            if (fr * 100ull >= peak * 85ull) ++count;
        }
        return count > 0 ? count : ncores;
#else
        int ncores = int(std::thread::hardware_concurrency());
        return ncores > 0 ? ncores : 1;
#endif
    }

    int threads() const { return active_threads_; }

    void pin_caller() const {
#if defined(__linux__)
        if (!ordered_cores_.empty()) pin_this_thread(ordered_cores_[0]);
#endif
    }

    void set_threads(int n) {
        n = std::clamp(n, 1, 16);
        if (n == active_threads_) return;
        stop();
        active_threads_ = n;
        ordered_cores_ = sorted_cpu_cores_by_freq();
        pin_caller();
        if (n <= 1) return;
        stop_flag_.store(false, std::memory_order_relaxed);
        sleeping_workers_.store(0, std::memory_order_relaxed);
        caller_sleeping_.store(false, std::memory_order_relaxed);
        const uint64_t start_epoch = epoch_.load(std::memory_order_relaxed);
        wake_state_.store(start_epoch << 16, std::memory_order_relaxed);
        workers_.reserve(size_t(n - 1));
        for (int i = 1; i < n; ++i) {
            workers_.emplace_back([this, i, start_epoch] { worker_loop(i, start_epoch); });
        }
    }

    template <class Fn>
    void parallel_for(int n, Fn&& fn, int grain = 1) {
        if (n <= 0) return;
        if (grain < 1) grain = 1;
        if (active_threads_ <= 1 || n <= grain || workers_.empty()) {
            fn(0, n);
            return;
        }
        int num_chunks = (n + grain - 1) / grain;
        if (num_chunks <= 1) {
            fn(0, n);
            return;
        }
        // Single-dispatch guard (inference engine is serialized).
        std::lock_guard<std::mutex> dispatch_lock(dispatch_mu_);
        Task task;
        task.n = n;
        task.grain = grain;
        task.num_chunks = num_chunks;
        task.ctx = &fn;
        task.invoke = [](void* ctx, int begin, int end) {
            (*static_cast<std::remove_reference_t<Fn>*>(ctx))(begin, end);
        };
        int participating = std::min(active_threads_, num_chunks);
        int spawn_workers = participating - 1;
        const uint64_t next_epoch = epoch_.load(std::memory_order_relaxed) + 1;
        first_err_ = nullptr;
        current_task_.store(&task, std::memory_order_relaxed);
        next_chunk_.store(0, std::memory_order_relaxed);
        remaining_.store(spawn_workers, std::memory_order_relaxed);
        // Pack (epoch << 16) | count atomically so workers can never skip or double-claim an epoch.
        // Release publishes current_task_, next_chunk_, and remaining_ to workers acquiring wake_state_.
        wake_state_.store((next_epoch << 16) | uint64_t(spawn_workers), std::memory_order_release);
        // seq_cst Dekker pair with worker's sleeping_workers_.fetch_add(seq_cst) -> epoch_.load(seq_cst).
        epoch_.store(next_epoch, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        run_chunks(task);

        // Wait for all spawned workers to finish this epoch (short spin before sleep).
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) != 0) {
            if (spins < 128) {
                DQ_CPU_PAUSE();
                ++spins;
            } else if (spins < 192) {
                std::this_thread::yield();
                ++spins;
            } else {
                std::unique_lock<std::mutex> lk(done_mu_);
                // seq_cst Dekker pair with worker's remaining_.fetch_sub(seq_cst) -> caller_sleeping_.load(seq_cst).
                caller_sleeping_.store(true, std::memory_order_seq_cst);
                done_cv_.wait(lk, [this] {
                    return remaining_.load(std::memory_order_seq_cst) == 0;
                });
                caller_sleeping_.store(false, std::memory_order_relaxed);
            }
        }
        current_task_.store(nullptr, std::memory_order_relaxed);
        if (first_err_) {
            std::exception_ptr ep = first_err_;
            first_err_ = nullptr;
            std::rethrow_exception(ep);
        }
    }

private:
    struct Task {
        int n = 0;
        int grain = 1;
        int num_chunks = 0;
        void* ctx = nullptr;
        void (*invoke)(void*, int, int) = nullptr;
    };

    static int load_spin_iters() {
#if defined(_MSC_VER)
        char* buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&buf, &len, "DEARQWEN_SPIN_ITERS") != 0 || !buf || len == 0) {
            std::free(buf);
            return 6000;
        }
        char* end = nullptr;
        long v = std::strtol(buf, &end, 10);
        bool bad = (end == buf);
        std::free(buf);
        if (bad) return 6000;
#else
        const char* env = std::getenv("DEARQWEN_SPIN_ITERS");
        if (!env || env[0] == '\0') return 6000;
        char* end = nullptr;
        long v = std::strtol(env, &end, 10);
        if (end == env) return 6000;
#endif
        if (v <= 0) return 0;
        if (v > 1000000L) return 1000000;
        return int(v);
    }

    bool try_claim_slot(uint64_t& last_epoch, uint64_t& observed_epoch) {
        uint64_t s = wake_state_.load(std::memory_order_acquire);
        for (;;) {
            const uint64_t ep = s >> 16;
            const uint64_t cnt = s & 0xFFFFu;
            if (ep == last_epoch || cnt == 0) {
                observed_epoch = ep;
                return false;
            }
            if (wake_state_.compare_exchange_weak(
                    s, (ep << 16) | (cnt - 1),
                    std::memory_order_acquire, std::memory_order_relaxed)) {
                last_epoch = ep;
                observed_epoch = ep;
                return true;
            }
        }
    }

    void run_chunks(const Task& task) {
        for (;;) {
            int c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
            if (c >= task.num_chunks) break;
            int begin = c * task.grain;
            int end = std::min(task.n, begin + task.grain);
            try {
                task.invoke(task.ctx, begin, end);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu_);
                if (!first_err_) first_err_ = std::current_exception();
            }
        }
    }

    static std::vector<int> sorted_cpu_cores_by_freq() {
        std::vector<int> out;
#if defined(__linux__)
        const char* no_pin = std::getenv("DEARQWEN_NO_PIN");
        if (no_pin && no_pin[0] == '1') return out;
        int ncores = int(std::thread::hardware_concurrency());
        if (ncores <= 0) return out;
        ncores = std::min(ncores, 64);
        std::vector<std::pair<unsigned long long, int>> scored;
        scored.reserve(size_t(ncores));
        for (int cpu = 0; cpu < ncores; ++cpu) {
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
            unsigned long long freq = 0;
            FILE* f = std::fopen(path, "r");
            if (f) {
                (void)std::fscanf(f, "%llu", &freq);
                std::fclose(f);
            }
            scored.emplace_back(freq, cpu);
        }
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second > b.second;
                  });
        out.reserve(scored.size());
        for (const auto& p : scored) out.push_back(p.second);
#endif
        return out;
    }

    static void pin_this_thread(int core) {
#if defined(__linux__)
        if (core < 0 || core >= CPU_SETSIZE) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core, &set);
        (void)sched_setaffinity(0, sizeof(cpu_set_t), &set);
#else
        (void)core;
#endif
    }

    void worker_loop(int slot, uint64_t seen) {
#if defined(__linux__)
        if (slot >= 0 && size_t(slot) < ordered_cores_.size()) {
            pin_this_thread(ordered_cores_[size_t(slot)]);
        }
#else
        (void)slot;
#endif
        const int max_spins = spin_iters_;
        for (;;) {
            // Adaptive spin-poll epoch_ before paying mutex + futex sleep cost.
            bool woke = false;
            for (int s = 0; s < max_spins; ++s) {
                if (stop_flag_.load(std::memory_order_acquire)) return;
                if (epoch_.load(std::memory_order_acquire) != seen) {
                    woke = true;
                    break;
                }
                DQ_CPU_PAUSE();
            }
            if (!woke) {
                if (stop_flag_.load(std::memory_order_acquire)) return;
                if (epoch_.load(std::memory_order_acquire) == seen) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                    cv_.wait(lk, [this, seen] {
                        return stop_flag_.load(std::memory_order_acquire) ||
                               epoch_.load(std::memory_order_seq_cst) != seen;
                    });
                    sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                }
            }
            if (stop_flag_.load(std::memory_order_acquire)) return;
            uint64_t observed = seen;
            if (try_claim_slot(seen, observed)) {
                Task* task = current_task_.load(std::memory_order_relaxed);
                if (task) {
                    run_chunks(*task);
                    if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                        if (caller_sleeping_.load(std::memory_order_seq_cst)) {
                            std::lock_guard<std::mutex> lk(done_mu_);
                            done_cv_.notify_one();
                        }
                    }
                }
                // Do NOT reload epoch_ here: `seen` is already the exact epoch we claimed.
            } else if (observed > seen) {
                // Only advance to the exact epoch observed with count==0 in wake_state_.
                seen = observed;
            }
        }
    }

    void stop() {
        if (workers_.empty()) return;
        stop_flag_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        stop_flag_.store(false, std::memory_order_relaxed);
        sleeping_workers_.store(0, std::memory_order_relaxed);
        caller_sleeping_.store(false, std::memory_order_relaxed);
        wake_state_.store(epoch_.load(std::memory_order_relaxed) << 16, std::memory_order_relaxed);
    }

    int active_threads_ = 1;
    int spin_iters_ = 6000;
    std::vector<int> ordered_cores_;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::mutex err_mu_;
    std::exception_ptr first_err_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<uint64_t> wake_state_{0};
    std::atomic<int> sleeping_workers_{0};
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> caller_sleeping_{false};
    std::atomic<Task*> current_task_{nullptr};
    std::atomic<int> next_chunk_{0};
    std::atomic<int> remaining_{0};
};
