#pragma once
#include "nnapi.hpp"
#include "sysmon.hpp"
#include <vulkan/vulkan_core.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <list>
#include <unordered_map>
#include <vector>

namespace gpu {

inline void ok(VkResult rc) {
    check(rc == VK_SUCCESS, "Vulkan status " + std::to_string(rc));
}

// Push constant structs matching src/shaders/*.comp exactly.
struct MatvecPC {
    uint32_t rows;
    uint32_t cols;
    uint32_t grid_x;
    uint32_t w_off;
    uint32_t f_off;
    uint32_t x_off;
    uint32_t y_off;
    uint32_t factor_mode;
};
static_assert(sizeof(MatvecPC) == 32, "MatvecPC size mismatch");

struct GemmPC {
    uint32_t rows;
    uint32_t cols;
    uint32_t grid_x;
    uint32_t w_off;
    uint32_t f_off;
    uint32_t x_off;
    uint32_t y_off;
    uint32_t factor_mode;
    uint32_t batch;
    uint32_t out_stride;
};
static_assert(sizeof(GemmPC) == 40, "GemmPC size mismatch");

struct FusedPC {
    uint32_t op;     // 0: silu(a[i]) * b[i] -> a[i], 1: silu(a[i] * param) -> a[i]
    uint32_t count;
    uint32_t a_off;
    uint32_t b_off;
    float param;
};
static_assert(sizeof(FusedPC) == 20, "FusedPC size mismatch");

struct GpuChunk {
    uint32_t slab_idx = 0;
    uint32_t row_start = 0;
    uint32_t rows = 0;
    uint32_t w_off = 0;  // Q8: uvec4 index (byte/16); Q2: uint index (byte/4)
    uint32_t f_off = 0;  // uint index (byte/4)
};

struct GpuMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    int bits = 0;          // 2 or 8
    uint32_t factor_mode = 0; // 0 = packed BF16 (scale lo16, bias hi16), 1 = FP32 pairs
    std::vector<GpuChunk> chunks;
    size_t gpu_bytes = 0;
};

struct MultiTarget {
    const GpuMatrix* mat = nullptr;
    float* out = nullptr;
    uint32_t y_off_floats = 0;
};

struct AsyncBatch {
    int slot = -1;
    std::vector<std::pair<uint32_t, std::pair<float*, uint32_t>>> copies; // {y_off_floats, {dst, count}}
    bool active() const { return slot >= 0; }
};

struct Slab {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* mapped = nullptr;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    size_t capacity = 0;
    size_t used = 0;
    bool is_cache = false;
};

struct CmdSlot {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool in_flight = false;
    size_t scratch_base = 0; // byte offset in scratch_buf
    size_t scratch_cap = 0;
};

struct Runtime {
    static constexpr uint32_t kMaxDispatchRows = 16384u; // Safe Adreno 750 watchdog chunk cap

    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice dev{};
    VkQueue queue{};
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceProperties props{};
    bool device_lost = false;

    Runtime() = default;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    VkDescriptorSetLayout mat_layout{};
    VkDescriptorSetLayout fused_layout{};
    VkPipelineLayout mat_pl{};
    VkPipelineLayout fused_pl{};
    VkShaderModule mods[5]{};
    VkPipeline pipe_q8_mv{};
    VkPipeline pipe_q2_mv{};
    VkPipeline pipe_q8_gemm{};
    VkPipeline pipe_q2_gemm{};
    VkPipeline pipe_fused{};

    VkCommandPool pool{};
    VkDescriptorPool desc_pool{};

    // Persistent activation scratch buffer (split into two halves for double-buffered async slots).
    VkBuffer scratch_buf{};
    VkDeviceMemory scratch_mem{};
    uint8_t* scratch_ptr = nullptr;
    size_t scratch_bytes = 0;
    VkDescriptorSet fused_dset{};

    CmdSlot slots[2]{};
    int next_slot = 0;

    std::vector<Slab> slabs;
    size_t slab_target_bytes = 128ull * 1024 * 1024;
    size_t budget_bytes = 0;
    size_t used_weight_bytes = 0;
    std::string device_name;
    uint32_t max_wg_x = 4096;
    uint32_t max_wg_y = 65535;
    uint32_t max_wg_z = 65535;
    uint32_t storage_align = 256;

    // Q2 Expert LRU Cache state
    struct ExpertSlot {
        GpuMatrix gate, up, down;
        uint64_t key = UINT64_MAX;
        size_t slab_idx = 0;
        size_t byte_off = 0;
        size_t byte_len = 0;
    };
    struct ExpertCache {
        static constexpr size_t kMaxFreqEntries = 16384;
        bool enabled = false;
        size_t capacity_slots = 0;
        size_t slot_bytes = 0;
        size_t slab_idx = 0;
        std::vector<ExpertSlot> pool;
        std::list<size_t> lru; // front = MRU, back = LRU
        std::unordered_map<uint64_t, std::list<size_t>::iterator> index;
        std::unordered_map<uint64_t, uint32_t> freq; // 2-hit admission frequency tracker
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t admission_skips = 0;
    } expert_cache;

    uint32_t find_mem_type(uint32_t bits, bool prefer_device_local) const {
        const uint32_t ideal =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const uint32_t req =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (prefer_device_local) {
            for (uint32_t t = 0; t < memory.memoryTypeCount; ++t) {
                if ((bits & (1u << t)) && (memory.memoryTypes[t].propertyFlags & ideal) == ideal)
                    return t;
            }
        }
        for (uint32_t t = 0; t < memory.memoryTypeCount; ++t) {
            if ((bits & (1u << t)) && (memory.memoryTypes[t].propertyFlags & req) == req)
                return t;
        }
        throw std::runtime_error("no host-visible coherent Vulkan memory");
    }

    VkShaderModule create_shader(const uint32_t* code, size_t bytes) {
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = bytes;
        si.pCode = code;
        VkShaderModule m{};
        ok(vkCreateShaderModule(dev, &si, nullptr, &m));
        return m;
    }

    VkPipeline create_pipeline(VkShaderModule mod, VkPipelineLayout layout) {
        VkComputePipelineCreateInfo pc{};
        pc.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.stage.module = mod;
        pc.stage.pName = "main";
        pc.layout = layout;
        VkPipeline p{};
        ok(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pc, nullptr, &p));
        return p;
    }

    void init(size_t budget_override_mb = 0) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "DearQwen";
        app.apiVersion = VK_API_VERSION_1_0;

        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;
        ok(vkCreateInstance(&ci, nullptr, &instance));

        uint32_t count = 0;
        ok(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        check(count > 0, "no Vulkan devices");
        std::vector<VkPhysicalDevice> devices(count);
        ok(vkEnumeratePhysicalDevices(instance, &count, devices.data()));

        for (auto d : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
                p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                continue;
            uint32_t n = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(d, &n, nullptr);
            std::vector<VkQueueFamilyProperties> families(n);
            vkGetPhysicalDeviceQueueFamilyProperties(d, &n, families.data());
            for (uint32_t f = 0; f < n; ++f) {
                if (families[f].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    physical = d;
                    queue_family = f;
                    props = p;
                    device_name = p.deviceName;
                    break;
                }
            }
            if (physical) break;
        }
        check(physical != VK_NULL_HANDLE, "no hardware Vulkan compute queue");
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);

        storage_align = std::max<uint32_t>(16u, uint32_t(props.limits.minStorageBufferOffsetAlignment));
        max_wg_x = std::min<uint32_t>(4096u, props.limits.maxComputeWorkGroupCount[0]);
        max_wg_y = std::min<uint32_t>(65535u, props.limits.maxComputeWorkGroupCount[1]);
        max_wg_z = std::min<uint32_t>(65535u, props.limits.maxComputeWorkGroupCount[2]);

        uint32_t max_ssbo = props.limits.maxStorageBufferRange;
        slab_target_bytes = std::min<size_t>(128ull * 1024 * 1024, size_t(max_ssbo));
        slab_target_bytes = (slab_target_bytes / storage_align) * storage_align;
        budget_bytes = sysmon::compute_gpu_budget_bytes(budget_override_mb);

        fprintf(stderr, "Vulkan GPU: %s (API %u.%u, maxSSBO %u MiB, slab %zu MiB, budget %zu MiB)\n",
                device_name.c_str(),
                VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
                max_ssbo / (1024u * 1024u),
                slab_target_bytes / (size_t(1024) * 1024),
                budget_bytes / (size_t(1024) * 1024));

        float priority = 1.f;
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = queue_family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;

        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        ok(vkCreateDevice(physical, &di, nullptr, &dev));
        vkGetDeviceQueue(dev, queue_family, 0, &queue);

        // Descriptor set layouts
        VkDescriptorSetLayoutBinding mat_bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            mat_bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo mli{};
        mli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        mli.bindingCount = 4;
        mli.pBindings = mat_bindings;
        ok(vkCreateDescriptorSetLayout(dev, &mli, nullptr, &mat_layout));

        VkDescriptorSetLayoutBinding fused_binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo fli{};
        fli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        fli.bindingCount = 1;
        fli.pBindings = &fused_binding;
        ok(vkCreateDescriptorSetLayout(dev, &fli, nullptr, &fused_layout));

        // Pipeline layouts
        VkPushConstantRange mat_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GemmPC)};
        VkPipelineLayoutCreateInfo mpi{};
        mpi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        mpi.setLayoutCount = 1;
        mpi.pSetLayouts = &mat_layout;
        mpi.pushConstantRangeCount = 1;
        mpi.pPushConstantRanges = &mat_range;
        ok(vkCreatePipelineLayout(dev, &mpi, nullptr, &mat_pl));

        VkPushConstantRange fused_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(FusedPC)};
        VkPipelineLayoutCreateInfo fpi{};
        fpi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        fpi.setLayoutCount = 1;
        fpi.pSetLayouts = &fused_layout;
        fpi.pushConstantRangeCount = 1;
        fpi.pPushConstantRanges = &fused_range;
        ok(vkCreatePipelineLayout(dev, &fpi, nullptr, &fused_pl));

#include "shaders_spv.inc"
        mods[0] = create_shader(spv_q8_matvec, sizeof(spv_q8_matvec));
        mods[1] = create_shader(spv_q2_matvec, sizeof(spv_q2_matvec));
        mods[2] = create_shader(spv_q8_gemm, sizeof(spv_q8_gemm));
        mods[3] = create_shader(spv_q2_gemm, sizeof(spv_q2_gemm));
        mods[4] = create_shader(spv_fused_ops, sizeof(spv_fused_ops));

        pipe_q8_mv = create_pipeline(mods[0], mat_pl);
        pipe_q2_mv = create_pipeline(mods[1], mat_pl);
        pipe_q8_gemm = create_pipeline(mods[2], mat_pl);
        pipe_q2_gemm = create_pipeline(mods[3], mat_pl);
        pipe_fused = create_pipeline(mods[4], fused_pl);

        // Command pool with per-buffer reset
        VkCommandPoolCreateInfo cp{};
        cp.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = queue_family;
        ok(vkCreateCommandPool(dev, &cp, nullptr, &pool));

        // Descriptor pool sized generously for up to 256 slabs (each slab = 1 set!).
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024};
        VkDescriptorPoolCreateInfo dp{};
        dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp.maxSets = 256;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &dps;
        ok(vkCreateDescriptorPool(dev, &dp, nullptr, &desc_pool));

        // Allocate persistent scratch buffer (32 MiB = two 16 MiB halves for double-buffered async ops).
        scratch_bytes = 32ull * 1024 * 1024;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = scratch_bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ok(vkCreateBuffer(dev, &bi, nullptr, &scratch_buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, scratch_buf, &req);
        uint32_t mt = find_mem_type(req.memoryTypeBits, true);
        VkMemoryAllocateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mi.allocationSize = req.size;
        mi.memoryTypeIndex = mt;
        ok(vkAllocateMemory(dev, &mi, nullptr, &scratch_mem));
        ok(vkBindBufferMemory(dev, scratch_buf, scratch_mem, 0));
        void* p = nullptr;
        ok(vkMapMemory(dev, scratch_mem, 0, scratch_bytes, 0, &p));
        scratch_ptr = static_cast<uint8_t*>(p);

        // Allocate fused descriptor set pointing to scratch buffer.
        VkDescriptorSetAllocateInfo da{};
        da.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        da.descriptorPool = desc_pool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &fused_layout;
        ok(vkAllocateDescriptorSets(dev, &da, &fused_dset));
        VkDescriptorBufferInfo fbi{scratch_buf, 0, scratch_bytes};
        VkWriteDescriptorSet fw{};
        fw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        fw.dstSet = fused_dset;
        fw.dstBinding = 0;
        fw.descriptorCount = 1;
        fw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        fw.pBufferInfo = &fbi;
        vkUpdateDescriptorSets(dev, 1, &fw, 0, nullptr);

        // Allocate double-buffered command buffers + fences.
        for (int i = 0; i < 2; ++i) {
            VkCommandBufferAllocateInfo ca{};
            ca.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ca.commandPool = pool;
            ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ca.commandBufferCount = 1;
            ok(vkAllocateCommandBuffers(dev, &ca, &slots[i].cmd));
            VkFenceCreateInfo fi{};
            fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            ok(vkCreateFence(dev, &fi, nullptr, &slots[i].fence));
            slots[i].scratch_cap = scratch_bytes / 2;
            slots[i].scratch_base = size_t(i) * slots[i].scratch_cap;
        }
    }

    void safe_reset_on_error() noexcept {
        device_lost = true;
        for (auto& s : slots) {
            s.in_flight = false;
        }
        expert_cache.enabled = false;
        expert_cache.index.clear();
        expert_cache.lru.clear();
        expert_cache.freq.clear();
        for (auto& slot : expert_cache.pool) {
            slot.key = UINT64_MAX;
            slot.gate = GpuMatrix{};
            slot.up = GpuMatrix{};
            slot.down = GpuMatrix{};
        }
    }

    ~Runtime() {
        if (dev) {
            if (!device_lost) {
                (void)vkDeviceWaitIdle(dev);
            }
            for (auto& s : slots) {
                if (s.fence) vkDestroyFence(dev, s.fence, nullptr);
            }
            for (auto& sl : slabs) {
                if (sl.mapped) vkUnmapMemory(dev, sl.mem);
                if (sl.buf) vkDestroyBuffer(dev, sl.buf, nullptr);
                if (sl.mem) vkFreeMemory(dev, sl.mem, nullptr);
            }
            if (scratch_ptr) vkUnmapMemory(dev, scratch_mem);
            if (scratch_buf) vkDestroyBuffer(dev, scratch_buf, nullptr);
            if (scratch_mem) vkFreeMemory(dev, scratch_mem, nullptr);
            if (pool) vkDestroyCommandPool(dev, pool, nullptr);
            if (desc_pool) vkDestroyDescriptorPool(dev, desc_pool, nullptr);
            if (pipe_q8_mv) vkDestroyPipeline(dev, pipe_q8_mv, nullptr);
            if (pipe_q2_mv) vkDestroyPipeline(dev, pipe_q2_mv, nullptr);
            if (pipe_q8_gemm) vkDestroyPipeline(dev, pipe_q8_gemm, nullptr);
            if (pipe_q2_gemm) vkDestroyPipeline(dev, pipe_q2_gemm, nullptr);
            if (pipe_fused) vkDestroyPipeline(dev, pipe_fused, nullptr);
            for (auto& m : mods) {
                if (m) vkDestroyShaderModule(dev, m, nullptr);
            }
            if (mat_pl) vkDestroyPipelineLayout(dev, mat_pl, nullptr);
            if (fused_pl) vkDestroyPipelineLayout(dev, fused_pl, nullptr);
            if (mat_layout) vkDestroyDescriptorSetLayout(dev, mat_layout, nullptr);
            if (fused_layout) vkDestroyDescriptorSetLayout(dev, fused_layout, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    static size_t align16(size_t v) { return (v + 15u) & ~size_t(15u); }

    bool can_fit_more(size_t bytes) const {
        return used_weight_bytes + bytes <= budget_bytes;
    }

    size_t create_slab(size_t min_bytes, bool is_cache = false) {
        size_t cap = std::max(slab_target_bytes, align16(min_bytes));
        cap = std::min(cap, size_t(props.limits.maxStorageBufferRange));
        cap = (cap / 16u) * 16u;
        check(cap >= min_bytes, "tensor chunk exceeds maxStorageBufferRange");

        Slab sl;
        sl.capacity = cap;
        sl.is_cache = is_cache;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = cap;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ok(vkCreateBuffer(dev, &bi, nullptr, &sl.buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, sl.buf, &req);
        uint32_t mt = find_mem_type(req.memoryTypeBits, true);
        VkMemoryAllocateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mi.allocationSize = req.size;
        mi.memoryTypeIndex = mt;
        ok(vkAllocateMemory(dev, &mi, nullptr, &sl.mem));
        ok(vkBindBufferMemory(dev, sl.buf, sl.mem, 0));
        void* p = nullptr;
        ok(vkMapMemory(dev, sl.mem, 0, cap, 0, &p));
        sl.mapped = static_cast<uint8_t*>(p);

        VkDescriptorSetAllocateInfo da{};
        da.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        da.descriptorPool = desc_pool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &mat_layout;
        ok(vkAllocateDescriptorSets(dev, &da, &sl.dset));

        VkDescriptorBufferInfo binfo[4] = {
            {sl.buf, 0, cap},
            {sl.buf, 0, cap},
            {scratch_buf, 0, scratch_bytes},
            {scratch_buf, 0, scratch_bytes},
        };
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = sl.dset;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &binfo[i];
        }
        vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);

        size_t idx = slabs.size();
        slabs.push_back(sl);
        return idx;
    }

    std::pair<size_t, size_t> alloc_in_slab(size_t bytes) {
        size_t need = align16(bytes);
        for (size_t i = 0; i < slabs.size(); ++i) {
            if (slabs[i].is_cache) continue;
            size_t off = align16(slabs[i].used);
            if (off + need <= slabs[i].capacity) {
                slabs[i].used = off + need;
                return {i, off};
            }
        }
        check(slabs.size() < 240, "Vulkan slab limit reached");
        size_t idx = create_slab(need, false);
        slabs[idx].used = need;
        return {idx, 0};
    }

    static uint32_t factor_mode_for(const Matrix& m) {
        return (m.scale.type == 0 && m.bias.type == 0) ? 0u : 1u;
    }

    static size_t estimate_matrix_bytes(const Matrix& m) {
        size_t w_bytes = size_t(m.rows) * size_t(m.cols) * size_t(m.bits) / 8;
        size_t groups = size_t(m.rows) * size_t(m.cols / 64);
        size_t f_bytes = groups * (factor_mode_for(m) == 0u ? 4u : 8u);
        return align16(w_bytes) + align16(f_bytes);
    }

    static void copy_factors(uint8_t* dst, const Matrix& m, size_t row_start, size_t nrows, uint32_t fmode) {
        const size_t groups_per_row = size_t(m.cols / 64);
        const size_t g_start = row_start * groups_per_row;
        const size_t g_count = nrows * groups_per_row;
        if (fmode == 0u) {
            auto out = reinterpret_cast<uint32_t*>(dst);
            for (size_t i = 0; i < g_count; ++i) {
                uint16_t sc, bi;
                std::memcpy(&sc, m.scale.p + (g_start + i) * 2, 2);
                std::memcpy(&bi, m.bias.p + (g_start + i) * 2, 2);
                out[i] = uint32_t(sc) | (uint32_t(bi) << 16u);
            }
        } else {
            auto out = reinterpret_cast<float*>(dst);
            for (size_t i = 0; i < g_count; ++i) {
                out[2 * i + 0] = m.scale.at(g_start + i);
                out[2 * i + 1] = m.bias.at(g_start + i);
            }
        }
    }

    GpuMatrix upload_matrix(const Matrix& m, bool allow_chunk = true, bool release_mmap = true) {
        check(!device_lost, "Vulkan device lost");
        check((m.bits == 2 || m.bits == 8) && m.banks == 1 && m.rows > 0 && m.cols > 0 && m.cols % 64 == 0,
              "Vulkan upload expects packed Q2/Q8 bank=1");
        size_t total_est = estimate_matrix_bytes(m);
        check(can_fit_more(total_est), "GPU budget exceeded");

        GpuMatrix gm;
        gm.rows = uint32_t(m.rows);
        gm.cols = uint32_t(m.cols);
        gm.bits = m.bits;
        gm.factor_mode = factor_mode_for(m);

        const size_t row_w_bytes = size_t(m.cols) * size_t(m.bits) / 8;
        const size_t row_f_bytes = size_t(m.cols / 64) * (gm.factor_mode == 0u ? 4u : 8u);
        const size_t row_total = row_w_bytes + row_f_bytes;
        const size_t max_chunk_bytes = allow_chunk ? (slab_target_bytes / 2) : slab_target_bytes;
        size_t rows_per_chunk = std::max<size_t>(4, (max_chunk_bytes / std::max<size_t>(1, row_total)) & ~size_t(3));
        if (rows_per_chunk > kMaxDispatchRows) rows_per_chunk = kMaxDispatchRows;
        if (rows_per_chunk > size_t(m.rows)) rows_per_chunk = size_t(m.rows);

        for (size_t r = 0; r < size_t(m.rows); r += rows_per_chunk) {
            size_t nr = std::min(rows_per_chunk, size_t(m.rows) - r);
            size_t w_sz = nr * row_w_bytes;
            size_t f_sz = nr * row_f_bytes;
            size_t need = align16(w_sz) + align16(f_sz);
            auto [sidx, off] = alloc_in_slab(need);
            uint8_t* base = slabs[sidx].mapped + off;
            const uint8_t* src_w = m.weights.p + r * row_w_bytes;
            std::memcpy(base, src_w, w_sz);
            size_t f_byte_off = off + align16(w_sz);
            copy_factors(slabs[sidx].mapped + f_byte_off, m, r, nr, gm.factor_mode);

            GpuChunk ch;
            ch.slab_idx = uint32_t(sidx);
            ch.row_start = uint32_t(r);
            ch.rows = uint32_t(nr);
            ch.w_off = uint32_t((m.bits == 8) ? (off / 16u) : (off / 4u));
            ch.f_off = uint32_t(f_byte_off / 4u);
            gm.chunks.push_back(ch);
            gm.gpu_bytes += need;
            used_weight_bytes += need;
        }

        if (release_mmap) {
            size_t total_w = size_t(m.rows) * row_w_bytes;
            sysmon::advise_dontneed(m.weights.p, total_w);
            size_t f_elem = (m.scale.type == 2) ? 4 : 2;
            sysmon::advise_dontneed(m.scale.p, m.scale.count * f_elem);
            sysmon::advise_dontneed(m.bias.p, m.bias.count * f_elem);
        }
        return gm;
    }

    // Initialize fixed-capacity LRU cache for Q2 routed experts.
    bool init_expert_cache(const Matrix& gate_sample, const Matrix& down_sample, size_t max_bytes) {
        if (gate_sample.bits != 2 || down_sample.bits != 2) return false;
        size_t g_sz = estimate_matrix_bytes(gate_sample);
        size_t d_sz = estimate_matrix_bytes(down_sample);
        size_t slot_bytes = align16(g_sz * 2 + d_sz);
        size_t avail = (budget_bytes > used_weight_bytes) ? (budget_bytes - used_weight_bytes) : 0;
        size_t cap_bytes = std::min(avail, max_bytes);
        if (cap_bytes < slot_bytes * 4) return false;
        size_t max_slab = std::min(cap_bytes, size_t(props.limits.maxStorageBufferRange));
        size_t nslots = max_slab / slot_bytes;
        if (nslots < 4) return false;
        size_t actual_bytes = nslots * slot_bytes;
        size_t sidx = create_slab(actual_bytes, true);
        used_weight_bytes += actual_bytes;

        expert_cache.enabled = true;
        expert_cache.capacity_slots = nslots;
        expert_cache.slot_bytes = slot_bytes;
        expert_cache.slab_idx = sidx;
        expert_cache.pool.resize(nslots);
        expert_cache.lru.clear();
        expert_cache.index.clear();
        expert_cache.freq.clear();
        expert_cache.hits = 0;
        expert_cache.misses = 0;
        expert_cache.admission_skips = 0;
        for (size_t i = 0; i < nslots; ++i) {
            expert_cache.pool[i].slab_idx = sidx;
            expert_cache.pool[i].byte_off = i * slot_bytes;
            expert_cache.pool[i].byte_len = slot_bytes;
            expert_cache.pool[i].key = UINT64_MAX;
            expert_cache.lru.push_back(i);
        }
        fprintf(stderr, "Vulkan Q2 ExpertCache: %zu slots (%zu MiB)\n",
                nslots, actual_bytes / (size_t(1024) * 1024));
        return true;
    }

    bool expert_cache_contains(uint64_t key) const {
        if (!expert_cache.enabled) return false;
        return expert_cache.index.find(key) != expert_cache.index.end();
    }

    void expert_cache_record_access(uint64_t key) {
        auto& ec = expert_cache;
        if (!ec.enabled) return;
        auto it = ec.freq.find(key);
        if (it != ec.freq.end()) {
            if (it->second < UINT32_MAX) ++it->second;
            return;
        }
        if (ec.freq.size() >= ExpertCache::kMaxFreqEntries) {
            for (auto fit = ec.freq.begin(); fit != ec.freq.end(); ) {
                fit->second >>= 1;
                if (fit->second == 0u) fit = ec.freq.erase(fit);
                else ++fit;
            }
            if (ec.freq.size() >= ExpertCache::kMaxFreqEntries) {
                ec.freq.clear();
            }
        }
        ec.freq.emplace(key, 1u);
    }

    void trim_expert_cache(size_t keep_slots = 0) {
        if (!expert_cache.enabled) return;
        if (expert_cache.index.size() <= keep_slots) return;
        // Wait for any in-flight GPU work before invalidating cached slots.
        wait_slot(0);
        wait_slot(1);
        if (keep_slots == 0) {
            expert_cache.index.clear();
            expert_cache.freq.clear();
            for (auto& slot : expert_cache.pool) {
                slot.key = UINT64_MAX;
                slot.gate = GpuMatrix{};
                slot.up = GpuMatrix{};
                slot.down = GpuMatrix{};
            }
            return;
        }
        // Evict least-recently-used occupied entries from back; MRU slots stay contiguous at front.
        auto it = expert_cache.lru.rbegin();
        while (expert_cache.index.size() > keep_slots && it != expert_cache.lru.rend()) {
            size_t slot_id = *it;
            ++it;
            auto& slot = expert_cache.pool[slot_id];
            if (slot.key != UINT64_MAX) {
                expert_cache.index.erase(slot.key);
                slot.key = UINT64_MAX;
                slot.gate = GpuMatrix{};
                slot.up = GpuMatrix{};
                slot.down = GpuMatrix{};
            }
        }
    }

    const ExpertSlot* expert_cache_get(uint64_t key, const Matrix& gate, const Matrix& up,
                                       const Matrix& down, int expert_idx,
                                       bool force_admit = false) {
        if (!expert_cache.enabled || device_lost) return nullptr;
        auto it = expert_cache.index.find(key);
        if (it != expert_cache.index.end()) {
            ++expert_cache.hits;
            expert_cache_record_access(key);
            size_t slot_id = *it->second;
            expert_cache.lru.erase(it->second);
            expert_cache.lru.push_front(slot_id);
            it->second = expert_cache.lru.begin();
            return &expert_cache.pool[slot_id];
        }
        ++expert_cache.misses;
        expert_cache_record_access(key);
        uint32_t seen = 1u;
        auto fit = expert_cache.freq.find(key);
        if (fit != expert_cache.freq.end()) seen = fit->second;
        // 2-hit frequency admission filter: avoid one-hit-wonder LRU thrashing unless forced.
        if (!force_admit && seen < 2u) {
            ++expert_cache.admission_skips;
            return nullptr;
        }
        if (expert_idx < 0 || expert_cache.lru.empty() ||
            gate.bits != 2 || up.bits != 2 || down.bits != 2 ||
            gate.cols % 64 != 0 || up.cols % 64 != 0 || down.cols % 64 != 0) {
            return nullptr;
        }
        const size_t need_bytes = estimate_matrix_bytes(gate) + estimate_matrix_bytes(up) + estimate_matrix_bytes(down);
        if (need_bytes > expert_cache.slot_bytes) return nullptr;

        // Ensure no in-flight GPU command reads from the slot we are about to overwrite.
        wait_slot(0);
        wait_slot(1);
        // Evict LRU slot
        size_t slot_id = expert_cache.lru.back();
        expert_cache.lru.pop_back();
        auto& slot = expert_cache.pool[slot_id];
        if (slot.key != UINT64_MAX) {
            expert_cache.index.erase(slot.key);
        }
        auto write_bank = [&](const Matrix& m, size_t off) -> std::pair<GpuMatrix, size_t> {
            size_t row_w = size_t(m.cols) * 2 / 8;
            size_t w_sz = size_t(m.rows) * row_w;
            uint32_t fmode = factor_mode_for(m);
            size_t f_sz = size_t(m.rows) * size_t(m.cols / 64) * (fmode == 0u ? 4u : 8u);
            uint8_t* slab_p = slabs[slot.slab_idx].mapped;
            size_t r0 = size_t(expert_idx) * size_t(m.rows);
            std::memcpy(slab_p + off, m.weights.p + r0 * row_w, w_sz);
            size_t f_off = off + align16(w_sz);
            copy_factors(slab_p + f_off, m, r0, size_t(m.rows), fmode);
            GpuMatrix gm;
            gm.rows = uint32_t(m.rows);
            gm.cols = uint32_t(m.cols);
            gm.bits = 2;
            gm.factor_mode = fmode;
            gm.chunks.push_back({uint32_t(slot.slab_idx), 0u, uint32_t(m.rows),
                                 uint32_t(off / 4u), uint32_t(f_off / 4u)});
            size_t used = align16(w_sz) + align16(f_sz);
            return {gm, used};
        };
        size_t cur = slot.byte_off;
        auto [g_gm, g_u] = write_bank(gate, cur);
        cur += g_u;
        auto [u_gm, u_u] = write_bank(up, cur);
        cur += u_u;
        auto [d_gm, d_u] = write_bank(down, cur);
        (void)d_u;
        slot.gate = std::move(g_gm);
        slot.up = std::move(u_gm);
        slot.down = std::move(d_gm);
        slot.key = key;
        expert_cache.lru.push_front(slot_id);
        expert_cache.index[key] = expert_cache.lru.begin();
        return &slot;
    }

    int acquire_slot() {
        check(!device_lost, "Vulkan device lost");
        int s = next_slot;
        next_slot ^= 1;
        wait_slot(s);
        VkResult rc = vkResetCommandBuffer(slots[s].cmd, 0);
        if (rc != VK_SUCCESS) {
            safe_reset_on_error();
            ok(rc);
        }
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(slots[s].cmd, &begin);
        if (rc != VK_SUCCESS) {
            safe_reset_on_error();
            ok(rc);
        }
        return s;
    }

    void wait_slot(int s) {
        if (s < 0 || s >= 2 || !slots[s].in_flight) return;
        if (device_lost) {
            slots[s].in_flight = false;
            throw std::runtime_error("Vulkan device lost");
        }
        VkResult rc = vkWaitForFences(dev, 1, &slots[s].fence, VK_TRUE, UINT64_MAX);
        if (rc != VK_SUCCESS) {
            safe_reset_on_error();
            ok(rc);
        }
        rc = vkResetFences(dev, 1, &slots[s].fence);
        if (rc != VK_SUCCESS) {
            safe_reset_on_error();
            ok(rc);
        }
        slots[s].in_flight = false;
    }

    void submit_slot(int s) {
        VkResult rc = vkEndCommandBuffer(slots[s].cmd);
        if (rc != VK_SUCCESS) {
            safe_reset_on_error();
            ok(rc);
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &slots[s].cmd;
        rc = vkQueueSubmit(queue, 1, &si, slots[s].fence);
        if (rc != VK_SUCCESS) {
            safe_reset_on_error();
            ok(rc);
        }
        slots[s].in_flight = true;
    }

    void record_barrier(VkCommandBuffer cmd, VkAccessFlags src, VkAccessFlags dst,
                        VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = src;
        mb.dstAccessMask = dst;
        vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void record_matvec(VkCommandBuffer cmd, const GpuMatrix& gm, uint32_t x_off_bytes, uint32_t y_off_bytes) {
        VkPipeline pipe = (gm.bits == 8) ? pipe_q8_mv : pipe_q2_mv;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        const uint32_t w_row_units = gm.cols >> 4u; // Q8: uvec4 (16w); Q2: uint (16w)
        const uint32_t groups_per_row = gm.cols >> 6u;
        const uint32_t f_row_units = (gm.factor_mode == 0u) ? groups_per_row : (groups_per_row * 2u);
        for (const auto& ch : gm.chunks) {
            check(ch.slab_idx < slabs.size(), "invalid slab index");
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mat_pl, 0, 1,
                                    &slabs[ch.slab_idx].dset, 0, nullptr);
            for (uint32_t sub_r = 0u; sub_r < ch.rows; sub_r += kMaxDispatchRows) {
                uint32_t sub_rows = std::min(kMaxDispatchRows, ch.rows - sub_r);
                uint32_t groups = (sub_rows + 3u) / 4u;
                uint32_t gx = std::min(groups, max_wg_x);
                uint32_t gy = (groups + gx - 1u) / gx;
                check(gy <= max_wg_y, "matvec dispatch exceeds max_wg_y");
                MatvecPC pc{
                    sub_rows, gm.cols, gx,
                    ch.w_off + sub_r * w_row_units,
                    ch.f_off + sub_r * f_row_units,
                    x_off_bytes / 16u,
                    (y_off_bytes / 4u) + ch.row_start + sub_r,
                    gm.factor_mode
                };
                vkCmdPushConstants(cmd, mat_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, gx, gy, 1);
            }
        }
    }

    void record_gemm(VkCommandBuffer cmd, const GpuMatrix& gm, uint32_t batch,
                     uint32_t x_off_bytes, uint32_t y_off_bytes) {
        if (batch == 0u) return;
        VkPipeline pipe = (gm.bits == 8) ? pipe_q8_gemm : pipe_q2_gemm;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        uint32_t gz = (batch + 3u) / 4u;
        check(gz <= max_wg_z, "GEMM batch exceeds max_wg_z");
        const uint32_t w_row_units = gm.cols >> 4u;
        const uint32_t groups_per_row = gm.cols >> 6u;
        const uint32_t f_row_units = (gm.factor_mode == 0u) ? groups_per_row : (groups_per_row * 2u);
        for (const auto& ch : gm.chunks) {
            check(ch.slab_idx < slabs.size(), "invalid slab index");
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mat_pl, 0, 1,
                                    &slabs[ch.slab_idx].dset, 0, nullptr);
            for (uint32_t sub_r = 0u; sub_r < ch.rows; sub_r += kMaxDispatchRows) {
                uint32_t sub_rows = std::min(kMaxDispatchRows, ch.rows - sub_r);
                uint32_t groups = (sub_rows + 3u) / 4u;
                uint32_t gx = std::min(groups, max_wg_x);
                uint32_t gy = (groups + gx - 1u) / gx;
                check(gy <= max_wg_y, "GEMM dispatch exceeds max_wg_y");
                GemmPC pc{
                    sub_rows, gm.cols, gx,
                    ch.w_off + sub_r * w_row_units,
                    ch.f_off + sub_r * f_row_units,
                    x_off_bytes / 16u,
                    (y_off_bytes / 4u) + ch.row_start + sub_r,
                    gm.factor_mode,
                    batch,
                    gm.rows
                };
                vkCmdPushConstants(cmd, mat_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, gx, gy, gz);
            }
        }
    }

    void record_fused(VkCommandBuffer cmd, uint32_t op, uint32_t count,
                      uint32_t a_off_bytes, uint32_t b_off_bytes, float param = 0.f) {
        if (count == 0u) return;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fused);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fused_pl, 0, 1,
                                &fused_dset, 0, nullptr);
        uint32_t max_items = max_wg_x * 256u;
        for (uint32_t done = 0u; done < count; done += max_items) {
            uint32_t chunk = std::min(max_items, count - done);
            FusedPC pc{op, chunk, (a_off_bytes / 4u) + done, (b_off_bytes / 4u) + done, param};
            vkCmdPushConstants(cmd, fused_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (chunk + 255u) / 256u, 1, 1);
        }
    }

    // Synchronous single matvec.
    void run_matvec(const GpuMatrix& gm, const float* x, float* y) {
        check(!device_lost, "Vulkan device lost");
        check(x != nullptr && y != nullptr, "null matvec buffer");
        const size_t x_sz = align16(size_t(gm.cols) * 4);
        const size_t y_sz = align16(size_t(gm.rows) * 4);
        check(x_sz + y_sz <= scratch_bytes / 2, "Vulkan scratch overflow");
        int s = acquire_slot();
        uint32_t base = uint32_t(slots[s].scratch_base);
        std::memcpy(scratch_ptr + base, x, size_t(gm.cols) * 4);
        record_matvec(slots[s].cmd, gm, base, base + uint32_t(x_sz));
        record_barrier(slots[s].cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        submit_slot(s);
        wait_slot(s);
        std::memcpy(y, scratch_ptr + base + x_sz, size_t(gm.rows) * 4);
    }

    // Submit multiple matvecs sharing the SAME input vector x in ONE command buffer!
    AsyncBatch submit_multi_matvec(const float* x, int cols,
                                   const std::vector<std::pair<const GpuMatrix*, float*>>& targets) {
        AsyncBatch batch;
        if (targets.empty()) return batch;
        check(!device_lost, "Vulkan device lost");
        check(x != nullptr && cols > 0, "invalid multi_matvec input");
        const size_t half_cap = scratch_bytes / 2;
        size_t need = align16(size_t(cols) * 4);
        for (const auto& [gm, dst] : targets) {
            check(gm != nullptr && dst != nullptr, "null multi_matvec target");
            check(gm->cols == uint32_t(cols), "multi_matvec cols mismatch");
            need += align16(size_t(gm->rows) * 4);
        }
        check(need <= half_cap, "Vulkan multi scratch overflow");
        int s = acquire_slot();
        batch.slot = s;
        uint32_t base = uint32_t(slots[s].scratch_base);
        uint32_t cur = uint32_t(align16(size_t(cols) * 4));
        std::memcpy(scratch_ptr + base, x, size_t(cols) * 4);
        for (const auto& [gm, dst] : targets) {
            uint32_t y_sz = uint32_t(align16(size_t(gm->rows) * 4));
            record_matvec(slots[s].cmd, *gm, base, base + cur);
            batch.copies.push_back({(base + cur) / 4u, {dst, gm->rows}});
            cur += y_sz;
        }
        record_barrier(slots[s].cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        submit_slot(s);
        return batch;
    }

    void wait_batch(AsyncBatch& batch) {
        if (!batch.active()) return;
        int slot = batch.slot;
        try {
            wait_slot(slot);
        } catch (...) {
            batch.slot = -1;
            batch.copies.clear();
            throw;
        }
        const float* sp = reinterpret_cast<const float*>(scratch_ptr);
        for (const auto& [off_f, dst_cnt] : batch.copies) {
            std::memcpy(dst_cnt.first, sp + off_f, size_t(dst_cnt.second) * 4);
        }
        batch.slot = -1;
        batch.copies.clear();
    }

    // Fused Hyper-Connection mix in ONE async command buffer:
    //   down (u -> z[0..down.rows)) [+ optional inject_opt (u -> inj[0..H)) when down.rows == R]
    //   -> barrier
    //   -> fused_ops op=1 (z[i] = silu(z[i] * (1/H)) for i in [0, R))
    //   -> barrier
    //   -> up (z[0..R) -> gate_out[0..HD))
    // Reads back gate_out (size HD) and inject_out (size H, raw logits BEFORE sigmoid).
    AsyncBatch submit_hc_mix_async(const GpuMatrix& down, const GpuMatrix* inject_opt,
                                   const GpuMatrix& up, const float* u,
                                   int HD, int R, int H,
                                   float* gate_out, float* inject_out) {
        check(!device_lost, "Vulkan device lost");
        check(HD > 0 && R > 0 && H > 0, "invalid HC dimensions");
        check(u != nullptr && gate_out != nullptr, "null HC buffer");
        check(down.cols == uint32_t(HD), "HC down cols mismatch");
        check(up.rows == uint32_t(HD) && up.cols == uint32_t(R), "HC up shape mismatch");
        const bool fused_inject = (down.rows == uint32_t(R + H));
        check(fused_inject || down.rows == uint32_t(R), "HC down rows mismatch");
        const bool use_inject_opt = (!fused_inject && inject_opt != nullptr && inject_out != nullptr);
        if (use_inject_opt) {
            check(inject_opt->rows == uint32_t(H) && inject_opt->cols == uint32_t(HD),
                  "HC inject shape mismatch");
        }
        if (inject_out != nullptr) {
            check(fused_inject || use_inject_opt, "HC inject_out requested without inject weights");
        }

        const size_t u_sz = align16(size_t(HD) * 4);
        const size_t z_sz = align16(size_t(down.rows) * 4);
        const size_t inj_sz = use_inject_opt ? align16(size_t(H) * 4) : 0;
        const size_t g_sz = align16(size_t(HD) * 4);
        check(u_sz + z_sz + inj_sz + g_sz <= scratch_bytes / 2, "Vulkan HC scratch overflow");

        AsyncBatch batch;
        int s = acquire_slot();
        batch.slot = s;
        const uint32_t base = uint32_t(slots[s].scratch_base);
        const uint32_t u_off = base;
        const uint32_t z_off = u_off + uint32_t(u_sz);
        const uint32_t inj_off = z_off + uint32_t(z_sz);
        const uint32_t g_off = inj_off + uint32_t(inj_sz);
        std::memcpy(scratch_ptr + u_off, u, size_t(HD) * 4);

        record_matvec(slots[s].cmd, down, u_off, z_off);
        if (use_inject_opt) {
            record_matvec(slots[s].cmd, *inject_opt, u_off, inj_off);
        }
        record_barrier(slots[s].cmd,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        record_fused(slots[s].cmd, 1u, uint32_t(R), z_off, z_off, 1.0f / float(H));
        record_barrier(slots[s].cmd,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        record_matvec(slots[s].cmd, up, z_off, g_off);
        record_barrier(slots[s].cmd,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT);

        batch.copies.push_back({g_off / 4u, {gate_out, uint32_t(HD)}});
        if (inject_out != nullptr) {
            uint32_t raw_inj_off_f = fused_inject ? (z_off / 4u + uint32_t(R)) : (inj_off / 4u);
            batch.copies.push_back({raw_inj_off_f, {inject_out, uint32_t(H)}});
        }
        submit_slot(s);
        return batch;
    }

    // Fused entire SwiGLU expert (gate + up -> silu_mul -> down) in ONE async command buffer!
    AsyncBatch submit_expert_async(const GpuMatrix& gate, const GpuMatrix& up, const GpuMatrix& down,
                                   const float* x, int cols, float* out) {
        check(!device_lost, "Vulkan device lost");
        check(x != nullptr && out != nullptr && cols > 0, "invalid expert buffer");
        const size_t x_sz = align16(size_t(cols) * 4);
        const size_t g_sz = align16(size_t(gate.rows) * 4);
        const size_t u_sz = align16(size_t(up.rows) * 4);
        const size_t y_sz = align16(size_t(down.rows) * 4);
        check(x_sz + g_sz + u_sz + y_sz <= scratch_bytes / 2, "Vulkan expert scratch overflow");
        AsyncBatch batch;
        int s = acquire_slot();
        batch.slot = s;
        uint32_t base = uint32_t(slots[s].scratch_base);
        uint32_t x_off = base;
        uint32_t g_off = x_off + uint32_t(x_sz);
        uint32_t u_off = g_off + uint32_t(g_sz);
        uint32_t y_off = u_off + uint32_t(u_sz);
        std::memcpy(scratch_ptr + x_off, x, size_t(cols) * 4);

        record_matvec(slots[s].cmd, gate, x_off, g_off);
        record_matvec(slots[s].cmd, up, x_off, u_off);
        record_barrier(slots[s].cmd,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        record_fused(slots[s].cmd, 0u, gate.rows, g_off, u_off);
        record_barrier(slots[s].cmd,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        record_matvec(slots[s].cmd, down, g_off, y_off);
        record_barrier(slots[s].cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        batch.copies.push_back({y_off / 4u, {out, down.rows}});
        submit_slot(s);
        return batch;
    }

    // Batched GEMM (for prefill): X [batch x cols], Y [batch x rows].
    void run_gemm(const GpuMatrix& gm, const float* X, int batch, float* Y) {
        if (batch <= 1) {
            run_matvec(gm, X, Y);
            return;
        }
        check(!device_lost, "Vulkan device lost");
        const size_t half_cap = scratch_bytes / 2;
        const size_t x_sz = align16(size_t(batch) * size_t(gm.cols) * 4);
        const size_t y_sz = align16(size_t(batch) * size_t(gm.rows) * 4);
        if (x_sz + y_sz > half_cap) {
            int sub = std::max(1, int((half_cap / 2) / std::max<size_t>(1, size_t(gm.rows + gm.cols) * 4)));
            for (int t = 0; t < batch; t += sub) {
                int n = std::min(sub, batch - t);
                run_gemm(gm, X + size_t(t) * gm.cols, n, Y + size_t(t) * gm.rows);
            }
            return;
        }
        int s = acquire_slot();
        uint32_t base = uint32_t(slots[s].scratch_base);
        std::memcpy(scratch_ptr + base, X, size_t(batch) * size_t(gm.cols) * 4);
        record_gemm(slots[s].cmd, gm, uint32_t(batch), base, base + uint32_t(x_sz));
        record_barrier(slots[s].cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        submit_slot(s);
        wait_slot(s);
        std::memcpy(Y, scratch_ptr + base + x_sz, size_t(batch) * size_t(gm.rows) * 4);
    }

    // Batched fused expert GEMM (gate+up -> silu_mul -> down) in ONE command buffer!
    void run_expert_gemm(const GpuMatrix& gate, const GpuMatrix& up, const GpuMatrix& down,
                         const float* X, int batch, float* Y) {
        if (batch <= 1) {
            auto b = submit_expert_async(gate, up, down, X, int(gate.cols), Y);
            wait_batch(b);
            return;
        }
        check(!device_lost, "Vulkan device lost");
        const size_t half_cap = scratch_bytes / 2;
        const size_t x_sz = align16(size_t(batch) * gate.cols * 4);
        const size_t g_sz = align16(size_t(batch) * gate.rows * 4);
        const size_t u_sz = align16(size_t(batch) * up.rows * 4);
        const size_t y_sz = align16(size_t(batch) * down.rows * 4);
        if (x_sz + g_sz + u_sz + y_sz > half_cap) {
            int half = batch / 2;
            run_expert_gemm(gate, up, down, X, half, Y);
            run_expert_gemm(gate, up, down, X + size_t(half) * gate.cols, batch - half, Y + size_t(half) * down.rows);
            return;
        }
        int s = acquire_slot();
        uint32_t base = uint32_t(slots[s].scratch_base);
        uint32_t x_off = base;
        uint32_t g_off = x_off + uint32_t(x_sz);
        uint32_t u_off = g_off + uint32_t(g_sz);
        uint32_t y_off = u_off + uint32_t(u_sz);
        std::memcpy(scratch_ptr + x_off, X, size_t(batch) * gate.cols * 4);
        record_gemm(slots[s].cmd, gate, uint32_t(batch), x_off, g_off);
        record_gemm(slots[s].cmd, up, uint32_t(batch), x_off, u_off);
        record_barrier(slots[s].cmd,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        record_fused(slots[s].cmd, 0u, uint32_t(batch) * gate.rows, g_off, u_off);
        record_barrier(slots[s].cmd,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        record_gemm(slots[s].cmd, down, uint32_t(batch), g_off, y_off);
        record_barrier(slots[s].cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        submit_slot(s);
        wait_slot(s);
        std::memcpy(Y, scratch_ptr + y_off, size_t(batch) * down.rows * 4);
    }

    // Convenience: validate fused silu_mul directly on GPU.
    void run_fused_silu_mul(float* gate, const float* up, uint32_t count) {
        check(!device_lost, "Vulkan device lost");
        check(gate != nullptr && up != nullptr, "null fused buffer");
        const size_t sz = align16(size_t(count) * 4);
        check(sz * 2 <= scratch_bytes / 2, "fused scratch overflow");
        int s = acquire_slot();
        uint32_t base = uint32_t(slots[s].scratch_base);
        std::memcpy(scratch_ptr + base, gate, size_t(count) * 4);
        std::memcpy(scratch_ptr + base + sz, up, size_t(count) * 4);
        record_fused(slots[s].cmd, 0u, count, base, base + uint32_t(sz));
        record_barrier(slots[s].cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        submit_slot(s);
        wait_slot(s);
        std::memcpy(gate, scratch_ptr + base, size_t(count) * 4);
    }
};

// Thin wrapper preserving the existing Projection interface used by tests/check_vk.cpp.
struct Projection {
    Runtime& rt;
    GpuMatrix mat;
    explicit Projection(Runtime& r) : rt(r) {}
    void build(const Matrix& m) {
        mat = rt.upload_matrix(m, true, false);
    }
    V run(const V& x) {
        check(x.size() == mat.cols, "Vulkan input shape");
        V result(mat.rows);
        rt.run_matvec(mat, x.data(), result.data());
        return result;
    }
    V run_batch(const V& X, int batch) {
        check(X.size() == size_t(batch) * mat.cols, "Vulkan batch input shape");
        V result(size_t(batch) * mat.rows);
        rt.run_gemm(mat, X.data(), batch, result.data());
        return result;
    }
};

}  // namespace gpu
