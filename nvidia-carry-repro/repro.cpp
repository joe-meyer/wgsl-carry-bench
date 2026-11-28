// Minimal Vulkan reproducer: OpIAddCarry / OpUMulExtended compile to about twice the work of the
// equivalent 64-bit integer code on NVIDIA's Vulkan driver.
//
// Runs each SPIR-V compute shader given on the command line (all built from mul.comp: a per-thread
// N-limb schoolbook multiply), checks one repetition against a CPU reference, then times it with GPU
// timestamps. Rate = threads x (R_long - R_short) / (t_long - t_short), reported in billions of
// 32x32 multiply-accumulate steps per second (N*N per multiply).
//
//   ./repro N shader.spv [shader.spv ...]      (optional: REPRO_DEVICE=<index>)
//
// Needs only the Vulkan headers and loader (any recent Vulkan SDK). Device needs shaderInt64.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define VK(x)                                                                    \
    do {                                                                         \
        VkResult r_ = (x);                                                       \
        if (r_ != VK_SUCCESS) {                                                  \
            fprintf(stderr, "%s failed: %d (line %d)\n", #x, (int)r_, __LINE__); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

static const uint32_t THREADS = 1u << 16;
static const uint32_t WG = 64;

static std::vector<uint32_t> load_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    size_t n = (size_t)f.tellg();
    std::vector<uint32_t> words(n / 4);
    f.seekg(0);
    f.read((char*)words.data(), (std::streamsize)n);
    return words;
}

static void host_mul(int n, const uint32_t* a, const uint32_t* b, uint32_t* t) {
    for (int k = 0; k < 2 * n; k++) t[k] = 0;
    for (int i = 0; i < n; i++) {
        uint64_t c = 0;
        for (int j = 0; j < n; j++) {
            uint64_t p = (uint64_t)a[i] * b[j] + t[i + j] + c;
            t[i + j] = (uint32_t)p;
            c = p >> 32;
        }
        t[i + n] = (uint32_t)c;
    }
}

struct Buf {
    VkBuffer buf;
    VkDeviceMemory mem;
    void* map;
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s N shader.spv [shader.spv ...]\n", argv[0]); return 1; }
    const int n = atoi(argv[1]);
    const uint32_t words_per_thread = 2u * (uint32_t)n;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    VK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t ndev = 0;
    VK(vkEnumeratePhysicalDevices(inst, &ndev, nullptr));
    std::vector<VkPhysicalDevice> devs(ndev);
    VK(vkEnumeratePhysicalDevices(inst, &ndev, devs.data()));
    int pick = -1;
    if (const char* e = getenv("REPRO_DEVICE")) pick = atoi(e);
    for (uint32_t i = 0; pick < 0 && i < ndev; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pick = (int)i;
    }
    if (pick < 0 || pick >= (int)ndev) { fprintf(stderr, "no device (set REPRO_DEVICE)\n"); return 1; }
    VkPhysicalDevice pd = devs[pick];

    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &drv;
    vkGetPhysicalDeviceProperties2(pd, &props2);
    const VkPhysicalDeviceProperties& props = props2.properties;
    printf("%s, driver %s %s, %u threads, workgroup %u, N=%d (%d-bit)\n", props.deviceName, drv.driverName,
           drv.driverInfo, THREADS, WG, n, 32 * n);

    VkPhysicalDeviceFeatures feats;
    vkGetPhysicalDeviceFeatures(pd, &feats);
    if (!feats.shaderInt64) { fprintf(stderr, "device has no shaderInt64\n"); return 1; }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits) { qfi = i; break; }
    if (qfi == UINT32_MAX) { fprintf(stderr, "no compute queue with timestamps\n"); return 1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfi;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures enable{};
    enable.shaderInt64 = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &enable;
    VkDevice dev;
    VK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qfi, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    auto make_buf = [&](VkDeviceSize size, VkBufferUsageFlags usage) {
        Buf b{};
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage = usage;
        VK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { type = i; break; }
        if (type == UINT32_MAX) { fprintf(stderr, "no host-visible memory\n"); exit(1); }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        VK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        VK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        VK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
        return b;
    };
    const VkDeviceSize data_bytes = 4ull * words_per_thread * THREADS;
    Buf params = make_buf(16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    Buf inp = make_buf(data_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buf out = make_buf(data_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // Inputs: a and b per thread (n words each); thread 0 is all ones times all ones.
    uint32_t* in = (uint32_t*)inp.map;
    uint64_t s = 0x9e3779b97f4a7c15ull;
    for (uint64_t k = 0; k < (uint64_t)words_per_thread * THREADS; k++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        in[k] = (uint32_t)s;
    }
    for (uint32_t k = 0; k < words_per_thread; k++) in[k] = 0xffffffffu;

    VkDescriptorSetLayoutBinding binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 3;
    dslci.pBindings = binds;
    VkDescriptorSetLayout dsl;
    VK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout pl;
    VK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    VkDescriptorPool dpool;
    VK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    VK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi[3] = {{params.buf, 0, VK_WHOLE_SIZE}, {inp.buf, 0, VK_WHOLE_SIZE}, {out.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) {
        w[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = ds;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfi;
    VkCommandPool cpool;
    VK(vkCreateCommandPool(dev, &cpci, nullptr, &cpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp;
    VK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK(vkCreateFence(dev, &fci, nullptr, &fence));

    for (int f = 2; f < argc; f++) {
        std::vector<uint32_t> code = load_spv(argv[f]);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule sm;
        VK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = sm;
        cpi.stage.pName = "main";
        cpi.layout = pl;
        VkPipeline pipe;
        VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));

        auto run = [&](uint32_t reps) -> double {
            uint32_t* pp = (uint32_t*)params.map;
            pp[0] = THREADS; pp[1] = reps; pp[2] = 0; pp[3] = 0;
            VK(vkResetCommandBuffer(cb, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK(vkBeginCommandBuffer(cb, &bi));
            vkCmdResetQueryPool(cb, qp, 0, 2);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            vkCmdDispatch(cb, THREADS / WG, 1, 1);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
            VK(vkEndCommandBuffer(cb));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            VK(vkQueueSubmit(queue, 1, &si, fence));
            VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(vkResetFences(dev, 1, &fence));
            uint64_t ts[2];
            VK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            return (double)(ts[1] - ts[0]) * props.limits.timestampPeriod * 1e-9;
        };

        run(1);
        const uint32_t* o = (const uint32_t*)out.map;
        std::vector<uint32_t> ref(words_per_thread);
        bool ok = true;
        for (uint32_t t = 0; t < 256 && ok; t++) {
            host_mul(n, &in[t * words_per_thread], &in[t * words_per_thread + n], ref.data());
            ok = memcmp(&o[t * words_per_thread], ref.data(), 4 * words_per_thread) == 0;
        }
        if (!ok) { printf("%-40s WRONG RESULT\n", argv[f]); continue; }

        auto best = [&](uint32_t reps, int k) { double b = 1e30; for (int i = 0; i < k; i++) b = std::min(b, run(reps)); return b; };
        const uint32_t r0 = 2;
        double t0 = best(r0, 3);
        uint32_t r1 = 8;
        double t1 = best(r1, 1);
        while (t1 < 0.25 && r1 < (1u << 16)) { r1 *= 2; t1 = best(r1, 1); }
        t1 = std::min(t1, best(r1, 2));
        double rate = (double)THREADS * (r1 - r0) / (t1 - t0);
        printf("%-40s %10.2f G mac/s  (check OK, %u reps in %.0f ms)\n", argv[f], rate * n * n / 1e9, r1, t1 * 1e3);
        vkDestroyPipeline(dev, pipe, nullptr);
        vkDestroyShaderModule(dev, sm, nullptr);
    }
    vkDeviceWaitIdle(dev);
    return 0;
}
