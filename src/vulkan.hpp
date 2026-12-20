#pragma once
#include "nnapi.hpp"
#include <vulkan/vulkan_core.h>

namespace gpu {
inline void ok(VkResult rc) {check(rc==VK_SUCCESS,"Vulkan status "+std::to_string(rc));}
struct Runtime {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice dev{};
    VkQueue queue{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pl{};
    VkPipeline pipeline{};
    VkShaderModule shader{};
    VkCommandPool pool{};
    VkDescriptorPool descriptors{};
    VkPhysicalDeviceMemoryProperties memory{};
    void init(){
        VkInstanceCreateInfo ci{};
        ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ok(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count=0,family=0;
        ok(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        check(count>0,"no Vulkan devices");
        std::vector<VkPhysicalDevice> devices(count);
        ok(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        for(auto d:devices){
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(d,&props);
            if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
               props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
            uint32_t n=0;
            vkGetPhysicalDeviceQueueFamilyProperties(d,&n,nullptr);
            std::vector<VkQueueFamilyProperties> families(n);
            vkGetPhysicalDeviceQueueFamilyProperties(d,&n,families.data());
            for(uint32_t f=0;f<n;f++) if(families[f].queueFlags&VK_QUEUE_COMPUTE_BIT){
                physical=d;family=f;
                fprintf(stderr,"Vulkan GPU: %s\n",props.deviceName);
                break;
            }
            if(physical) break;
        }
        check(physical,"no hardware Vulkan compute queue");
        vkGetPhysicalDeviceMemoryProperties(physical,&memory);
        float priority=1;
        VkDeviceQueueCreateInfo qi{};
        qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};
        di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        ok(vkCreateDevice(physical,&di,nullptr,&dev));
        vkGetDeviceQueue(dev,family,0,&queue);
        VkDescriptorSetLayoutBinding bindings[4]{};
        for(uint32_t i=0;i<4;i++) bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount=4;li.pBindings=bindings;
        ok(vkCreateDescriptorSetLayout(dev,&li,nullptr,&layout));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,4};
        VkPipelineLayoutCreateInfo pi{};
        pi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount=1;pi.pSetLayouts=&layout;
        pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&range;
        ok(vkCreatePipelineLayout(dev,&pi,nullptr,&pl));
        static constexpr uint32_t code[]=
#include "q8.inc"
        ;
        VkShaderModuleCreateInfo si{};
        si.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize=sizeof(code);si.pCode=code;
        ok(vkCreateShaderModule(dev,&si,nullptr,&shader));
        VkComputePipelineCreateInfo pc{};
        pc.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pc.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pc.stage.module=shader;
        pc.stage.pName="main";pc.layout=pl;
        ok(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pc,nullptr,&pipeline));
        VkCommandPoolCreateInfo cp{};
        cp.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;cp.queueFamilyIndex=family;
        ok(vkCreateCommandPool(dev,&cp,nullptr,&pool));
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,160};
        VkDescriptorPoolCreateInfo dp{};
        dp.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp.maxSets=40;dp.poolSizeCount=1;dp.pPoolSizes=&size;
        ok(vkCreateDescriptorPool(dev,&dp,nullptr,&descriptors));
    }
    ~Runtime(){
        if(dev){
            vkDeviceWaitIdle(dev);
            vkDestroyCommandPool(dev,pool,nullptr);
            vkDestroyDescriptorPool(dev,descriptors,nullptr);
            vkDestroyPipeline(dev,pipeline,nullptr);
            vkDestroyShaderModule(dev,shader,nullptr);
            vkDestroyPipelineLayout(dev,pl,nullptr);
            vkDestroyDescriptorSetLayout(dev,layout,nullptr);
            vkDestroyDevice(dev,nullptr);
        }
        if(instance) vkDestroyInstance(instance,nullptr);
    }
};
struct Projection {
    Runtime& rt;
    VkBuffer buffers[4]{};
    VkDeviceMemory allocations[4]{};
    void* ptr[4]{};
    VkCommandBuffer cmd{};
    uint32_t cols=0,rows=0;
    explicit Projection(Runtime& r):rt(r){}
    ~Projection(){
        auto d=rt.dev;
        if(cmd) vkFreeCommandBuffers(d,rt.pool,1,&cmd);
        for(int i=0;i<4;i++){
            if(ptr[i]) vkUnmapMemory(d,allocations[i]);
            vkDestroyBuffer(d,buffers[i],nullptr);
            vkFreeMemory(d,allocations[i],nullptr);
        }
    }
    void build(const Matrix& m){
        check(m.bits==8 && m.banks==1 && m.cols%64==0 && m.rows<=65535,"expected affine Q8");
        cols=m.cols;rows=m.rows;
        auto d=rt.dev;
        VkDescriptorSet set{};
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool=rt.descriptors;alloc.descriptorSetCount=1;alloc.pSetLayouts=&rt.layout;
        ok(vkAllocateDescriptorSets(d,&alloc,&set));
        size_t sizes[]={size_t(cols)*rows,m.scale.count*8,cols*4u,rows*4u};
        for(uint32_t i=0;i<4;++i){
            VkBufferCreateInfo bi{};
            bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size=sizes[i];bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            ok(vkCreateBuffer(d,&bi,nullptr,buffers+i));
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(d,buffers[i],&req);
            uint32_t t=0;
            const uint32_t flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            for(;t<rt.memory.memoryTypeCount;++t)
                if((req.memoryTypeBits&(1u<<t)) && (rt.memory.memoryTypes[t].propertyFlags&flags)==flags) break;
            check(t<rt.memory.memoryTypeCount,"no shared coherent memory");
            VkMemoryAllocateInfo mi{};
            mi.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;mi.allocationSize=req.size;mi.memoryTypeIndex=t;
            ok(vkAllocateMemory(d,&mi,nullptr,allocations+i));
            ok(vkBindBufferMemory(d,buffers[i],allocations[i],0));
            ok(vkMapMemory(d,allocations[i],0,sizes[i],0,ptr+i));
            VkDescriptorBufferInfo info{buffers[i],0,sizes[i]};
            VkWriteDescriptorSet write{};
            write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet=set;write.dstBinding=i;write.descriptorCount=1;
            write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&info;
            vkUpdateDescriptorSets(d,1,&write,0,nullptr);
        }
        memcpy(ptr[0],m.weights.p,sizes[0]);
        auto factors=static_cast<float*>(ptr[1]);
        for(size_t i=0;i<m.scale.count;i++){
            factors[2*i]=m.scale.at(i);factors[2*i+1]=m.bias.at(i);
        }
        VkCommandBufferAllocateInfo ca{};
        ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;ca.commandPool=rt.pool;
        ca.commandBufferCount=1;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ok(vkAllocateCommandBuffers(d,&ca,&cmd));
        VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        ok(vkBeginCommandBuffer(cmd,&begin));
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,rt.pipeline);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,rt.pl,0,1,&set,0,nullptr);
        uint32_t words=cols/4;
        vkCmdPushConstants(cmd,rt.pl,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&words);
        vkCmdDispatch(cmd,rows,1,1);
        VkMemoryBarrier barrier{};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        ok(vkEndCommandBuffer(cmd));
    }
    V run(const V& x){
        check(x.size()==cols,"Vulkan input shape");
        memcpy(ptr[2],x.data(),cols*4);
        VkSubmitInfo submit{};submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
        ok(vkQueueSubmit(rt.queue,1,&submit,VK_NULL_HANDLE));
        ok(vkQueueWaitIdle(rt.queue));
        V result(rows);memcpy(result.data(),ptr[3],rows*4);
        return result;
    }
};
}
