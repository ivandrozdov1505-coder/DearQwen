#pragma once
#include "nnapi.hpp"

// OpenCL 1.2 on Android. No link-time dependency on a vendor library.
namespace gpu {
using H=void*;
using U=uint32_t;
using Bits=uint64_t;
inline void ok(int code) {check(code==0,"OpenCL error "+std::to_string(code));}
struct Api {
    H lib=nullptr;
    static H library(){
#if !defined(_WIN32)
        for(auto path:{"libOpenCL.so","/vendor/lib64/libOpenCL.so",
                       "/vendor/lib64/libOpenCL_adreno.so","libOpenCL.so.1"})
            if(H p=dlopen(path,RTLD_NOW|RTLD_LOCAL)) return p;
#endif
        throw std::runtime_error("OpenCL library unavailable");
    }
    template<class T> T symbol(const char* name){
#if !defined(_WIN32)
        if(!lib) lib=library();
        auto f=dlsym(lib,name);
        check(f!=nullptr,S("missing ")+name);
        return reinterpret_cast<T>(f);
#else
        throw std::runtime_error(S("OpenCL unavailable on Windows: ")+name);
#endif
    }
#define CL(ret,name,...) using name##Fn=ret(*)(__VA_ARGS__); name##Fn name=symbol<name##Fn>("cl" #name)
    CL(int,GetPlatformIDs,U,H*,U*);
    CL(int,GetDeviceIDs,H,Bits,U,H*,U*);
    CL(int,GetDeviceInfo,H,U,size_t,void*,size_t*);
    CL(H,CreateContext,const intptr_t*,U,const H*,void(*)(const char*,const void*,size_t,void*),void*,int*);
    CL(H,CreateCommandQueue,H,H,Bits,int*);
    CL(H,CreateProgramWithSource,H,U,const char**,const size_t*,int*);
    CL(int,BuildProgram,H,U,const H*,const char*,void(*)(H,void*),void*);
    CL(H,CreateKernel,H,const char*,int*);
    CL(H,CreateBuffer,H,Bits,size_t,void*,int*);
    CL(int,SetKernelArg,H,U,size_t,const void*);
    CL(int,EnqueueWriteBuffer,H,H,U,size_t,size_t,const void*,U,const H*,H*);
    CL(int,EnqueueReadBuffer,H,H,U,size_t,size_t,void*,U,const H*,H*);
    CL(int,EnqueueNDRangeKernel,H,H,U,const size_t*,const size_t*,const size_t*,U,const H*,H*);
    CL(int,ReleaseMemObject,H);
    CL(int,ReleaseKernel,H);
    CL(int,ReleaseProgram,H);
    CL(int,ReleaseCommandQueue,H);
    CL(int,ReleaseContext,H);
#undef CL
};
inline Api& api(){static Api a;return a;}
inline H device(){
    auto& a=api();H platforms[16]={};U n=0;
    ok(a.GetPlatformIDs(16,platforms,&n));
    for(U i=0;i<std::min(16u,n);i++){
        H d=nullptr;
        if(!a.GetDeviceIDs(platforms[i],4,1,&d,nullptr) && d){
            char name[256]={};
            ok(a.GetDeviceInfo(d,0x102b,sizeof(name),name,nullptr));
            fprintf(stderr,"OpenCL GPU: %.255s\n",name);
            return d;
        }
    }
    throw std::runtime_error("no OpenCL GPU");
}
inline constexpr const char* kernel=R"CLC(
__kernel void project(__global const uchar *w,__global const float2 *ab,
                      __global const float *x,__global float *y,int cols){
    int i=get_group_id(0), j=get_local_id(0);
    __local float sums[64];
    float sum=0;
    for(int k=j;k<cols;k+=64){
        float2 p=ab[(i*cols+k)/64];
        sum=fma(fma((float)w[i*cols+k],p.x,p.y),x[k],sum);
    }
    sums[j]=sum;
    for(int stride=32;stride;stride/=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(j<stride) sums[j]+=sums[j+stride];
    }
    if(j==0) y[i]=sums[0];
}
)CLC";
struct Runtime {
    Api& a=api();
    H ctx=nullptr,queue=nullptr,program=nullptr,fn=nullptr;
    void init(){
        H d=device();int rc=0;
        ctx=a.CreateContext(nullptr,1,&d,nullptr,nullptr,&rc);ok(rc);
        queue=a.CreateCommandQueue(ctx,d,0,&rc);ok(rc);
        auto source=kernel;
        program=a.CreateProgramWithSource(ctx,1,&source,nullptr,&rc);ok(rc);
        ok(a.BuildProgram(program,1,&d,nullptr,nullptr,nullptr));
        fn=a.CreateKernel(program,"project",&rc);ok(rc);
    }
    ~Runtime(){
        if(fn) a.ReleaseKernel(fn);
        if(program) a.ReleaseProgram(program);
        if(queue) a.ReleaseCommandQueue(queue);
        if(ctx) a.ReleaseContext(ctx);
    }
};
struct Projection {
    Runtime& rt;
    H buffers[4]={};
    int cols=0,rows=0;
    explicit Projection(Runtime& runtime):rt(runtime){}
    ~Projection(){for(H b:buffers) if(b) rt.a.ReleaseMemObject(b);}
    void build(const Matrix& m){
        check(m.bits==8 && m.banks==1 && m.cols%64==0,"expected affine Q8");
        cols=m.cols;rows=m.rows;
        V ab(m.scale.count*2);
        for(size_t i=0;i<m.scale.count;i++){
            ab[2*i]=m.scale.at(i);ab[2*i+1]=m.bias.at(i);
        }
        int rc=0;
        buffers[0]=rt.a.CreateBuffer(rt.ctx,36,size_t(rows)*cols,const_cast<uint8_t*>(m.weights.p),&rc);ok(rc);
        buffers[1]=rt.a.CreateBuffer(rt.ctx,36,ab.size()*4,ab.data(),&rc);ok(rc);
        buffers[2]=rt.a.CreateBuffer(rt.ctx,4,cols*4,nullptr,&rc);ok(rc);
        buffers[3]=rt.a.CreateBuffer(rt.ctx,2,rows*4,nullptr,&rc);ok(rc);
    }
    V run(const V& x){
        check(x.size()==size_t(cols),"OpenCL input");
        auto& a=rt.a;
        V y(rows);
        for(U i=0;i<4;i++) ok(a.SetKernelArg(rt.fn,i,sizeof(H),buffers+i));
        ok(a.SetKernelArg(rt.fn,4,sizeof(cols),&cols));
        size_t local=64,global=size_t(rows)*local;
        ok(a.EnqueueWriteBuffer(rt.queue,buffers[2],1,0,cols*4,x.data(),0,nullptr,nullptr));
        ok(a.EnqueueNDRangeKernel(rt.queue,rt.fn,1,nullptr,&global,&local,0,nullptr,nullptr));
        ok(a.EnqueueReadBuffer(rt.queue,buffers[3],1,0,rows*4,y.data(),0,nullptr,nullptr));
        return y;
    }
};
}
