#pragma once
#include "math.hpp"
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include <memory>
#include <chrono>
#include <cstdio>

// Minimal Android API 29 C ABI loaded at runtime, so CPU-only builds
// also run on hosts without Android headers or libneuralnetworks.
namespace nn {
using Handle=void*;
struct Operand {
    int32_t type;
    uint32_t rank;
    const uint32_t* dims;
    float scale=0;
    int32_t zero=0;
};
struct Api {
#if !defined(_WIN32)
    Handle so=dlopen("libneuralnetworks.so",RTLD_NOW|RTLD_LOCAL);
    template<class T> T sym(const char* key) {
        auto f=so?dlsym(so,key):nullptr;
        check(f!=nullptr,S("NNAPI unavailable: ")+key);
        return reinterpret_cast<T>(f);
    }
#else
    Handle so=nullptr;
    template<class T> T sym(const char* key) {
        throw std::runtime_error(S("NNAPI unavailable on Windows: ")+key);
    }
#endif
#define PROC(name,...) using name##Fn=int(*)(__VA_ARGS__); name##Fn name=sym<name##Fn>("ANeuralNetworks" #name)
    PROC(_getDeviceCount,uint32_t*);
    PROC(_getDevice,uint32_t,Handle*);
    PROC(Device_getType,Handle,int32_t*);
    PROC(Device_getName,Handle,const char**);
    PROC(Model_create,Handle*);
    PROC(Model_addOperand,Handle,const Operand*);
    PROC(Model_setOperandValue,Handle,int32_t,const void*,size_t);
    PROC(Model_addOperation,Handle,int32_t,uint32_t,const uint32_t*,uint32_t,const uint32_t*);
    PROC(Model_identifyInputsAndOutputs,Handle,uint32_t,const uint32_t*,uint32_t,const uint32_t*);
    PROC(Model_relaxComputationFloat32toFloat16,Handle,bool);
    PROC(Model_finish,Handle);
    PROC(Compilation_createForDevices,Handle,const Handle*,uint32_t,Handle*);
    PROC(Compilation_finish,Handle);
    PROC(Execution_create,Handle,Handle*);
    PROC(Execution_setInput,Handle,int32_t,const Operand*,const void*,size_t);
    PROC(Execution_setOutput,Handle,int32_t,const Operand*,void*,size_t);
    PROC(Execution_compute,Handle);
#undef PROC
    using Free=void(*)(Handle);
    Free modelFree=sym<Free>("ANeuralNetworksModel_free");
    Free compFree=sym<Free>("ANeuralNetworksCompilation_free");
    Free execFree=sym<Free>("ANeuralNetworksExecution_free");
};
inline void ok(int code) { check(!code,"NNAPI error "+std::to_string(code)); }
inline Api& api(){static Api a;return a;}
inline Handle device(int type) {
    auto& a=api();
    uint32_t count=0;ok(a._getDeviceCount(&count));
    for(uint32_t i=0;i<count;++i) {
        Handle d=nullptr; int32_t t=0;
        if(!a._getDevice(i,&d) && !a.Device_getType(d,&t) && t==type) {
            const char* name=nullptr;
            ok(a.Device_getName(d,&name));
            fprintf(stderr,"NNAPI %s: %s\n",type==3?"GPU":"accelerator",name);
            return d;
        }
    }
    throw std::runtime_error(type==3?"no GPU driver":"no accelerator driver");
}
struct Graph {
    Handle model=nullptr, compiled=nullptr;
    int rows=0,cols=0;
    ~Graph(){
        if(compiled) api().compFree(compiled);
        if(model) api().modelFree(model);
    }
    void build(Handle d,const Matrix& m) {
        rows=m.rows;cols=m.cols;
        auto& a=api();
        ok(a.Model_create(&model));
        uint32_t x[]={1,unsigned(cols)},w[]={unsigned(rows),unsigned(cols)};
        uint32_t y[]={1,unsigned(rows)};
        for(auto op:{Operand{3,2,x},Operand{3,2,w},Operand{3,1,y+1},
                     Operand{1,0,nullptr},Operand{3,2,y}})
            ok(a.Model_addOperand(model,&op));
        V weights(size_t(rows)*cols),bias(rows,0);
        for(int i=0;i<rows;i++) m.unpack(i,weights.data()+size_t(i)*cols);
        int32_t none=0;
        ok(a.Model_setOperandValue(model,1,weights.data(),weights.size()*4));
        ok(a.Model_setOperandValue(model,2,bias.data(),bias.size()*4));
        ok(a.Model_setOperandValue(model,3,&none,4));
        uint32_t inputs[]={0,1,2,3},out=4;
        ok(a.Model_addOperation(model,9,4,inputs,1,&out));
        ok(a.Model_identifyInputsAndOutputs(model,1,inputs,1,&out));
        ok(a.Model_relaxComputationFloat32toFloat16(model,true));
        ok(a.Model_finish(model));
        ok(a.Compilation_createForDevices(model,&d,1,&compiled));
        ok(a.Compilation_finish(compiled));
    }
    V run(const V& x) {
        check(int(x.size())==cols,"NNAPI input");
        auto& a=api();Handle h=nullptr;
        ok(a.Execution_create(compiled,&h));
        std::unique_ptr<void,Api::Free> guard(h,a.execFree);
        V y(rows);
        ok(a.Execution_setInput(h,0,nullptr,x.data(),x.size()*4));
        ok(a.Execution_setOutput(h,0,nullptr,y.data(),y.size()*4));
        ok(a.Execution_compute(h));
        return y;
    }
};
template<class F> double median(F run) {
    using Clock=std::chrono::steady_clock;
    double us[5];
    for(auto& t:us) {
        auto start=Clock::now();
        auto v=run();
        t=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        check(!v.empty() && std::isfinite(v.front()),"nonfinite benchmark");
    }
    std::sort(us,us+5);
    return us[2];
}
inline bool accurate(const V& ref,const V& y) {
    double err=0,mag=0;
    for(size_t i=0;i<ref.size();i++) {
        double d=ref[i]-y[i];err+=d*d;mag+=ref[i]*ref[i];
    }
    return std::isfinite(err) && err<=1e-4*mag+1e-12;
}
}
