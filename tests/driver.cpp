// Test double. This is compiled in an isolated test directory only.
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cstring>
struct Op { int type; unsigned rank; const unsigned* dim; float scale; int zero; };
struct Model {
    unsigned n=0,m=0;
    std::vector<float> w;
};
struct Run {Model* model; const float* x;float* y;};
static int devices[]={3,4};
extern "C" {
int ANeuralNetworks_getDeviceCount(unsigned* n){*n=2;return 0;}
int ANeuralNetworks_getDevice(unsigned i,int** d){*d=devices+i;return 0;}
int ANeuralNetworksDevice_getType(int* d,int* t){*t=*d;return 0;}
int ANeuralNetworksDevice_getName(int*,const char** p){*p="SIMULATED";return 0;}
int ANeuralNetworksModel_create(Model** m){*m=new Model;return 0;}
int ANeuralNetworksModel_addOperand(Model* m,Op* op){
    if(op->rank==2 && op->dim[0]>1){m->n=op->dim[1];m->m=op->dim[0];}
    return 0;
}
int ANeuralNetworksModel_setOperandValue(Model* m,int i,const float* w,size_t size){
    if(i==1) m->w.assign(w,w+size/4);
    return 0;
}
int ANeuralNetworksModel_addOperation(Model*,int op,unsigned,const unsigned*,unsigned,const unsigned*){return op!=9;}
int ANeuralNetworksModel_identifyInputsAndOutputs(Model*,unsigned,const unsigned*,unsigned,const unsigned*){return 0;}
int ANeuralNetworksModel_relaxComputationFloat32toFloat16(Model*,bool){return 0;}
int ANeuralNetworksModel_finish(Model*){return 0;}
int ANeuralNetworksCompilation_createForDevices(Model* m,int** d,unsigned count,Model** c){
    *c=m;return count!=1 || (**d!=3 && **d!=4);
}
int ANeuralNetworksCompilation_finish(Model*){return 0;}
int ANeuralNetworksExecution_create(Model* m,Run** e){*e=new Run{m,nullptr,nullptr};return 0;}
int ANeuralNetworksExecution_setInput(Run* r,int,const Op*,const float* x,size_t n){r->x=x;return n!=r->model->n*4;}
int ANeuralNetworksExecution_setOutput(Run* r,int,const Op*,float* y,size_t n){r->y=y;return n!=r->model->m*4;}
int ANeuralNetworksExecution_compute(Run* r){
    auto m=r->model;
    for(unsigned i=0;i<m->m;i++){
        float y=0;
        for(unsigned j=0;j<m->n;j++) y+=m->w[i*m->n+j]*r->x[j];
        r->y[i]=getenv("DEARQWEN_TEST_BAD")?10000.f:y;
    }
    return 0;
}
void ANeuralNetworksModel_free(Model* m){delete m;}
void ANeuralNetworksCompilation_free(Model*){}
void ANeuralNetworksExecution_free(Run* r){delete r;}
}
