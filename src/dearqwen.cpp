#ifdef DEARQWEN_VULKAN
#include "vulkan.hpp"
#define GPU_NAME "Vulkan"
#else
#include "opencl.hpp"
#define GPU_NAME "OpenCL"
#endif
#include <map>
#include <array>
#include <limits>

using namespace std;
struct State { V conv, memory, keys, values, partial, compressed; };
struct Engine {
    int D,H,R,L,K,N,E,A,F,B,rot,context,pos=0;
    float offset;
    int cpuThreads=1;
    map<S,Matrix> tensors;
    vector<Matrix> table;
    vector<State> state;
    V lexical;
    unique_ptr<gpu::Runtime> cl;
    map<S,unique_ptr<gpu::Projection>> projections;
    map<S,unique_ptr<nn::Graph>> graphs;

    // D hidden, H streams, R mix rank, L layers, K routed, N key heads,
    // E recurrent head dimension, A attention heads, F KV heads, B head width.
    Engine(const int* c):D(c[0]),H(c[1]),R(c[2]),L(c[3]),K(c[4]),N(c[5]),E(c[6]),
        A(c[7]),F(c[8]),B(c[9]),rot(c[10]),context(c[11]),offset(c[12]),state(L) {
        check(D==N*E && A%F==0 && rot<=B && rot%2==0 && D%16==0,"architecture");
    }
    const Matrix& get(const S& name) const {
        auto it=tensors.find(name);
        if(it==tensors.end()) throw runtime_error("missing tensor: "+name);
        return it->second;
    }
    V vectorOf(const S& name,int n) const {
        auto& m=get(name);
        check(!m.bits && m.weights.count==size_t(n),"vector: "+name);
        V w(n);
        for(int i=0;i<n;++i) w[i]=m.weights.at(i);
        return w;
    }
    V mv(const S& name,const V& x,int out,int expert=0) {
        auto& m=get(name);
        check(m.rows==out && int(x.size())==m.cols,"projection: "+name);
        if(auto it=projections.find(name);it!=projections.end()){
            try {
                auto y=it->second->run(x);
                check(all_of(y.begin(),y.end(),[](float f){return isfinite(f);}),"nonfinite output");
                return y;
            } catch(const exception& e) {
                fprintf(stderr,GPU_NAME " %s: %s, disabling GPU\n",name.c_str(),e.what());
                projections.clear();
            }
        }
        if(auto it=graphs.find(name);it!=graphs.end()) {
            try {
                auto y=it->second->run(x);
                check(all_of(y.begin(),y.end(),[](float f){return isfinite(f);}),"nonfinite output");
                return y;
            } catch(const exception& e) {
                fprintf(stderr,"%s: %s, falling back to CPU\n",name.c_str(),e.what());
                graphs.erase(it);
            }
        }
        return m.run(x,expert);
    }
    void norm(V& x,const S& name,int group) const {
        auto w=vectorOf(name,x.size());
        for(int i=0;i<int(x.size());i+=group) normalize(x.data()+i,group,w.data()+i,offset);
    }
    V mix(const S& p,const V& h,V* inject) {
        V u=h;norm(u,p+"hc_norm",D);
        int rank=get(p+"input_mix_weight_down").rows;
        check(rank==R || (inject && rank==R+H),"HC rank");
        V z=mv(p+"input_mix_weight_down",u,rank);
        if(inject) {
            *inject=rank==R?mv(p+"block_inject_weight",u,H):V(z.begin()+R,z.end());
            for(float& f:*inject) f=2*sigmoid(f/H);
        }
        z.resize(R);
        for(float& f:z) f=silu(f/H);
        auto gate=mv(p+"input_mix_weight_up",z,H*D);
        V v(D,0);
        for(int i=0;i<H*D;++i) v[i%D]+=sigmoid(gate[i])*u[i]/H;
        return v;
    }
    void combine(V& h,const V& v,const V& inject) const {
        for(int i=0;i<H*D;++i) h[i]+=inject[i/D]*v[i%D];
    }
    // Causal depthwise kernel with four taps. History is local to one request.
    V conv(const S& p,V& history,const V& x,int dilation) {
        int n=x.size();
        auto w=vectorOf(p+"conv1d",4*n);
        if(history.empty()) history.resize(n*3*dilation);
        V y(n);
        for(int j=0;j<n;j++) {
            float s=w[4*j+3]*x[j];
            for(int t=0;t<3;t++) s+=history[n*t*dilation+j]*w[4*j+t];
            y[j]=silu(s);
        }
        memmove(history.data(),history.data()+n,(history.size()-n)*sizeof(float));
        copy(x.begin(),x.end(),history.end()-n);
        return y;
    }
    void ple(const S& p,V& h,const uint64_t* ids) {
        V embedding(D);
        for(int i=0;i<16;++i) {
            uint64_t index=ids[i];
            bool found=false;
            for(auto& m:table) {
                if(index>=uint64_t(m.rows)) { index-=m.rows;continue; }
                check(m.cols==D/16,"PLE width");
                m.unpack(index,embedding.data()+i*m.cols);
                found=true;break;
            }
            check(found,"PLE index outside table");
        }
        V key=mv(p+"key_proj",embedding,H*D), val=mv(p+"value_proj",embedding,D),q=h;
        norm(key,p+"norm_key",D);norm(q,p+"norm_query",D);
        V add(H*D);
        for(int i=0;i<H;i++) {
            float a=dot(key.data()+i*D,q.data()+i*D,D)/sqrtf(D);
            float gate=sigmoid(a==0?0:copysignf(sqrtf(max(1e-6f,fabsf(a))),a));
            for(int j=0;j<D;j++) add[i*D+j]=val[j]*gate;
        }
        V normalized=add;norm(normalized,p+"norm_conv",D);
        auto local=conv(p,lexical,normalized,3);
        for(int j=0;j<H*D;j++) h[j]+=add[j]+local[j];
    }
    V delta(const S& p,State& s,const V& x) {
        V qkv=conv(p,s.conv,mv(p+"in_proj_qkv",x,4*D),1);
        V z=mv(p+"in_proj_z",x,2*D),a=mv(p+"in_proj_a",x,2*N),b=mv(p+"in_proj_b",x,2*N);
        auto logA=vectorOf(p+"A_log",2*N),dt=vectorOf(p+"dt_bias",2*N),wn=vectorOf(p+"norm",E);
        if(s.memory.empty()) s.memory.resize(2*N*E*E);
        V y(2*D);
        #pragma omp parallel for schedule(static)
        for(int head=0;head<2*N;++head) {
            auto q=qkv.data()+(head/2)*E,k=q+D,v=qkv.data()+2*D+head*E;
            float qs=1/sqrtf(E*(dot(q,q,E)+1e-6f)),ks=1/sqrtf(dot(k,k,E)+1e-6f);
            float t=a[head]+dt[head],beta=sigmoid(b[head]);
            float decay=expf(-expf(logA[head])*(max(0.f,t)+log1pf(expf(-fabsf(t)))));
            auto mem=s.memory.data()+head*E*E,out=y.data()+head*E;
            V diff(E,0);
            for(int i=0;i<E;i++) {
                auto row=mem+i*E;
                #pragma omp simd
                for(int j=0;j<E;j++) {
                    row[j]*=decay;
                    diff[j]+=row[j]*(k[i]*ks);
                }
            }
            for(int j=0;j<E;j++) diff[j]=(v[j]-diff[j])*beta;
            for(int i=0;i<E;i++) {
                auto row=mem+i*E;
                #pragma omp simd
                for(int j=0;j<E;j++) {
                    row[j]+=diff[j]*(k[i]*ks);
                    out[j]+=row[j]*(q[i]*qs);
                }
            }
            normalize(out,E,wn.data(),0);
            for(int j=0;j<E;j++) out[j]*=sigmoid(z[head*E+j]);
        }
        return mv(p+"out_proj",y,D);
    }
    void rope(float* x,int position) const {
        for(int j=0;j<rot/2;j++) {
            float theta=position*powf(1e7f,-2.f*j/rot);
            float a=x[j],b=x[j+rot/2];
            x[j]=a*cosf(theta)-b*sinf(theta);
            x[j+rot/2]=a*sinf(theta)+b*cosf(theta);
        }
    }
    void rotateHead(float* x,const V& w) const {
        normalize(x,B,w.data(),offset);rope(x,pos);
    }
    vector<int> selectKeys(const S& p,State& s,const V& x) {
        vector<int> indices;
        constexpr int width=128, budget=512;
        if(context<=2048) {
            indices.resize(pos+1);iota(indices.begin(),indices.end(),0);
            return indices;
        }
        check(rot<=width,"indexer rotation");
        auto projection=mv(p+"index_qk_proj",x,5*width);
        if(s.partial.empty()) s.partial.resize(width);
        for(int j=0;j<width;++j) s.partial[j]+=projection[4*width+j]*.25f;
        if(pos%4==3) {
            norm(s.partial,p+"k_layernorm",width);
            rope(s.partial.data(),pos-3);
            s.compressed.insert(s.compressed.end(),s.partial.begin(),s.partial.end());
            fill(s.partial.begin(),s.partial.end(),0);
        }
        int count=(pos+1)/4;
        vector<int> groups(count);iota(groups.begin(),groups.end(),0);
        if(count>budget) {
            V score(count,0);
            auto w=vectorOf(p+"q_layernorm",width);
            for(int i=0;i<4;i++) {
                auto q=projection.data()+i*width;
                normalize(q,width,w.data(),offset);rope(q,pos);
                for(int g=0;g<count;++g)
                    score[g]+=max(0.f,dot(q,s.compressed.data()+g*width,width));
            }
            partial_sort(groups.begin(),groups.begin()+budget,groups.end(),
                [&](int a,int b){return score[a]>score[b];});
            groups.resize(budget);
            sort(groups.begin(),groups.end());
        }
        for(int g:groups) for(int j=0;j<4;j++) indices.push_back(g*4+j);
        for(int j=count*4;j<=pos;j++) indices.push_back(j);
        return indices;
    }
    V attention(const S& p,State& s,const V& x) {
        V q=mv(p+"q_proj",x,2*A*B),k=mv(p+"k_proj",x,F*B),v=mv(p+"v_proj",x,F*B);
        auto qw=vectorOf(p+"q_norm",B),kw=vectorOf(p+"k_norm",B);
        for(int h=0;h<F;h++) rotateHead(k.data()+h*B,kw);
        s.keys.insert(s.keys.end(),k.begin(),k.end());
        s.values.insert(s.values.end(),v.begin(),v.end());
        V y(A*B);
        auto indices=selectKeys(p+"indexer.",s,x);
        #pragma omp parallel for schedule(static)
        for(int h=0;h<A;h++) {
            auto query=q.data()+h*2*B;
            rotateHead(query,qw);
            V scores(indices.size());
            int group=h/(A/F);
            for(size_t t=0;t<indices.size();t++)
                scores[t]=dot(query,s.keys.data()+(indices[t]*F+group)*B,B)/sqrtf(B);
            softmax(scores);
            auto out=y.data()+h*B;
            for(size_t t=0;t<indices.size();t++) {
                auto value=s.values.data()+(indices[t]*F+group)*B;
                for(int j=0;j<B;j++) out[j]+=scores[t]*value[j];
            }
            for(int j=0;j<B;j++) out[j]*=sigmoid(query[B+j]);
        }
        return mv(p+"o_proj",y,D);
    }
    V expert(const S& p,const V& x,int index) {
        int width=get(p+"gate_proj").rows;
        V g=mv(p+"gate_proj",x,width,index),u=mv(p+"up_proj",x,width,index);
        for(int i=0;i<width;i++) g[i]=silu(g[i])*u[i];
        return mv(p+"down_proj",g,D,index);
    }
    V moe(const S& p,const V& x) {
        int total=get(p+"gate").rows;
        check(K<=total,"router width");
        V scores=mv(p+"gate",x,total);
        check(all_of(scores.begin(),scores.end(),[](float t){return isfinite(t);}),"router NaN");
        vector<int> order(total);iota(order.begin(),order.end(),0);
        partial_sort(order.begin(),order.begin()+K,order.end(),[&](int i,int j){return scores[i]>scores[j];});
        V weights(K);
        for(int i=0;i<K;i++) weights[i]=scores[order[i]];
        softmax(weights);
        auto y=expert(p+"shared_expert.",x,0);
        float gate=sigmoid(mv(p+"shared_expert_gate",x,1)[0]);
        for(auto& f:y) f*=gate;
        for(int i=0;i<K;i++) {
            auto v=expert(p+"switch_mlp.",x,order[i]);
            for(int j=0;j<D;j++) y[j]+=weights[i]*v[j];
        }
        return y;
    }
    int step(int id,const uint64_t* ids,bool predict) {
        omp_set_num_threads(cpuThreads);
        auto& m=get("embed_tokens");
        check(pos<context && id>=0 && id<m.rows && m.cols==D,"token / context overflow");
        V h(H*D);m.unpack(id,h.data());
        for(int j=1;j<H;++j) copy_n(h.begin(),D,h.begin()+j*D);
        for(int i=0;i<L;++i) {
            S p="layers."+to_string(i)+".";
            if(i==1) ple(p+"ple.",h,ids);
            V inject;
            auto x=mix(p+"attn_hyper_connection.",h,&inject);
            auto out=(i%4==3)?attention(p+"self_attn.",state[i],x):delta(p+"linear_attn.",state[i],x);
            combine(h,out,inject);
            x=mix(p+"mlp_hyper_connection.",h,&inject);
            combine(h,moe(p+"mlp.",x),inject);
        }
        ++pos;
        if(!predict) return 0;
        auto y=mv("lm_head",mix("hyper_connection_mixer.",h,nullptr),m.rows);
        check(all_of(y.begin(),y.end(),[](float t){return isfinite(t);}),"invalid logits");
        return int(max_element(y.begin(),y.end())-y.begin());
    }
    void tune(int requested,const S& mode) {
        graphs.clear();
        S base="layers.0.mlp.";
        auto& gate=get(base+"shared_expert.gate_proj");
        auto& routed=get(base+"switch_mlp.gate_proj");
        V x(D);for(int i=0;i<D;i++) x[i]=sinf(.013f*i);
        double best=numeric_limits<double>::infinity();
        int chosen=1;
        for(int threads:requested?vector<int>{requested}:vector<int>{1,2,4,6}) {
            omp_set_num_threads(threads);
            auto run=[&](){
                V y=gate.run(x);
                for(int i=0;i<K;++i) {
                    auto z=routed.run(x,i);
                    y[0]+=z[0];
                }
                return y;
            };
            run();
            double us=nn::median(run);
            fprintf(stderr,"CPU %d threads, %d projections: %.1f us\n",threads,K+1,us);
            if(us<best) {best=us;chosen=threads;}
        }
        cpuThreads=chosen;
        omp_set_num_threads(chosen);
        fprintf(stderr,"CPU selected: %d threads\n",chosen);
        projections.clear();
        if(mode!="cpu" && mode!="npu"){
            try {
                cl=make_unique<gpu::Runtime>();cl->init();
                size_t used=0;
                for(int i=0;i<L;++i){
                    S name="layers."+to_string(i)+(i%4==3?".self_attn.q_proj":".linear_attn.in_proj_qkv");
                    auto& m=get(name);
                    if(m.bits!=8 || m.cols!=D) continue;
                    used+=size_t(m.rows)*m.cols+m.scale.count*8;
                    if(used>80ull*1024*1024) break;
                    auto projection=make_unique<gpu::Projection>(*cl);
                    projection->build(m);
                    check(nn::accurate(m.run(x),projection->run(x)),"GPU validation failed");
                    if(projections.empty()){
                        double cpu=nn::median([&]{return m.run(x);});
                        double hw=nn::median([&]{return projection->run(x);});
                        fprintf(stderr,GPU_NAME " %.1f us vs CPU %.1f us\n",hw,cpu);
                        if(mode=="auto" && hw>=cpu*.95) break;
                    }
                    projections[name]=move(projection);
                }
            } catch(const exception& e){fprintf(stderr,GPU_NAME ": %s\n",e.what());}
            if(projections.empty()) cl.reset();
            fprintf(stderr,GPU_NAME " projections: %zu\n",projections.size());
        }
        for(int type:{3,4}) {
            if(type==3 && !projections.empty()) continue;
            S label=type==3?"gpu":"npu";
            if(mode!="auto" && mode!="hybrid" && mode!=label) continue;
            try {
                auto device=nn::device(type);
                S suffix=type==3?"mlp.shared_expert.gate_proj":"mlp.shared_expert.up_proj";
                auto& matrix=get("layers.0."+suffix);
                auto first=make_unique<nn::Graph>();
                first->build(device,matrix);
                auto ref=matrix.run(x);
                check(nn::accurate(ref,first->run(x)),"relative RMS error > 1%");
                double cpu=nn::median([&](){return matrix.run(x);});
                double hw=nn::median([&](){return first->run(x);});
                fprintf(stderr,"%s %.1f us vs CPU %.1f us\n",label.c_str(),hw,cpu);
                if(mode=="auto" && hw>=cpu*.95) continue;
                // Keep expanded NNAPI weights under 64 MiB per device.
                size_t used=0;
                for(int i=0;i<L;++i) {
                    S key="layers."+to_string(i)+"."+suffix;
                    auto& m=get(key);
                    used+=size_t(m.rows)*m.cols*4;
                    if(used>64ull*1024*1024) break;
                    auto g=i?make_unique<nn::Graph>():move(first);
                    if(i) g->build(device,m);
                    check(nn::accurate(m.run(x),g->run(x)),"driver validation failed");
                    graphs[key]=move(g);
                }
            } catch(const exception& e) {fprintf(stderr,"%s: %s\n",label.c_str(),e.what());}
        }
        fprintf(stderr,"Offloaded projections: %zu\n",graphs.size()+projections.size());
    }
};

static thread_local S error;
template<class F> int protect(F f) {
    try {return f();} catch(const exception& e) {error=e.what();return -1;}
}
extern "C" {
const char* sq_error() {return error.c_str();}
Engine* sq_new(const int* c) {
    try {return new Engine(c);} catch(const exception& e){error=e.what();return nullptr;}
}
void sq_delete(Engine* e) {delete e;}
int sq_add(Engine* e,const char* key,Matrix* m,int ple) {
    return protect([&]{
        check(m->rows>0 && m->cols>0 && m->banks>0,"invalid dimensions");
        size_t count=size_t(m->rows)*m->cols*m->banks;
        if(m->bits) {
            check((m->bits==2 || m->bits==8) && m->cols%64==0 &&
                m->weights.type==3 && m->weights.count==count/(32/m->bits) &&
                m->scale.count==count/64 && m->bias.count==count/64,"invalid packing");
        } else check(count==m->weights.count && m->weights.type!=3,"invalid size");
        if(ple) e->table.push_back(*m);
        else check(e->tensors.emplace(key,*m).second,S("duplicate: ")+key);
        return 0;
    });
}
int sq_tune(Engine* e,int threads,const char* mode) {
    return protect([&]{e->tune(threads,mode);return 0;});
}
int sq_reset(Engine* e) {
    return protect([&]{e->state.assign(e->L,{});e->lexical.clear();e->pos=0;return 0;});
}
int sq_step(Engine* e,int token,const uint64_t* indices,int predict) {
    return protect([&]{return e->step(token,indices,predict);});
}
}
