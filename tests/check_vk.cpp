#include "../src/vulkan.hpp"
int main(){
    try {
        gpu::Runtime rt;
        rt.init();
        constexpr int rows=512, cols=2048;
        std::vector<uint8_t> packed(rows*cols);
        V s(rows*cols/64),b(s.size()),x(cols);
        for(size_t i=0;i<packed.size();i++) packed[i]=(i*17+i/64)%251;
        for(size_t i=0;i<s.size();i++){
            s[i]=(1+i%9)*0.0007f;b[i]=-(int(i%31)*.009f);
        }
        Matrix m{{packed.data(),packed.size()/4,3},
                 {reinterpret_cast<uint8_t*>(s.data()),s.size(),2},
                 {reinterpret_cast<uint8_t*>(b.data()),b.size(),2},rows,cols,8,1};
        gpu::Projection vk(rt);vk.build(m);
        omp_set_num_threads(4);
        for(int pass=0;pass<3;pass++){
            for(int i=0;i<cols;i++) x[i]=std::sin((i+pass*47)*0.013f);
            check(nn::accurate(m.run(x),vk.run(x)),"GPU/CPU mismatch");
        }
        puts("Vulkan Q8 validation passed");
    } catch(const std::exception& e){
        fprintf(stderr,"GPU check failed: %s\n",e.what());return 1;
    }
}
