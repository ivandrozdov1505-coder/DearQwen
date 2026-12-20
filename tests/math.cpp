#include "../src/math.hpp"
#include <cassert>
int main() {
    for(int bits:{2,8}) {
        constexpr int n=128,rows=2,banks=2;
        uint8_t bytes[n*rows*banks]={};
        float scales[8],biases[8];
        V x(n),expected(n*rows*banks),row(n);
        for(int i=0;i<8;i++){scales[i]=(i+1)/64.f;biases[i]=-i/32.f;}
        for(int i=0;i<n;i++) x[i]=(i%7-3)*.125f;
        for(int i=0;i<int(expected.size());++i) {
            unsigned q=(i*17+3)%(1<<bits);
            bytes[i*bits/8]|=q<<((i*bits)%8);
            expected[i]=q*scales[i/64]+biases[i/64];
        }
        Matrix m{{bytes,expected.size()*bits/32,3},
                 {reinterpret_cast<uint8_t*>(scales),8,2},
                 {reinterpret_cast<uint8_t*>(biases),8,2},rows,n,bits,banks};
        for(int b=0;b<banks;b++) {
            V y=m.run(x,b);
            for(int r=0;r<rows;r++) {
                m.unpack(b*rows+r,row.data());
                double sum=0;
                for(int j=0;j<n;j++) {
                    assert(row[j]==expected[(b*rows+r)*n+j]);
                    sum+=row[j]*x[j];
                }
                assert(fabs(y[r]-sum)<1e-4);
            }
        }
    }
}
