"""Exercise the actual kernel math as C++ using a simulated work group."""
import os
from pathlib import Path
import tempfile
import subprocess
import unittest

class Kernel(unittest.TestCase):
    def test_project(self):
        source=Path('src/opencl.hpp').read_text().split('R"CLC(')[1].split(')CLC"')[0]
        harness="""
#include <thread>
#include <barrier>
#include <cmath>
#include <cassert>
#include <vector>
using uchar=unsigned char;
using std::fma;
struct float2{float x,y;};
#define __kernel
#define __global
#define __local static
thread_local int lane;
int get_local_id(int){return lane;}
int get_group_id(int){return 1;}
std::barrier syncpoint(64);
#define barrier(flags) syncpoint.arrive_and_wait()
"""
        main="""
int main(){
    constexpr int n=2048;
    uchar w[n*2]; float x[n],out[2]={};float2 ab[n/32];
    for(int i=0;i<2*n;i++) w[i]=(i*37+3)%251;
    for(int i=0;i<n;i++) x[i]=(i%13-6)/16.f;
    for(int i=0;i<n/32;i++) ab[i]={(i%7+1)/128.f,-i/32.f};
    std::vector<std::thread> pool;
    for(int i=0;i<64;i++) pool.emplace_back([&,i]{lane=i;project(w,ab,x,out,n);});
    for(auto& t:pool)t.join();
    double expected=0;
    for(int i=0;i<n;i++){
        auto p=ab[(n+i)/64];
        expected+=(w[n+i]*p.x+p.y)*x[i];
    }
    assert(std::abs(expected-out[1])<.001 && out[0]==0);
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe=Path(d)/'kernel'
            subprocess.run([os.environ.get('CXX','c++'),'-std=c++20','-pthread','-x','c++','-','-o',exe],
                           input=harness+source+main,text=True,check=True)
            subprocess.run([exe],timeout=15,check=True)
