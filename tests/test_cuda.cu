#include "cudax/backend.hpp"

#include <exception>
#include <iostream>

int main(){
  try{
    if(!cudax::cuda_available()){std::cout<<"SKIP: no CUDA device\n";return 0;}
    cudax::VectorAddOptions v;v.size=1u<<16;v.iterations=2;auto vr=cudax::run_vector_add(v);if(!vr.validation.passed)return 1;
    auto ma=cudax::run_matrix_add(128,192,16,16,2);if(!ma.validation.passed)return 2;
    cudax::MatmulOptions m;m.m=64;m.n=64;m.k=64;m.tile=16;m.iterations=1;auto mr=cudax::run_matmul(m,"tiled");if(!mr.validation.passed)return 3;
    cudax::ReductionOptions r;r.size=1u<<18;r.iterations=2;auto rr=cudax::run_reduction(r,"shuffle");if(!rr.validation.passed)return 4;
    cudax::ScanOptions s;s.size=1u<<14;auto sr=cudax::run_scan(s,"cub");if(!sr.validation.passed)return 5;
    cudax::HistogramOptions h;h.size=1u<<18;auto hr=cudax::run_histogram(h,"shared");if(!hr.validation.passed)return 6;
    cudax::ConvolutionOptions c;c.width=128;c.height=96;c.radius=1;auto cr=cudax::run_convolution(c,"tiled");if(!cr.validation.passed)return 7;
    std::cout<<"CUDA smoke tests passed\n";return 0;
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 10;}
}
