#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudax {
namespace {
struct Image { int w{}; int h{}; int channels{}; std::vector<float> pixels; };

void skip_comments(std::ifstream& f){while(f>>std::ws&&f.peek()=='#')f.ignore(std::numeric_limits<std::streamsize>::max(),'\n');}
Image load_pnm(const std::string&path){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open image input: "+path);std::string magic;f>>magic;if(magic!="P5"&&magic!="P6")throw std::runtime_error("image pipeline accepts binary PGM P5 or PPM P6");skip_comments(f);int w=0,h=0,maxv=0;f>>w;skip_comments(f);f>>h;skip_comments(f);f>>maxv;f.get();if(w<=0||h<=0||maxv<=0||maxv>255)throw std::runtime_error("unsupported PNM dimensions/range");const int ch=magic=="P6"?3:1;std::vector<unsigned char>b(static_cast<std::size_t>(w)*h*ch);f.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(b.size()));if(f.gcount()!=static_cast<std::streamsize>(b.size()))throw std::runtime_error("truncated PNM file");Image img{w,h,ch,std::vector<float>(b.size())};for(std::size_t i=0;i<b.size();++i)img.pixels[i]=static_cast<float>(b[i]);return img;}
void save_pgm(const std::string&path,int w,int h,const std::vector<float>&p){auto parent=std::filesystem::path(path).parent_path();if(!parent.empty())std::filesystem::create_directories(parent);std::ofstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open PGM output: "+path);f<<"P5\n"<<w<<' '<<h<<"\n255\n";for(float v:p){unsigned char b=static_cast<unsigned char>(std::clamp(v,0.0f,255.0f));f.write(reinterpret_cast<const char*>(&b),1);}}

void cpu_gray(const Image&img,std::vector<float>&g){const std::size_t n=static_cast<std::size_t>(img.w)*img.h;g.resize(n);if(img.channels==1){std::copy(img.pixels.begin(),img.pixels.end(),g.begin());return;}for(std::size_t i=0;i<n;++i){float r=img.pixels[3*i],gg=img.pixels[3*i+1],b=img.pixels[3*i+2];g[i]=0.299f*r+0.587f*gg+0.114f*b;}}
void cpu_bc(float*x,std::size_t n,float br,float c){for(std::size_t i=0;i<n;++i)x[i]=std::clamp((x[i]-127.5f)*c+127.5f+br,0.0f,255.0f);}
void cpu_filter3(const float*in,float*out,int w,int h,const float*k,float div=1.0f){for(int y=0;y<h;++y)for(int x=0;x<w;++x){float s=0;for(int fy=-1;fy<=1;++fy)for(int fx=-1;fx<=1;++fx){int ix=std::clamp(x+fx,0,w-1),iy=std::clamp(y+fy,0,h-1);s+=in[static_cast<std::size_t>(iy)*w+ix]*k[(fy+1)*3+fx+1];}out[static_cast<std::size_t>(y)*w+x]=s/div;}}
void cpu_sobel(const float*in,float*out,int w,int h){static constexpr float gx[9]={-1,0,1,-2,0,2,-1,0,1},gy[9]={-1,-2,-1,0,0,0,1,2,1};for(int y=0;y<h;++y)for(int x=0;x<w;++x){float sx=0,sy=0;for(int fy=-1;fy<=1;++fy)for(int fx=-1;fx<=1;++fx){int ix=std::clamp(x+fx,0,w-1),iy=std::clamp(y+fy,0,h-1);float v=in[static_cast<std::size_t>(iy)*w+ix];int q=(fy+1)*3+fx+1;sx+=v*gx[q];sy+=v*gy[q];}out[static_cast<std::size_t>(y)*w+x]=std::sqrt(sx*sx+sy*sy);}}
void cpu_threshold(const float*in,float*out,std::size_t n,int t){for(std::size_t i=0;i<n;++i)out[i]=in[i]>=t?255.0f:0.0f;}

__global__ void rgb_to_gray(const float*rgb,float*g,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)g[i]=0.299f*rgb[3*i]+0.587f*rgb[3*i+1]+0.114f*rgb[3*i+2];}
__global__ void bc_kernel(float*x,std::size_t n,float br,float c){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)x[i]=fminf(255.0f,fmaxf(0.0f,(x[i]-127.5f)*c+127.5f+br));}
__constant__ float c_gauss[9];__constant__ float c_sharp[9];
__global__ void filter3_kernel(const float*in,float*out,int w,int h,int which,float div){int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;float s=0;for(int fy=-1;fy<=1;++fy)for(int fx=-1;fx<=1;++fx){int ix=max(0,min(w-1,x+fx)),iy=max(0,min(h-1,y+fy));int q=(fy+1)*3+fx+1;float coeff=which?c_sharp[q]:c_gauss[q];s+=in[static_cast<std::size_t>(iy)*w+ix]*coeff;}out[static_cast<std::size_t>(y)*w+x]=s/div;}
__global__ void sobel_kernel(const float*in,float*out,int w,int h){int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;const float gx[9]={-1,0,1,-2,0,2,-1,0,1},gy[9]={-1,-2,-1,0,0,0,1,2,1};float sx=0,sy=0;for(int fy=-1;fy<=1;++fy)for(int fx=-1;fx<=1;++fx){int ix=max(0,min(w-1,x+fx)),iy=max(0,min(h-1,y+fy));float v=in[static_cast<std::size_t>(iy)*w+ix];int q=(fy+1)*3+fx+1;sx+=v*gx[q];sy+=v*gy[q];}out[static_cast<std::size_t>(y)*w+x]=sqrtf(sx*sx+sy*sy);}
__global__ void threshold_kernel(const float*in,float*out,std::size_t n,float t){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)out[i]=in[i]>=t?255.0f:0.0f;}
std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}

BenchmarkResult run_image_pipeline(const std::string&input_path,const std::string&output_path,int threshold,float brightness,float contrast,bool sharpen){
  if(threshold<0||threshold>255||contrast<=0)throw std::invalid_argument("image threshold must be 0..255 and contrast > 0");
  auto img=load_pnm(input_path);const std::size_t n=static_cast<std::size_t>(img.w)*img.h;static constexpr float gauss[9]={1,2,1,2,4,2,1,2,1};static constexpr float sharp[9]={0,-1,0,-1,5,-1,0,-1,0};
  std::vector<float>gray,tmp(n),stage(n),edge(n),cpu_out(n),gpu_out(n);CpuTimer ct;ct.start();cpu_gray(img,gray);cpu_bc(gray.data(),n,brightness,contrast);if(sharpen){cpu_filter3(gray.data(),tmp.data(),img.w,img.h,sharp);gray.swap(tmp);}cpu_filter3(gray.data(),stage.data(),img.w,img.h,gauss,16.0f);cpu_sobel(stage.data(),edge.data(),img.w,img.h);cpu_threshold(edge.data(),cpu_out.data(),n,threshold);const double cpu_ms=ct.stop_ms();
  DeviceBuffer<float>din(img.pixels.size()),dgray(n),dtmp(n),dstage(n),dedge(n),dout(n);CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(din.get(),img.pixels.data(),img.pixels.size()*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpyToSymbol(c_gauss,gauss,sizeof(gauss)));CUDA_CHECK(cudaMemcpyToSymbol(c_sharp,sharp,sizeof(sharp)));const double h2d=t.stop_ms();int block1=256,grid1=static_cast<int>((n+block1-1)/block1);dim3 block2(16,16),grid2((img.w+15)/16,(img.h+15)/16);t.start();if(img.channels==3)rgb_to_gray<<<grid1,block1>>>(din.get(),dgray.get(),n);else CUDA_CHECK(cudaMemcpyAsync(dgray.get(),din.get(),n*sizeof(float),cudaMemcpyDeviceToDevice));bc_kernel<<<grid1,block1>>>(dgray.get(),n,brightness,contrast);float*gray_src=dgray.get();if(sharpen){filter3_kernel<<<grid2,block2>>>(dgray.get(),dtmp.get(),img.w,img.h,1,1.0f);gray_src=dtmp.get();}filter3_kernel<<<grid2,block2>>>(gray_src,dstage.get(),img.w,img.h,0,16.0f);sobel_kernel<<<grid2,block2>>>(dstage.get(),dedge.get(),img.w,img.h);threshold_kernel<<<grid1,block1>>>(dedge.get(),dout.get(),n,static_cast<float>(threshold));CUDA_CHECK(cudaGetLastError());const double kernel=t.stop_ms();t.start();CUDA_CHECK(cudaMemcpy(gpu_out.data(),dout.get(),n*sizeof(float),cudaMemcpyDeviceToHost));const double d2h=t.stop_ms();save_pgm(output_path,img.w,img.h,gpu_out);
  BenchmarkResult r;r.algorithm="image-pipeline";r.implementation=(img.channels==3?"rgb-gray":"gray")+std::string("+brightness-contrast+")+(sharpen?"sharpen+":"")+"gaussian+sobel+threshold";r.problem_size=n;r.block_size=256;r.grid_size=grid1;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.validation=validate_vectors(cpu_out,gpu_out,1e-3,1e-4);r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;
}
} // namespace cudax
