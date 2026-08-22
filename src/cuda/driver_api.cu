#include <cuda.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace cudax {
namespace {
void cu_check(CUresult r,const char*what){if(r==CUDA_SUCCESS)return;const char*name=nullptr;const char*text=nullptr;cuGetErrorName(r,&name);cuGetErrorString(r,&text);throw std::runtime_error(std::string(what)+" failed: "+(name?name:"CU_UNKNOWN")+" - "+(text?text:"unknown"));}
}
void run_driver_api_demo(){cu_check(cuInit(0),"cuInit");int count=0;cu_check(cuDeviceGetCount(&count),"cuDeviceGetCount");std::cout<<"[CUDA-XLab] CUDA Driver API devices: "<<count<<'\n';for(int i=0;i<count;++i){CUdevice dev{};cu_check(cuDeviceGet(&dev,i),"cuDeviceGet");char name[256]{};cu_check(cuDeviceGetName(name,sizeof(name),dev),"cuDeviceGetName");size_t mem=0;cu_check(cuDeviceTotalMem(&mem,dev),"cuDeviceTotalMem");int major=0,minor=0;cu_check(cuDeviceComputeCapability(&major,&minor,dev),"cuDeviceComputeCapability");std::cout<<"  ["<<i<<"] "<<name<<" CC "<<major<<'.'<<minor<<" memory="<<mem/(1024.0*1024.0*1024.0)<<" GiB\n";}}
} // namespace cudax
