cmake_minimum_required(VERSION 3.24)
project(CUDA_XLab VERSION 0.1.0 LANGUAGES CXX)

option(CUDAX_ENABLE_CUDA "Build NVIDIA CUDA backend when toolkit/compiler are available" ON)
option(CUDAX_BUILD_TESTS "Build tests" ON)
option(CUDAX_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckLanguage)
set(CUDAX_HAVE_CUDA OFF)
if(CUDAX_ENABLE_CUDA)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CUDAX_HAVE_CUDA ON)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  else()
    message(WARNING "CUDA compiler not found. Building host-only CLI with CUDA stubs.")
  endif()
endif()

add_library(cudax_core STATIC
  src/common/benchmark.cpp
  src/cpu/algorithms.cpp
)
target_include_directories(cudax_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_compile_options(cudax_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
)
if(CUDAX_WARNINGS_AS_ERRORS)
  target_compile_options(cudax_core PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Werror>)
endif()

if(CUDAX_HAVE_CUDA)
  add_library(cudax_cuda STATIC
    src/cuda/device_info.cu
    src/cuda/vector_add.cu
    src/cuda/matrix_add.cu
    src/cuda/matmul.cu
    src/cuda/reduction.cu
    src/cuda/scan.cu
    src/cuda/histogram.cu
    src/cuda/convolution.cu
    src/cuda/memory_bench.cu
    src/cuda/advanced.cu
    src/cuda/advanced_extra.cu
    src/cuda/tensor_core.cu
    src/cuda/multi_gpu.cu
    src/cuda/driver_api.cu
    src/cuda/image_pipeline.cu
    src/cuda/monte_carlo.cu
    src/cuda/nbody.cu
    src/cuda/neural.cu
    src/cuda/fft.cu
  )
  target_include_directories(cudax_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(cudax_cuda PUBLIC cudax_core CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::curand CUDA::cufft)
  target_compile_definitions(cudax_cuda PUBLIC CUDAX_HAVE_CUDA=1)
  set_target_properties(cudax_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
else()
  add_library(cudax_cuda STATIC src/common/cuda_backend_stub.cpp)
  target_include_directories(cudax_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(cudax_cuda PUBLIC cudax_core)
  target_compile_definitions(cudax_cuda PUBLIC CUDAX_HAVE_CUDA=0)
endif()

add_executable(cuda_xlab src/main.cpp)
target_link_libraries(cuda_xlab PRIVATE cudax_core cudax_cuda)

install(TARGETS cuda_xlab RUNTIME DESTINATION bin)

if(CUDAX_BUILD_TESTS)
  enable_testing()
  add_executable(cudax_host_tests tests/test_host.cpp)
  target_link_libraries(cudax_host_tests PRIVATE cudax_core)
  add_test(NAME cudax_host_tests COMMAND cudax_host_tests)
  if(CUDAX_HAVE_CUDA)
    add_executable(cudax_cuda_tests tests/test_cuda.cu)
    target_link_libraries(cudax_cuda_tests PRIVATE cudax_core cudax_cuda)
    add_test(NAME cudax_cuda_tests COMMAND cudax_cuda_tests)
  endif()
endif()

message(STATUS "CUDA-XLab CUDA backend: ${CUDAX_HAVE_CUDA}")
