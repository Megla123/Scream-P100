# engine-nemochonk/CMakeLists.txt — P100-native engine for Mistral-5-Nano (NemoChonk Nano-95B-A7B)
# Standalone build. Specialized for 2x Tesla P100 (sm_60); no Strata/GGML dependency.
cmake_minimum_required(VERSION 3.24)
project(scream_nc LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "60" CACHE STRING "CUDA SM architectures")
endif()

set(ENGINE_NC_VERSION "0.1.0-p100-fast" CACHE STRING "engine version")

set(SOURCES
  src/nc_cpu_mxfp4.cpp
  src/nc_kernels.cu
  src/nc_fast_kernels.cu
  src/nc_engine.cu
  src/sk_codecs.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  list(APPEND SOURCES src/nc_cpu_mxfp4_avx2.cpp src/nc_cpu_mxfp4_avx512.cpp)
endif()

add_library(scream_nc_core STATIC ${SOURCES})
target_include_directories(scream_nc_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(scream_nc_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)
target_compile_options(scream_nc_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  target_compile_definitions(scream_nc_core PRIVATE NC_HAVE_AVX2_TU=1 NC_HAVE_AVX512_TU=1)
  set_source_files_properties(src/nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/nc_cpu_mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
endif()

add_executable(scream-nc src/nc_main.cpp)
target_compile_definitions(scream-nc PRIVATE NEMOCHONK_VERSION="${ENGINE_NC_VERSION}")
target_link_libraries(scream-nc PRIVATE scream_nc_core)

add_executable(nc-quant-experts src/nc_quant_experts.cpp)
target_include_directories(nc-quant-experts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(nc-quant-experts PRIVATE Threads::Threads)

add_executable(nc_unit_test src/nc_unit_test.cpp)
target_link_libraries(nc_unit_test PRIVATE scream_nc_core)
