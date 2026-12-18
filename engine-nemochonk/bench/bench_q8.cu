#include "nc_kernels.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
using namespace strata::nemochonk;
static size_t q8_row_bytes(int K){ int nblk=K/32; int sb=(nblk*2+15)&~15; return (size_t)sb+nblk*32; }
int main(){
  struct Case{const char* name; int N,K,M;};
  Case cases[]={
    {"gdp_fused M1",18528,3072,1},
    {"gdp_fused M4",18528,3072,4},
    {"gdp_wo M4",3072,1536,4},
    {"shared_w1 M4",4096,3072,4},
    {"shared_w2 M4",3072,4096,4},
    {"output M1",262144,3072,1},
    {"dense_w1 M4",12288,3072,4},
  };
  std::mt19937 rng(1);
  for(auto&c:cases){
    size_t r=q8_row_bytes(c.K);
    std::vector<uint8_t> hW((size_t)c.N*r);
    for(size_t i=0;i<hW.size();++i) hW[i]=(uint8_t)(rng()&0xFF);
    // sensible fp16 scales in first 2 bytes of each row: 0x1800? fp16 0.001
    for(int row=0;row<c.N;++row){ uint16_t sc=0x1800; for(int b=0;b<c.K/32;++b) memcpy(hW.data()+(size_t)row*r+b*2,&sc,2); }
    std::vector<__nv_bfloat16> hA((size_t)c.M*c.K);
    for(auto&v:hA) v=__float2bfloat16(((int)(rng()%2000)-1000)/2000.f);
    uint8_t* dW=nullptr; __nv_bfloat16 *dA=nullptr,*dC=nullptr;
    cudaMalloc(&dW,hW.size()); cudaMalloc(&dA,hA.size()*2); cudaMalloc(&dC,(size_t)c.M*c.N*2);
    cudaMemcpy(dW,hW.data(),hW.size(),cudaMemcpyHostToDevice);
    cudaMemcpy(dA,hA.data(),hA.size()*2,cudaMemcpyHostToDevice);
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    for(int i=0;i<3;++i) nc_q8w_linear(nullptr,dA,dW,dC,c.M,c.N,c.K,0,nullptr);
    cudaDeviceSynchronize();
    int iters=(c.N>100000)?10:30;
    cudaEventRecord(a);
    for(int i=0;i<iters;++i) nc_q8w_linear(nullptr,dA,dW,dC,c.M,c.N,c.K,0,nullptr);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms,a,b); ms/=iters;
    double wb=(double)c.N*r;
    printf("%-14s M=%d: %.3f ms  weight %.1f MB  (%.1f GB/s)\n",c.name,c.M,ms,wb/1e6,wb/ms/1e6);
    cudaFree(dW); cudaFree(dA); cudaFree(dC); cudaEventDestroy(a); cudaEventDestroy(b);
  }
}
