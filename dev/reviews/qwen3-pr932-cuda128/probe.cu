#include "fg2r48l2_tu.cu"
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <cstring>
#define CK(x) do {cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA line %d: %s\n",__LINE__,cudaGetErrorString(e));std::exit(2);}}while(0)
uint32_t rng=1;
float rnd(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return ((rng&65535)/32768.f-1.f);}
template<class T>T* alloc(size_t n){T* p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T> void occupancy(bool a16){
 auto f=a16?fg2r48l2::fg2r48K<T,true,false,true>:fg2r48l2::fg2r48K<T,false,false,true>;
 cudaFuncAttributes a{};CK(cudaFuncGetAttributes(&a,f));int b=0;CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b,f,128,REVIEW_SMEM));
 printf("occupancy outbytes=%zu a16=%d regs=%d local=%zu smem=%d blocks=%d\n",sizeof(T),a16,a.numRegs,a.localSizeBytes,REVIEW_SMEM,b);
}
template<class T> void run(const std::string& dir,int n,int h,int rows,int seed,bool a16,half* q,uint8_t* bias,int stride,float* qb,unsigned* ov){
 size_t count=(size_t)n*h*rows*48,bytes=count*sizeof(T);auto raw=alloc<uint8_t>(bytes+256);CK(cudaMemset(raw,0xA5,bytes+256));CK(cudaMemset(ov,0,sizeof(unsigned)));
 T* out=reinterpret_cast<T*>(raw+128);
 if constexpr(sizeof(T)==1)fg2r48l2::launchOut8E8(a16,q,bias,stride,reinterpret_cast<uint8_t*>(out),n,h,1.f/std::sqrt(48.f),qb,rows,ov,0);
 else fg2r48l2::launchHalfE8(a16,q,bias,stride,reinterpret_cast<half*>(out),n,h,1.f/std::sqrt(48.f),qb,rows,ov,0);
 CK(cudaGetLastError());CK(cudaDeviceSynchronize());unsigned overflow;CK(cudaMemcpy(&overflow,ov,sizeof(unsigned),cudaMemcpyDeviceToHost));
 std::vector<uint8_t> v(bytes+256);CK(cudaMemcpy(v.data(),raw,v.size(),cudaMemcpyDeviceToHost));
 for(size_t i=0;i<128;i++)if(v[i]!=0xA5||v[bytes+128+i]!=0xA5){fprintf(stderr,"output guard changed\n");std::exit(3);}
 size_t nonfinite=0,nonzero=0;
 for(size_t i=0;i<count;i++){
  if constexpr(sizeof(T)==1){uint8_t b=v[128+i];nonfinite+=((b&127)==127);nonzero+=((b&127)!=0);}
  else {uint16_t b;std::memcpy(&b,v.data()+128+2*i,2);nonfinite+=((b&0x7c00)==0x7c00);nonzero+=((b&0x7fff)!=0);}
 }
 if(nonfinite||!nonzero||overflow){fprintf(stderr,"invalid output n%d h%d r%d a%d type%zu nf%zu nz%zu ov%u\n",n,h,rows,a16,sizeof(T),nonfinite,nonzero,overflow);std::exit(4);}
 std::string name=dir+"/n"+std::to_string(n)+"-h"+std::to_string(h)+"-r"+std::to_string(rows)+"-s"+std::to_string(seed)+"-a"+std::to_string(a16)+"-b"+std::to_string(sizeof(T))+".bin";
 std::ofstream f(name,std::ios::binary);f.write(reinterpret_cast<char*>(v.data()+128),bytes);if(!f){fprintf(stderr,"write failed\n");std::exit(5);}
 printf("ok n=%d h=%d rows=%d seed=%d a16=%d bytes=%zu overflow=%u\n",n,h,rows,seed,a16,bytes,overflow);fflush(stdout);CK(cudaFree(raw));
}
int main(int argc,char**argv){
 if(argc<3)return 1;std::string dir=argv[1];int seed=std::atoi(argv[2]);int only=argc>3?std::atoi(argv[3]):0;
 cudaDeviceProp p{};CK(cudaGetDeviceProperties(&p,0));printf("GPU %s SMs=%d cc=%d%d\n",p.name,p.multiProcessorCount,p.major,p.minor);
 if(!fg2r48l2::readyE8(89)){fprintf(stderr,"readyE8 false\n");return 2;}
 occupancy<uint8_t>(false);occupancy<uint8_t>(true);occupancy<half>(false);occupancy<half>(true);
 for(int n:{129,200,577,800,928,1000,1184,1312,1600}){
  if(only&&only!=n)continue;
  for(int h:{1,16})for(int rows:{1,5}){
   rng=uint32_t(seed*1234567+n*1009+h*101+rows);int stride=(n+15)/16*16;
   std::vector<half> q((size_t)rows*n*4*h*48);for(auto& x:q)x=__float2half(rnd()*0.5f);
   std::vector<uint8_t>b((size_t)h*n*stride);for(auto&x:b){__nv_fp8_e4m3 v(rnd()*2.f);x=v.__x;}
   std::vector<float>qb(h*48);for(auto&x:qb)x=rnd()*0.1f;
   auto dq=alloc<half>(q.size());auto db=alloc<uint8_t>(b.size());auto dqb=alloc<float>(qb.size());auto ov=alloc<unsigned>(1);
   CK(cudaMemcpy(dq,q.data(),q.size()*2,cudaMemcpyHostToDevice));CK(cudaMemcpy(db,b.data(),b.size(),cudaMemcpyHostToDevice));CK(cudaMemcpy(dqb,qb.data(),qb.size()*4,cudaMemcpyHostToDevice));
   for(bool a16:{false,true}){run<uint8_t>(dir,n,h,rows,seed,a16,dq,db,stride,dqb,ov);run<half>(dir,n,h,rows,seed,a16,dq,db,stride,dqb,ov);}
   CK(cudaFree(ov));CK(cudaFree(dqb));CK(cudaFree(db));CK(cudaFree(dq));
  }
 }
}
