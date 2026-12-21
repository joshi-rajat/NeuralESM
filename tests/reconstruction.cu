// SPDX-License-Identifier: Apache-2.0
#include "../src/reconstruction.cuh"
#include <cstdio>
using namespace om4_recon;
#define CHECK(z) do{if(!(z))return __LINE__;}while(0)
template<Scheme S> RC_HD int exercise(){
  double pool[18]={},u[]={0.,2.,4.};
  Column<S> c;
  CHECK(!c.init(3,pool,3*c.planes-1));
  CHECK(c.init(3,pool,18,1.e-8,true)&&c.check);
  if constexpr(c.nested)CHECK(c.plm.right==pool+15 && c.plm.check && c.plm.neglect==1.e-8);
  if constexpr(S==PCM)c.reconstruct(u);
  else for(int k=0;k<3;k++){
    c.mean[k]=u[k];c.left[k]=u[k]-1.;c.right[k]=u[k]+1.;
    if constexpr(c.slope)c.slp[k]=2.;
  }
  if constexpr(S!=PLM_WLS){
    CHECK(!c.check_reconstruction(u));u[1]=5;CHECK(c.check_reconstruction(u));u[1]=2;
  }
  CHECK(c.f(1,.25)==(S==PCM?2.:1.5));
  CHECK(c.dfdx(1,.75)==(S==PCM?0.:2.));
  CHECK(c.average(1,0.,.5)==(S==PCM?2.:1.5));
  CHECK(c.average(1,.5,1.)==(S==PCM?2.:2.5));
  if constexpr(S==PCM||S==PLM_CW||S==PPM_CWK){
    CHECK(c.x(1,2.)==.5 && c.x(1,4.)==1.);
    if constexpr(S!=PCM){c.left[1]=c.right[1]=2.;CHECK(c.x(1,3.)==1.);c.left[1]=1;c.right[1]=3;}
  }
  if constexpr(c.ppm){
    c.mean[1]=2.25;
    CHECK(c.f(1,.5)==2.375 && c.dfdx(1,.25)==1.25);
    CHECK(c.average(1,0.,1.)==2.25 && c.average(1,0.,.5)==1.75);
  }
  c.destroy();CHECK(!c.mean&&!c.left&&!c.right);
  return 0;
}
RC_HD int cases(){
  int status[]={exercise<PCM>(),exercise<PLM_CW>(),exercise<PLM_WLS>(),exercise<PLM_hybgen>(),exercise<PPM_CW>(),exercise<PPM_CWK>(),exercise<PPM_H4_2019>()};
  for(int i:status)if(i)return i;
  return 0;
}
#ifdef __CUDACC__
__global__ void run(int* result){*result=cases();}
#endif
int main(){
#ifdef __CUDACC__
  int* d=nullptr;if(cudaMallocManaged(&d,sizeof(int))!=cudaSuccess)return 1;
  *d=-1;run<<<1,1>>>(d);if(cudaDeviceSynchronize()!=cudaSuccess)return 2;
  int code=*d;cudaFree(d);
#else
  int code=cases();
#endif
  if(code)std::fprintf(stderr,"failure line %d\n",code);
  return code!=0;
}
