// SPDX-License-Identifier: Apache-2.0
// Modified from NOAA-GFDL MOM6 ALE routines for CUDA C++17. See NOTICE.md.
// src/ALE/Recon1d_{PCM,PLM_CW,PLM_WLS,PLM_hybgen,PPM_CW,PPM_CWK,PPM_H4_2019}.F90
// Per-column storage carved from an exclusive caller-owned device arena.
// Edges and means for non-PCM schemes must be populated before evaluation.
#pragma once
#include <cfloat>
#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define RC_HD __host__ __device__
#else
#define RC_HD
#endif
namespace om4_recon {
enum Scheme {PCM,PLM_CW,PLM_WLS,PLM_hybgen,PPM_CW,PPM_CWK,PPM_H4_2019};
RC_HD inline double clip(double x){return x<0?0:x>1?1:x;}
RC_HD inline double mag(double x){return x<0?-x:x;}
RC_HD inline double larger(double a,double b){return a>b?a:b;}
template<Scheme S> struct Column {
  static constexpr bool ppm=S>=PPM_CW, nested=S==PPM_CW||S==PPM_CWK;
  static constexpr bool slope=S==PLM_WLS||S==PLM_hybgen;
  static constexpr int planes=S==PCM?1:nested?6:slope?4:3;
  int n{};bool check{};double neglect{};
  double *mean{},*left{},*right{},*slp{};
  struct Child {int n;bool check;double neglect;double *mean,*left,*right;} plm{};
  RC_HD bool init(int count,double* pool,int capacity,double tiny=DBL_MIN,bool debug=false){
    if(!pool || count<=0 || count>capacity/planes || mean)return false;
    n=count;mean=pool;check=debug;
    if constexpr(S!=PCM){left=pool+n;right=pool+2*n;neglect=tiny;}
    if constexpr(slope)slp=pool+3*n;
    if constexpr(nested)plm={n,debug,tiny,pool+3*n,pool+4*n,pool+5*n};
    return true;
  }
  RC_HD void destroy(){mean=left=right=nullptr;} // slope and nested PLM are separate source allocations
  RC_HD void reconstruct(const double* u){
    static_assert(S==PCM);for(int k=0;k<n;++k)mean[k]=u[k];
  }
  RC_HD double curvature(int k)const{return 3.*((mean[k]-left[k])+(mean[k]-right[k]));}
  RC_HD double f(int k,double t)const{
    if constexpr(S==PCM)return mean[k];
    double d=right[k]-left[k],z=clip(t),y=1.-z;
    if constexpr(S==PLM_WLS)return mean[k]+d*(t-.5);
    if constexpr(!ppm)return .5*((left[k]+d*z)+(right[k]+d*(z-1.)));
    double a=curvature(k),w=z<.5?0.:1.;
    return (1.-w)*(left[k]+z*(d+a*y))+w*(right[k]+y*(-d+a*z));
  }
  RC_HD double dfdx(int k,double t)const{
    if constexpr(S==PCM)return 0.;
    double d=right[k]-left[k];
    // Retain the upstream sign, even where it differs from differentiating f.
    if constexpr(ppm)return d+curvature(k)*(2.*clip(t)-1.);
    return d;
  }
  RC_HD double average(int k,double a,double b)const{
    if constexpr(S==PCM)return mean[k];
    double m=.5*(a+b),l=left[k],r=right[k];
    if constexpr(S==PLM_hybgen)return l+m*slp[k];
    if constexpr(!ppm)return .5*((l+(r-l)*m)+(r+(l-r)*(1.-m)));
    double c=.5*((mean[k]-l)+(mean[k]-r));
    if(m>=.5){a=1.-a;b=1.-b;m=.5*(a+b);l=right[k];r=left[k];}
    return l+((r-l)*m+c*(3.*(b+a)-2.*((a*a+b*b)+a*b)));
  }
  RC_HD double x(int k,double t)const{
    static_assert(S==PCM||S==PLM_CW||S==PPM_CWK);
    int hi=k+1<n?k+1:k,lo=k?k-1:k;
    double d=0.;
    if constexpr(S==PCM)d=mean[hi]-mean[lo];
    else{
      d=right[k]-left[k];
      if(d!=0.){
        if constexpr(S==PLM_CW)return clip((t-left[k])/d);
        double a=curvature(k),b=d+a,c=left[k]-t,root=sqrt(larger(0.,b*b+4.*a*c));
        return clip(-2.*c*(1./(b+__builtin_copysign(root,b))));
      }
      d=left[hi]-right[lo];
    }
    if constexpr(S==PPM_CWK)return d==0?.5:d<0?0.:1.;
    if(t==mean[k]||d==0)return .5;
    return (d>0)==(t>mean[k])?1.:0.;
  }
  RC_HD bool check_reconstruction(const double* u)const{
    static_assert(S!=PLM_WLS);
    for(int k=0;k<n;++k){
      double m=mean[k];
      if(mag(m-u[k])>0.)return true;
      if constexpr(S==PCM)continue;
      double l=left[k],r=right[k];
      if((m-l)*(r-m)<0.)return true;
      if constexpr(!ppm)
        if(mag(2.*m-(l+r))>DBL_EPSILON*larger(mag(2.*m),larger(mag(l),mag(r))))return true;
      if constexpr(S!=PLM_hybgen){
        if(k+1<n && (r-m)*(mean[k+1]-r)<0.)return true;
        if(k && (m-l)*(l-mean[k-1])<0.)return true;
      }
      if constexpr(ppm){
        if(k+1<n && (r-m)*(left[k+1]-r)<0.)return true;
        if(k && (m-l)*(l-right[k-1])<0.)return true;
      }
    }
    return false;
  }
};
}
