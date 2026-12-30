#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <cstdint>

#define CK(e) do { cudaError_t err=(e); if(err!=cudaSuccess) throw std::runtime_error( \
 std::string(#e)+" at line "+std::to_string(__LINE__)+": "+cudaGetErrorString(err)); }while(0)
#define D __device__ __forceinline__
constexpr int V=20;
struct Pair { float a[9], b[3], ix; };
struct Cam {
    float fx,fy,cx,cy, w,h, qlo,qhi, dq;
    float R[9], C[3];
    Pair v[V];
};
static_assert(sizeof(Cam)==(21+V*13)*4);
using Tex=cudaTextureObject_t;
using U64=unsigned long long;

D float3 mul(const float* m,float x,float y,float z) {
    return make_float3(x*m[0]+y*m[1]+z*m[2],x*m[3]+y*m[4]+z*m[5],x*m[6]+y*m[7]+z*m[8]);
}
D float3 tmul(const float* m,float3 a) {
    return make_float3(a.x*m[0]+a.y*m[3]+a.z*m[6],a.x*m[1]+a.y*m[4]+a.z*m[7],a.x*m[2]+a.y*m[5]+a.z*m[8]);
}
D float3 proj(const Pair& p,float u,float v,float q) {
    float3 x=mul(p.a,u,v,1);
    return make_float3(x.x+p.b[0]*q,x.y+p.b[1]*q,x.z+p.b[2]*q);
}
D unsigned mix32(unsigned x) {
    x ^= x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16; return x;
}
D float rand1(unsigned &r) { r=1664525*r+1013904223; return (r>>8)*(1.f/8388608.f)-1.f; }
D float tex(Tex t,float x,float y,int i) { return tex2DLayered<float>(t,x,y,i); }
D float clip(float x,float a,float b) { return fminf(b,fmaxf(a,x)); }

D float3 world(const Cam& c,float u,float v,float z) {
    float3 p=tmul(c.R,make_float3((u-c.cx)*z/c.fx,(v-c.cy)*z/c.fy,z));
    return make_float3(p.x+c.C[0],p.y+c.C[1],p.z+c.C[2]);
}
