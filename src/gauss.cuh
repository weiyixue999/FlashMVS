#pragma once
#include "common.cuh"
#include "vectors.cuh"
#include <cuda_fp16.h>
namespace gs {
struct Gaussian {
    float4 pos;       // world center, local voxel scale
    float4 surf;      // front normal, opacity [0,1]
    float4 axes;      // world stddev along tangent, bitangent and normal, quality
    float4 rgb;       // DC color at the surface normal, spare
};
struct SH {V3 r,g,b;};
D float4 f4(V3 a,float w){return make_float4(a.x,a.y,a.z,w);}
D V3 basis(V3 n){
    // Stable orthonormal basis in the tangent plane.
    float s=copysignf(1.f,n.z);
    float a=-1.f/(s+n.z);
    return vec(1.f+s*n.x*n.x*a,s*n.x*n.y*a,-s*n.x);
}
D V3 viewdir(V3 n,V3 ray){return ray+.70f*n;}
D V3 appearance(const SH& sh,V3 v){
    return vec(dot(sh.r,v),dot(sh.g,v),dot(sh.b,v));
}
D V3 read_rgb(const Gaussian& g,const SH* sh,int i,V3 ray){
    V3 col=v3(g.rgb);
    if(sh)col+=appearance(sh[i],viewdir(v3(g.surf),ray));
    return clamp3(col,0.f,1.f);
}
struct Camera {
    V3 r[3],c;
    float fx,fy,cx,cy;
    D V3 rot(V3 x)const{return vec(dot(r[0],x),dot(r[1],x),dot(r[2],x));}
    D V3 inv(V3 v)const{return r[0]*v.x+r[1]*v.y+r[2]*v.z;}
};
D Camera view(const Cam& a,int w,int h){
    Camera c;
    for(int j=0;j<3;++j)c.r[j]=vec(a.R[3*j],a.R[3*j+1],a.R[3*j+2]);
    c.c=center(a);
    c.fx=a.fx*w/a.w;c.cx=a.cx*w/a.w;
    c.fy=a.fy*h/a.h;c.cy=a.cy*h/a.h;
    return c;
}
}
