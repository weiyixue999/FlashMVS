#include "gauss.cuh"
namespace gs {
// Stratified surface sampling in a smooth contracted grid. The key is unique
// within the grid. Each retained point still has a real reference pixel.
struct Bin {U64 key,rank;};
struct Seeds {
    Bin* table;
    V3 o;
    float r,h;
    int mask;
    unsigned* counts;
};
D unsigned spread(unsigned x){
    x=(x|(x<<16))&0x030000ff;
    x=(x|(x<<8))&0x0300f00f;
    x=(x|(x<<4))&0x030c30c3;
    x=(x|(x<<2))&0x09249249;
    return x;
}
D unsigned code(int x,int y,int z){
    return spread(x)|(spread(y)<<1)|(spread(z)<<2);
}
__global__ void bin(Scene s,Seeds g,int need){
    int p=blockIdx.x*blockDim.x+threadIdx.x,i=blockIdx.y;
    if(p>=s.w*s.h)return;
    int id=i*s.w*s.h+p;
    int k=s.support[id];
    if(k<need||k==255)return;
    float z=s.z[id];
    V3 d=s.pos(i,p,z)-g.o;
    float factor=2.f/(1.f+sqrtf(1.f+sq(d)/(g.r*g.r)));
    V3 a=d*(factor/g.h);
    int x=__float2int_rn(a.x),y=__float2int_rn(a.y),q=__float2int_rn(a.z);
    V3 err=a-vec(x,y,q);
    V3 N=s.normal(i,p);
    float front=sat(-N.z);
    float score=(.15f+sat(k*.10f))*(.48f+.52f*front)*(.25f+.75f/(1.f+1.5f*sq(err)))/z;
    U64 key=(U64(x+32768)<<32)|(U64(y+32768)<<16)|U64(q+32768);
    unsigned hash=mix32(unsigned(key)^mix32(unsigned(key>>32)));
    for(int l=0;l<80;l++){
        Bin& e=g.table[(hash+l*((hash>>16)|1u))&g.mask];
        U64 t=atomicCAS(&e.key,0ULL,key);
        if(!t||t==key){
            atomicMax(&e.rank,(U64(__float_as_uint(score))<<32)|unsigned(id));
            return;
        }
    }
    atomicAdd(g.counts+1,1u);
}
__global__ void ordered(Seeds g,int* ids,int* keys,int cap,int shift){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>g.mask)return;
    Bin e=g.table[j];
    if(!e.key)return;
    unsigned z=atomicAdd(g.counts,1u);
    if(z>=unsigned(cap))return;
    ids[z]=unsigned(e.rank);
    int x=int((e.key>>32)&65535)-32768,y=int((e.key>>16)&65535)-32768,q=int(e.key&65535)-32768;
    keys[z]=code((x>>shift)+512,(y>>shift)+512,(q>>shift)+512);
}
__global__ void build(Scene s,V3 origin,float radius,float pitch,int n,const int* ids,Gaussian* out,
        float stddev,float opacity,float thick,float blend){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    int id=ids[k],i=id/(s.w*s.h),p=id%(s.w*s.h);
    const auto &a=s.cams[i];
    float z=s.z[id],u=p%s.w+.5f,v=p/s.w+.5f;
    V3 x=s.pos(i,p,z),n0=tmul(a.R,s.normal(i,p));
    float conf=sat(.13f*s.support[id]);
    float r=sqrtf(1.f+sq(x-origin)/(radius*radius));
    float h=pitch*.5f*(1+r)*cbrtf(r);
    float pix=z/a.fx;
    float w=clip(h,.48f*pix,3.5f*pix);
    V3 col=s.color(i,u,v);
    // Guided radiance fusion. Reject foreground/background conflicts in RGB
    // as well as depth; preserve the strongest observation at high gradients.
    V3 high=col,nrm=n0; float mass=1.f,wn=1.f;
    for(int j=0;j<8;++j){
        const Pair& pair=a.v[j];
        int b=int(pair.ix);if(b<0)break;
        V3 t=proj(pair,u,v,1/z);
        if(t.z<=0)continue;
        float m=t.x/t.z,l=t.y/t.z;
        if(m<0||l<0||m>=s.w||l>=s.h)continue;
        int q=int(l)*s.w+int(m);
        float dz=s.z[b*s.w*s.h+q]-t.z*z;
        if(fabsf(dz)>.012f*z)continue;
        V3 c=s.color(b,m,l);
        float a1=1.f/(1.f+16.f*sq(c-col)+sq(vec(dz/pix,0,0))*.2f);
        V3 norm=tmul(s.cams[b].R,s.normal(b,q));
        float w1=a1*sat(2.f*dot(n0,norm)-1.f);
        nrm+=norm*w1; wn+=w1;
        high+=c*a1;mass+=a1;
    }
    nrm=unit(nrm/wn);
    V3 rgb=col*(1-blend)+high*(blend/mass);
    float base=w*stddev;
    out[k]={f4(x,w),f4(nrm,clip(opacity*(.48f+.52f*conf),.035f,.94f)),
            make_float4(base,base,base*thick,conf),f4(rgb,0)};
}
}
extern "C" int seed_index(int n,int w,int h,const Cam* cams,const float* d,const float* normals,const U8* supports,
                          float x,float y,float z,float radius,float pitch,int slots,gs::Bin* bins,
                          unsigned* counts,int* ids,int* keys,int cap,int need,char* err) {
    try {
        gs::Seeds grid{bins,{x,y,z},radius,pitch,slots-1,counts};
        gs::bin<<<dim3((w*h+255)/256,n),256>>>({{},cams,d,normals,supports,n,w,h},grid,need);
        int shift=0;
        while((2.f*radius/pitch)/(1<<shift)>=511)shift++;
        gs::ordered<<<(slots+255)/256,256>>>(grid,ids,keys,cap,shift);
        FINISH;
    } FAILED
}
extern "C" int seed_build(int n,int w,int h,int W,int H,const U8* rgb,const Cam* cams,const float* d,
        const float* normals,const U8* supports,float x,float y,float z,float radius,float pitch,
        int num,const int* ids,gs::Gaussian* out,float stddev,float opacity,float thick,float blend,char* err){
    try{
        gs::build<<<(num+255)/256,256>>>({{rgb,W,H},cams,d,normals,supports,n,w,h},{x,y,z},radius,pitch,
            num,ids,out,stddev,opacity,thick,blend);
        FINISH;
    } FAILED
}
// Background splats are optical only. They never enter the depth, mesh or
// geometric point set. A deterministic sphere gives coverage at novel angles.
namespace gs {
__global__ void far_field(Scene s,V3 origin,float radius,int size,Gaussian* extra,int *count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    float a=(i+.5f)*(2.f/size)-1.f;
    float rho=sqrtf(fmaxf(1-a*a,0.f)),angle=2.f*3.14159265f*float(fmod(0.61803398874989485*double(i),1.));
    V3 ray=vec(rho*cosf(angle),rho*sinf(angle),a);
    V3 p=origin+ray*radius;
    V3 rgb=v3(0.f);float sum=0;
    for(int j=0;j<s.n;j++){
        auto& c=s.cams[j];
        V3 t=at(c,p);
        if(t.z<=0.f)continue;
        float u=c.fx*t.x/t.z+c.cx,v=c.fy*t.y/t.z+c.cy;
        if(u<0||v<0||u>=s.w||v>=s.h)continue;
        float z=s.z[j*s.w*s.h+int(v)*s.w+int(u)];
        // Holes and distant surfaces anchor the far field. Near occluders
        // can vote only if no view sees this direction unobstructed.
        float w=z==0?1.f:.003f+sat(8.f*z/radius-.9f)*.35f;
        V3 col=s.color(j,u,v);
        rgb+=col*w;sum+=w;
    }
    if(sum==0)return;
    int k=atomicAdd(count,1);
    float h=radius*sqrtf(12.5663706f/size);
    extra[k]={f4(p,h),f4(-ray,.82f),make_float4(1.24f*h,1.24f*h,.08f*h,0.f),f4(rgb/sum,1)};
}
}
extern "C" int seed_sky(int n,int w,int h,int W,int H,const U8* rgb,const Cam* cams,const float* d,
    float x,float y,float z,float radius,int num,gs::Gaussian* out,int* count,char* err){
    try{
        gs::far_field<<<(num+255)/256,256>>>({{rgb,W,H},cams,d,nullptr,nullptr,n,w,h},
          {x,y,z},radius,num,out,count);
        FINISH;
    } FAILED
}
