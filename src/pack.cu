#include "gauss.cuh"
namespace output {
using namespace gs;
#pragma pack(push,1)
struct Point {float x,y,z,nx,ny,nz;U8 r,g,b;};
struct Tri {U8 n;int a,b,c;};
#pragma pack(pop)
static_assert(sizeof(Point)==27 && sizeof(Tri)==13);
__global__ void mesh(int n,int f,const V3* xyz,const V3* normal,const uchar3* rgb,const int3* tri,U8* data){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        V3 v=xyz[i],a=normal[i];uchar3 c=rgb[i];
        reinterpret_cast<Point*>(data)[i]={v.x,v.y,v.z,a.x,a.y,a.z,c.x,c.y,c.z};
    }
    if(i<f){
        int3 t=tri[i];
        reinterpret_cast<Tri*>(data+size_t(n)*27)[i]={3,t.x,t.y,t.z};
    }
}
D float4 quat(V3 n) {
    V3 u=basis(n),v=cross(n,u);
    float tr=u.x+v.y+n.z;
    float w,x,y,z;
    if(tr>0){
        float s=2.f*sqrtf(tr+1);
        w=.25f*s;x=(v.z-n.y)/s;y=(n.x-u.z)/s;z=(u.y-v.x)/s;
    }else if(u.x>v.y&&u.x>n.z){
        float s=2.f*sqrtf(1+u.x-v.y-n.z);
        w=(v.z-n.y)/s;x=.25f*s;y=(v.x+u.y)/s;z=(n.x+u.z)/s;
    }else if(v.y>n.z){
        float s=2.f*sqrtf(1+v.y-u.x-n.z);
        w=(n.x-u.z)/s;x=(v.x+u.y)/s;y=.25f*s;z=(n.y+v.z)/s;
    }else{
        float s=2.f*sqrtf(1+n.z-u.x-v.y);
        w=(u.y-v.x)/s;x=(n.x+u.z)/s;y=(v.z+n.y)/s;z=.25f*s;
    }
    return make_float4(w,x,y,z);
}
D void store(float* p,int off,V3 a){p[off]=a.x;p[off+1]=a.y;p[off+2]=a.z;}
D V3 sh1(V3 a){return vec(-a.y,a.z,-a.x)*(1.f/.4886025119029199f);}
__global__ void materialize(const Gaussian* g,const SH* sh,int n,float* surf,float* vol,int rest){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Gaussian a=g[i];
    SH b=sh[i];
    V3 normal=v3(a.surf);
    float4 q=quat(normal);
    float alpha=logf(a.surf.w/(1.f-a.surf.w));
    V3 dc=(v3(a.rgb)+appearance(b,normal*.70f)-v3(.5f))*(1.f/.28209479177387814f);
    for(int k=0;k<2;k++){
        int nums=2+k;
        float* p=(k?vol:surf)+size_t(i)*(14+nums+3*rest);
        store(p,0,v3(a.pos));store(p,3,normal);store(p,6,dc);
        store(p,9,sh1(b.r));store(p,9+rest,sh1(b.g));store(p,9+2*rest,sh1(b.b));
        for(int z=3;z<rest;z++)p[9+z]=p[9+rest+z]=p[9+2*rest+z]=0;
        int j=9+3*rest;
        p[j++]=alpha;p[j++]=logf(a.axes.x);p[j++]=logf(a.axes.y);
        if(k)p[j++]=logf(a.axes.z);
        p[j++]=q.x;p[j++]=q.y;p[j++]=q.z;p[j]=q.w;
    }
}
}
extern "C" int pack_mesh(int nv,int nf,const V3* pos,const V3* n,const uchar3* rgb,const int3* t,U8* buffer,char* err){
    try{
        output::mesh<<<(std::max(nv,nf)+255)/256,256>>>(nv,nf,pos,n,rgb,t,buffer);
        FINISH;
    } FAILED
}
extern "C" int pack_gaussians(const gs::Gaussian* g,const gs::SH* sh,int count,float* a,float* b,int rest,char* err){
    try{
        output::materialize<<<(count+255)/256,256>>>(g,sh,count,a,b,rest);
        FINISH;
    } FAILED
}
__global__ void split_rgb(const uchar3* in,U8* luma,U8* rgb,int wh){
    int p=blockIdx.x*blockDim.x+threadIdx.x,i=blockIdx.y;
    if(p>=wh)return;
    uchar3 a=in[i*wh+p];
    luma[i*wh+p]=U8(.299f*a.x+.587f*a.y+.114f*a.z+.5f);
    rgb+=3ull*i*wh+p;
    rgb[0]=a.x;rgb[wh]=a.y;rgb[2*wh]=a.z;
}
extern "C" int unpack_rgb(const uchar3* in,U8* luma,U8* rgb,int n,int wh,char* err){
    try{
        split_rgb<<<dim3((wh+255)/256,n),256>>>(in,luma,rgb,wh);
        CK(cudaGetLastError());return 0;
    } FAILED
}
