// First-order diffuse light transfer for a static scene. Visibility is sampled
// from full-scene directional shadow maps. All vertices reuse each map.
#include "common.cuh"
#include "vectors.cuh"
namespace sky {
struct Light{
    V3 dir,u,v;
};
struct Map{
    int size;
    float zoom;
    V3 origin;
    int* depth;
    D V3 project(V3 p, Light L)const{
        p=p-origin;
        return vec(dot(p,L.u)*zoom+size*.5f,dot(p,L.v)*zoom+size*.5f,dot(p,L.dir)*zoom);
    }
};
__global__ void cast(Map m,const Light* basis,const V3* p,const int3* f,int n){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    Light L=*basis;
    int3 face=f[k];
    V3 a=m.project(p[face.x],L),b=m.project(p[face.y],L),c=m.project(p[face.z],L);
    int x0=max(0,__float2int_rd(fminf(a.x,fminf(b.x,c.x)))),x1=min(m.size-1,__float2int_rd(fmaxf(a.x,fmaxf(b.x,c.x))));
    int y0=max(0,__float2int_rd(fminf(a.y,fminf(b.y,c.y)))),y1=min(m.size-1,__float2int_rd(fmaxf(a.y,fmaxf(b.y,c.y))));
    b-=a;c-=a;
    float det=b.x*c.y-b.y*c.x;
    if(fabsf(det)<1.e-9f||x0>x1||y0>y1)return;
    float inv=1.f/det;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        float u=x+.5f-a.x,v=y+.5f-a.y;
        float t=(u*c.y-v*c.x)*inv,w=(v*b.x-u*b.y)*inv;
        if(t>=0&&w>=0&&t+w<=1){
            int val=__float2int_rn(4096.f*(a.z+t*b.z+w*c.z));
            atomicMax(&m.depth[y*m.size+x],val);
        }
    }
}
__global__ void transfer(Map m,const Light* basis,const V3* p,const V3* normal,int n,float scale,float4* h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Light L=*basis;
    V3 a=m.project(p[i],L);
    float cos=dot(normal[i],L.dir);
    if(cos<=0)return;
    int x=int(a.x),y=int(a.y);
    float vis=1;
    if(unsigned(x)<unsigned(m.size)&&unsigned(y)<unsigned(m.size)){
        float z=m.depth[y*m.size+x]*(1.f/4096.f);
        float bias=1.5f+.5f/fmaxf(cos,.05f);
        vis=1.f-sat((z-a.z-bias)*.5f);
    }
    float value=vis*cos*scale;
    float4 r=h[i];
    h[i]=make_float4(r.x+value,r.y+L.dir.x*value,r.z+L.dir.y*value,r.w+L.dir.z*value);
}
} // sky
extern "C" int sky_transfer(const V3* pos,const V3* normal,const int3* tri,int nv,int nf,const sky::Light* basis,
                            int n,int resolution,float ox,float oy,float oz,float extent,int* texture,float4* transfer,char* err){
    try{
        sky::Map m{resolution,resolution/(2*extent),{ox,oy,oz},texture};
        CK(cudaMemset(transfer,0,nv*sizeof(float4)));
        for(int i=0;i<n;i++){
            CK(cudaMemset(texture,0x80,size_t(resolution)*resolution*sizeof(int)));
            sky::cast<<<(nf+127)/128,128>>>(m,basis+i,pos,tri,nf);
            sky::transfer<<<(nv+255)/256,256>>>(m,basis+i,pos,normal,nv,4.f/n,transfer);
        }
        FINISH;
    }FAILED
}
