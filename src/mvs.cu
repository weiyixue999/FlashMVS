// Multi-scale, plane-based PatchMatch. Pixel centers are (x+.5,y+.5).
// Plane = inverse depth + its two full-resolution pixel derivatives + similarity.
// Source warps use K_s (R_s R_r^T K_r^-1 p + t_sr q) in full-res coordinates.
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

__global__ void gray(const uchar3* bgr,unsigned char* out,int pixels) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<pixels) {
        uchar3 v=bgr[i];
        out[i]=(29*v.x+150*v.y+77*v.z+128)>>8;
    }
}
__global__ void down(const unsigned char* a,unsigned char* b,int w,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        int j=4*(i/w)*w+2*(i%w);
        b[i]=(a[j]+a[j+1]+a[j+2*w]+a[j+2*w+1]+2)/4;
    }
}

// Thirteen taps on a 5x5 footprint. Samples are projected on the candidate
// plane (no fronto-parallel or fixed pixel-disparity assumption).
constexpr int NT=13;
D int ox(int k){return (k<9)?k%3-1:(k==9?-2:(k==10?2:0));}
D int oy(int k){return (k<9)?k/3-1:(k==11?-2:(k==12?2:0));}
struct Patch {
    float val[NT], var;
    D void load(Tex t,float x,float y,int n) {
        float m=0;
        #pragma unroll
        for(int k=0;k<NT;++k) { val[k]=tex(t,x+ox(k),y+oy(k),n); m+=val[k]; }
        m*=1.f/NT; var=0;
        #pragma unroll
        for(int k=0;k<NT;++k) { val[k]-=m; var+=val[k]*val[k]; }
    }
    D float score(Tex t,const Cam* cams,const Cam& c,float u,float v,float s,
                  float4 p,int views) const {
        float best=-1,second=-1;
        for(int j=0;j<views;j++) {
            auto& L=c.v[j];
            int id=int(L.ix);
            if(id<0) break;
            float3 b=proj(L,u,v,p.x);
            if(b.z<=0.01f || b.x<2*s*b.z || b.x>(cams[id].w-2*s)*b.z ||
               b.y<2*s*b.z || b.y>(cams[id].h-2*s)*b.z) continue;
            // Apply the plane-induced homography, factoring out the pyramid scale.
            float x=b.x/s,y=b.y/s,z=b.z;
            float dx=L.a[0]+p.y*L.b[0],dy=L.a[1]+p.z*L.b[0];
            float ex=L.a[3]+p.y*L.b[1],ey=L.a[4]+p.z*L.b[1];
            float zx=s*(L.a[6]+p.y*L.b[2]),zy=s*(L.a[7]+p.z*L.b[2]);
            float sum=0,sq=0,cross=0;
            #pragma unroll
            for(int k=0;k<NT;k++) {
                float f=1.f/(z+ox(k)*zx+oy(k)*zy);
                float g=tex(t,(x+ox(k)*dx+oy(k)*dy)*f,(y+ox(k)*ex+oy(k)*ey)*f,id);
                sum+=g; sq+=g*g; cross+=g*val[k];
            }
            float a=cross*rsqrtf(var*fmaxf(sq-sum*sum*(1.f/NT),0.00015f));
            second=fmaxf(second,fminf(a,best)); best=fmaxf(a,best);
        }
        return fminf(1.f,0.5f*(best+second));
    }
};
struct Pixel {
    Tex t; const Cam *cams; const Cam &c; float u,v,s; int views; const Patch &patch;
    D void test(float4 &best,float4 p) const {
        if(p.x<c.qlo || p.x>c.qhi) return;
        p.w=patch.score(t,cams,c,u,v,s,p,views);
        if(p.w>best.w) best=p;
    }
    D void copy(float4 &best,const float4* old,int w,int h,int x,int y,float step) const {
        if((unsigned)x>=(unsigned)w || (unsigned)y>=(unsigned)h) return;
        float4 p=old[y*w+x];
        p.x+=p.y*(u-(x+.5f)*step)+p.z*(v-(y+.5f)*step);
        test(best,p);
    }
};
__global__ void solve(Tex texid,const Cam* cams,const float* seeds,const float4* in,
                      float4* out,int w,int h,int scale,int iter,int span,int views) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,i=blockIdx.z;
    if(x>=w||y>=h)return;
    int id=(i*h+y)*w+x;
    const Cam& c=cams[i];
    float u=(x+.5f)*scale,v=(y+.5f)*scale;
    if(u>=c.w||v>=c.h) { out[id]=make_float4(0,0,0,-2); return; }
    Patch patch; patch.load(texid,x+.5f,y+.5f,i);
    Pixel px{texid,cams,c,u,v,float(scale),views,patch};
    unsigned r=mix32(unsigned(id)+iter*0xacf1451u+scale*17);
    float4 best=make_float4(0,0,0,-2);
    if(iter==0) {
        if(scale==4) {
            // Nearest sparse depth in the coarsest grid, plus broader proposals.
            float q=seeds[id];
            px.test(best,make_float4(q,0,0,-2));
            for(int a=0;a<7;a++){
                float q1=a<4?q*(1.f+0.14f*rand1(r)):c.qlo+(c.qhi-c.qlo)*(.5f+.5f*rand1(r));
                float dx=rand1(r),dy=rand1(r);
                px.test(best,make_float4(q1,dx*q1/c.fx,dy*q1/c.fy,-2));
            }
        } else {
            int a=x/2,b=y/2,dx=2*(x&1)-1,dy=2*(y&1)-1;
            const float4* prev=in+i*(w/2)*(h/2);
            px.copy(best,prev,w/2,h/2,a,b,2*scale);
            px.copy(best,prev,w/2,h/2,a+dx,b,2*scale);
            px.copy(best,prev,w/2,h/2,a,b+dy,2*scale);
            px.copy(best,prev,w/2,h/2,a+dx,b+dy,2*scale);
        }
    } else {
        best=in[id];
        const float4* prev=in+i*w*h;
        px.copy(best,prev,w,h,x+span,y,scale);
        px.copy(best,prev,w,h,x-span,y,scale);
        px.copy(best,prev,w,h,x,y+span,scale);
        px.copy(best,prev,w,h,x,y-span,scale);
    }
    if(best.x==0) best=make_float4((c.qlo+c.qhi)*.5f,0,0,-2);
    float4 base=best;
    float step=c.dq*scale*(iter==0?.8f:(iter==1?.45f:.22f));
    float4 a=base,b=base; a.x-=step;b.x+=step;
    a.w=b.w=-2;
    px.test(a,a); px.test(b,b);
    if(a.w>best.w) best=a;
    if(b.w>best.w) best=b;
    if(base.w>=a.w && base.w>=b.w && a.w>-.9f && b.w>-.9f) {
        float den=2*base.w-a.w-b.w;
        if(den>0.003f) {
            float4 vertex=base;
            vertex.x+=step*.5f*(b.w-a.w)/den;
            px.test(best,vertex);
        }
    }
    float4 alt=best;
    float noise=(scale==4 && iter<=1)?1.8f:.65f;
    alt.y+=noise*rand1(r)*alt.x/c.fx; alt.z+=noise*rand1(r)*alt.x/c.fy;
    px.test(best,alt);
    if(patch.var<0.00012f) best.w=-1;
    out[id]=best;
}

D float3 world(const Cam& c,float u,float v,float z) {
    float3 p=tmul(c.R,make_float3((u-c.cx)*z/c.fx,(v-c.cy)*z/c.fy,z));
    return make_float3(p.x+c.C[0],p.y+c.C[1],p.z+c.C[2]);
}
// All source maps in this pass are immutable. Average depths after lifting
// the subpixel projections onto the candidate planes of the source cameras.
__global__ void check(const Cam* cams,const float4* planes,float* depth,unsigned char* supports,
                      int w,int h,float ncc,float rel,float reproj,int least) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,i=blockIdx.z;
    if(x>=w||y>=h)return;
    const Cam& c=cams[i]; int id=(i*h+y)*w+x;
    float4 p=planes[id]; depth[id]=0; supports[id]=0;
    if(p.w<ncc || p.x<=0) return;
    float u=x+.5f,v=y+.5f, z=1/p.x, acc=z;
    int cnt=0;
    for(int k=0;k<V;k++) {
        int j=int(c.v[k].ix);
        if(j<0) break;
        const Cam& s=cams[j];
        float3 t=proj(c.v[k],u,v,p.x);
        if(t.z<=0)continue;
        float a=t.x/t.z,b=t.y/t.z;
        if(a<0||a>=s.w||b<0||b>=s.h)continue;
        float4 q=planes[(j*h+int(b))*w+int(a)];
        if(q.w<ncc-.12f || q.x<=0) continue;
        float d=1.f/(q.x+q.y*(a-int(a)-.5f)+q.z*(b-int(b)-.5f));
        if(fabsf(d-t.z*z)>rel*t.z*z)continue;
        float3 X=world(s,a,b,d);
        float3 r=mul(c.R,X.x-c.C[0],X.y-c.C[1],X.z-c.C[2]);
        if(r.z<=0)continue;
        float ex=c.fx*r.x/r.z+c.cx-u,ey=c.fy*r.y/r.z+c.cy-v;
        if(ex*ex+ey*ey>reproj*reproj)continue;
        acc+=r.z; ++cnt;
    }
    if(cnt>=least) {depth[id]=acc/(1+cnt); supports[id]=cnt;}
}
// A missing depth can be recovered only if at least two measured source
// depths agree with the proposed reference ray. Never read another fill.
// The guide is forward-warped from measured pixels, nearest positive Z wins.
__global__ void scatter(const Cam* cams,const float* d,int* guide,int w,int h) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,i=blockIdx.z;
    if(x>=w||y>=h)return;
    const Cam& c=cams[i]; float z=d[(i*h+y)*w+x];
    if(z<=0)return;
    for(int k=0;k<V;k++) {
        int j=int(c.v[k].ix);
        if(j<0)break;
        float3 a=proj(c.v[k],x+.5f,y+.5f,1/z);
        if(a.z<=0)continue;
        float u=a.x/a.z,v=a.y/a.z;
        if(u<0||u>=cams[j].w||v<0||v>=cams[j].h)continue;
        int q=(j*h+int(v))*w+int(u);
        if(d[q]<=0)atomicMin(guide+q,__float_as_int(z*a.z));
    }
}

__global__ void rescue(Tex texid,const Cam* cams,const float4* planes,const float* d,
                       const int* guide,float* dst,unsigned char* provenance,int w,int h,float rel,float reproj,int least) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,i=blockIdx.z;
    if(x>=w||y>=h)return;
    const Cam& c=cams[i]; int id=(i*h+y)*w+x;
    dst[id]=d[id];
    if(d[id]>0||x>=c.w||y>=c.h)return;
    float u=x+.5f,v=y+.5f,ref=tex(texid,u,v,i);
    float last=0,best=0,quality=-1;
    for(int trial=0;trial<6;trial++) {
        float z;
        if(trial==0) {
            if(guide[id]==0x7f7f7f7f) continue;
            z=__int_as_float(guide[id]);
        } else if(trial==1) {
            if(planes[id].x<=0)continue;
            z=1/planes[id].x;
        } else {
            int dx=trial==2?-1:(trial==3?1:0),dy=trial==4?-1:(trial==5?1:0);
            z=0;
            for(int t=1;t<=16;t*=2) {
                if((unsigned)(x+t*dx)>=(unsigned)w||(unsigned)(y+t*dy)>=(unsigned)h)break;
                int m=id+t*(dy*w+dx);
                if(d[m]<=0)continue;
                float4 p=planes[m];
                z=1.f/(1.f/d[m]-t*(dx*p.y+dy*p.z));
                break;
            }
        }
        if(!(z>0) || fabsf(last-z)<.002f*z)continue;
        last=z;
        int count=0; float sum=0,residual=0;
        for(int k=0;k<V;k++) {
            int j=int(c.v[k].ix);
            if(j<0)break;
            const Cam& s=cams[j]; float3 t=proj(c.v[k],u,v,1/z);
            if(t.z<=0)continue;
            float a=t.x/t.z,b=t.y/t.z;
            if(a<0||a>=s.w||b<0||b>=s.h)continue;
            int idx=(j*h+int(b))*w+int(a);
            float source=d[idx];
            if(source<=0)continue;
            float4 p=planes[idx];
            float dep=1.f/(1/source+p.y*(a-int(a)-.5f)+p.z*(b-int(b)-.5f));
            if(fabsf(dep-z*t.z)>rel*z*t.z)continue;
            float light=fabsf(tex(texid,a,b,j)-ref);
            if(light>.13f) continue;
            float3 X=world(s,a,b,dep);
            float3 r=mul(c.R,X.x-c.C[0],X.y-c.C[1],X.z-c.C[2]);
            if(r.z<=0)continue;
            float du=c.fx*r.x/r.z+c.cx-u,dv=c.fy*r.y/r.z+c.cy-v;
            float e=du*du+dv*dv;
            if(e>reproj*reproj)continue;
            count++; sum+=r.z; residual+=e+4*light;
        }
        float score=count-.45f*residual;
        if(count>=least && score>quality) { best=sum/count; quality=score; }
        if(count>=3)break;
    }
    dst[id]=best;
    if(best>0)provenance[id]=1;
}

// Optional planar completion. No recursive expansion. Only accept a
// well-conditioned local fit to existing depths near the hole. Mark
// inferred pixels separately, and keep them out of geometric fusion.
__global__ void fit_holes(const Cam* cameras,const float* src,float* d,
                          unsigned char* provenance,int w,int h) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,i=blockIdx.z;
    if(x>=w||y>=h)return;
    int id=(i*h+y)*w+x;
    d[id]=src[id];
    if(src[id]>0 || x>=cameras[i].w || y>=cameras[i].h)return;
    float xx=0,xy=0,yy=0,xq=0,yq=0,qq=0,sx=0,sy=0,sq=0;
    int count=0,near2=999;
    for(int a=-12;a<=12;a+=2)for(int b=-12;b<=12;b+=2){
        if((unsigned)(x+a)>=(unsigned)w||(unsigned)(y+b)>=(unsigned)h)continue;
        float z=src[id+b*w+a];
        if(z<=0)continue;
        float q=1/z;
        near2=min(near2,a*a+b*b); count++;
        sx+=a;sy+=b;sq+=q;xx+=a*a;xy+=a*b;yy+=b*b;
        xq+=a*q;yq+=b*q;qq+=q*q;
    }
    if(count<16||near2>100)return;
    float inv=1.f/count;
    xx-=sx*sx*inv;xy-=sx*sy*inv;yy-=sy*sy*inv;
    xq-=sx*sq*inv;yq-=sy*sq*inv;qq-=sq*sq*inv;
    float det=xx*yy-xy*xy;
    if(det<9.f*count*count)return;
    float du=(xq*yy-yq*xy)/det,dv=(yq*xx-xq*xy)/det;
    float q=(sq-sx*du-sy*dv)*inv;
    float error=(qq-xq*du-yq*dv)*inv;
    if(error>6.25e-6f*q*q || q<=0 || fabsf(q-sq*inv)>.028f*q)return;
    d[id]=1/q;
    provenance[id]=255;
}

struct Cell { U64 key,rank; };
struct Grid { float x,y,z,voxel; int mask; Cell* tab; unsigned* count; };
D void put(Grid g,float3 xyz,unsigned id,unsigned score) {
    int x=__float2int_rn((xyz.x-g.x)/g.voxel);
    int y=__float2int_rn((xyz.y-g.y)/g.voxel);
    int z=__float2int_rn((xyz.z-g.z)/g.voxel);
    if(x<=-1048576||y<=-1048576||z<=-1048576||x>=1048576||y>=1048576||z>=1048576) {
        atomicAdd(g.count+1,1); return;
    }
    U64 key=(U64(x+1048576)<<42)|(U64(y+1048576)<<21)|U64(z+1048576);
    unsigned hash=mix32(unsigned(key)^mix32(unsigned(key>>32)));
    for(int l=0;l<96;l++) {
        Cell* e=g.tab+((hash+l*((hash>>16)|1u))&g.mask);
        U64 prev=atomicCAS(&e->key,0ULL,key);
        if(!prev||prev==key) {
            atomicMax(&e->rank,(U64(score)<<32)|id);
            return;
        }
    }
    atomicAdd(g.count+1,1);
}
// Refit the local inverse-depth plane on validated samples. Reject steps
// across depth discontinuities. Fall back to the photometric normal.
__global__ void normals(const Cam* cams,const float4* p,const float* d,float* nrm,
                        const unsigned char* cnt,int w,int h,Grid grid){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,i=blockIdx.z;
    if(x>=w||y>=h)return;
    const Cam& c=cams[i]; int id=(i*h+y)*w+x,wh=w*h;
    float z=d[id],u=x+.5f,v=y+.5f;
    float* dst=nrm+3ull*i*wh+y*w+x;
    if(z<=0) { dst[0]=dst[wh]=dst[2*wh]=0; return; }
    float xx=0,xy=0,yy=0,xz=0,yz=0;
    float q=1/z;
    for(int a=-4;a<=4;a++) for(int b=-4;b<=4;b++){
        if((unsigned)(x+a)>=(unsigned)w||(unsigned)(y+b)>=(unsigned)h)continue;
        float dep=d[id+a+b*w];
        if(fabsf(dep-z)>.018f*z) continue;
        float dz=1/dep-q;
        xx+=a*a; xy+=a*b; yy+=b*b; xz+=a*dz; yz+=b*dz;
    }
    float det=xx*yy-xy*xy;
    float dx=det>16?(yy*xz-xy*yz)/det:p[id].y;
    float dy=det>16?(xx*yz-xy*xz)/det:p[id].z;
    float nx=-dx*c.fx,ny=-dy*c.fy,nz=-q+(u-c.cx)*dx+(v-c.cy)*dy;
    float m=rsqrtf(nx*nx+ny*ny+nz*nz);
    dst[0]=nx*m; dst[wh]=ny*m; dst[2*wh]=nz*m;
    if(cnt[id]==255)return;
    unsigned quality=cnt[id]*10000+unsigned(clip(p[id].w,0.f,1.f)*9000);
    put(grid,world(c,u,v,z),id,quality);
}
#pragma pack(push,1)
struct Point { float x,y,z,nx,ny,nz; unsigned char r,g,b; };
#pragma pack(pop)
static_assert(sizeof(Point)==27);
__global__ void emit(Grid grid,const Cam* cams,const unsigned char* color,const float* d,
                     const float* normals,int w,int h,Point* out,int capacity) {
    int a=blockIdx.x*blockDim.x+threadIdx.x;
    if(a>grid.mask || grid.tab[a].key==0)return;
    unsigned j=atomicAdd(grid.count,1);
    if(j>=unsigned(capacity))return;
    int id=int(grid.tab[a].rank & 0xffffffffu),wh=w*h,i=id/wh,x=id%w,y=(id%wh)/w;
    const Cam& c=cams[i];
    float3 pos=world(c,x+.5f,y+.5f,d[id]);
    const float* n=normals+3ull*i*wh+y*w+x;
    float3 N=tmul(c.R,make_float3(*n,n[wh],n[2*wh]));
    size_t k=3ull*id;
    out[j]=Point{pos.x,pos.y,pos.z,N.x,N.y,N.z,color[k+2],color[k+1],color[k]};
}

struct Context {
    std::vector<void*> ptrs;
    cudaArray_t arrays[3]={};
    Tex tex[3]={};
    template<class T> T* alloc(size_t n) {
        T* p; CK(cudaMalloc(&p,sizeof(T)*n));ptrs.push_back(p);return p;
    }
    template<class T> T* load(const T* h,size_t n) {
        auto p=alloc<T>(n);
        CK(cudaMemcpy(p,h,n*sizeof(T),cudaMemcpyHostToDevice)); return p;
    }
    void texture(int level,unsigned char* src,int w,int h,int n) {
        auto fmt=cudaCreateChannelDesc<unsigned char>();
        auto ext=make_cudaExtent(w,h,n);
        CK(cudaMalloc3DArray(&arrays[level],&fmt,ext,cudaArrayLayered));
        cudaMemcpy3DParms cp={};
        cp.srcPtr=make_cudaPitchedPtr(src,w,w,h);
        cp.dstArray=arrays[level];cp.extent=ext;cp.kind=cudaMemcpyDeviceToDevice;
        CK(cudaMemcpy3D(&cp));
        cudaResourceDesc res={}; res.resType=cudaResourceTypeArray; res.res.array.array=arrays[level];
        cudaTextureDesc desc={};
        desc.addressMode[0]=desc.addressMode[1]=cudaAddressModeClamp;
        desc.filterMode=cudaFilterModeLinear; desc.readMode=cudaReadModeNormalizedFloat;
        CK(cudaCreateTextureObject(&tex[level],&res,&desc,nullptr));
    }
    ~Context(){
        for(auto t:tex) if(t)cudaDestroyTextureObject(t);
        for(auto a:arrays) if(a)cudaFreeArray(a);
        for(auto p:ptrs)cudaFree(p);
    }
};
#include <chrono>
using Clock=std::chrono::steady_clock;
// Skip variable-length sparse tracks in native code while JPEG workers run.
// The table is little-endian. Unaligned loads go through memcpy.
#include <cstring>
extern "C" int parse_table(const unsigned char* ptr,size_t bytes,size_t total,
                           long long* ids,double* xyz) {
    size_t pos=8;
    for(size_t i=0;i<total;i++) {
        if(pos>bytes || bytes-pos<51) return -1;
        U64 count;
        std::memcpy(ids+i,ptr+pos,8);
        std::memcpy(xyz+i*3,ptr+pos+8,24);
        std::memcpy(&count,ptr+pos+43,8);
        pos+=51;
        if(count>(bytes-pos)/8) return -1;
        pos+=count*8;
    }
    return 0;
}

extern "C" int init_device(int device) {
    auto status=cudaSetDevice(device);
    if(status!=cudaSuccess) return int(status);
    return int(cudaFree(nullptr));
}

using Send = void (*)(int,int);
extern "C" int mvs(int device,int n,int w,int h,const unsigned char* bgr,const Cam* cams,
                   const float* seeds,const float* origin,float voxel,int slots,int views,
                   int quality,int min_views,int complete,float score,float rel,float reproj,float* depth,
                   float* normal,unsigned char* provenance,Point* cloud,int cap,double* times,char* err,Send send) {
    try {
        CK(cudaSetDevice(device));
        if(n<3||n>2048||w%4||h%4||1LL*w*h*n>1073741823LL)throw std::runtime_error("Invalid scene size");
        auto last=Clock::now();
        auto begin=last;
        auto lap=[&](int i) {
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            auto t=Clock::now();times[i]=std::chrono::duration<double>(t-last).count();last=t;
        };
        Context mem;
        int count=n*w*h;
        auto rgb=mem.load(bgr,size_t(count)*3);
        auto camera=mem.load(cams,n);
        auto seed=mem.load(seeds,count/16);
        auto a=mem.alloc<float4>(count),b=mem.alloc<float4>(count);
        auto g0=reinterpret_cast<unsigned char*>(a),g1=reinterpret_cast<unsigned char*>(b);
        gray<<<(count+255)/256,256>>>(reinterpret_cast<uchar3*>(rgb),g0,count);
        mem.texture(0,g0,w,h,n);
        down<<<(count/4+255)/256,256>>>(g0,g1,w/2,count/4);
        mem.texture(1,g1,w/2,h/2,n);
        down<<<(count/16+255)/256,256>>>(g1,g0,w/4,count/16);
        mem.texture(2,g0,w/4,h/4,n);
        lap(0);
        dim3 threads(16,8);
        for(int l=2;l>=0;l--){
            int s=1<<l, W=w/s,H=h/s;
            int rounds=(l==2?5:(l==1?3:2))+quality;
            dim3 blocks((W+15)/16,(H+7)/8,n);
            for(int iter=0;iter<rounds;iter++){
                int span=l==2?(iter==1?4:(iter==2?2:1)):1;
                solve<<<blocks,threads>>>(mem.tex[l],camera,seed,a,b,W,H,s,iter,span,views);
                std::swap(a,b);
            }
            lap(3-l);
        }
        // The spare plane buffer holds all four output channels.
        float* d=reinterpret_cast<float*>(b),*nm=d+count;
        auto support=mem.alloc<unsigned char>(count);
        dim3 blocks((w+15)/16,(h+7)/8,n);
        check<<<blocks,threads>>>(camera,a,d,support,w,h,score,rel,reproj,min_views);
        if(complete) {
            // Temporary scratch occupies the future normal buffer. Keep the
            // original depth maps frozen while the consistency sweep runs.
            int* guide=reinterpret_cast<int*>(nm+count);
            CK(cudaMemset(guide,0x7f,size_t(count)*sizeof(int)));
            scatter<<<blocks,threads>>>(camera,d,guide,w,h);
            rescue<<<blocks,threads>>>(mem.tex[0],camera,a,d,guide,nm,support,w,h,
                fminf(rel,.012f),fminf(reproj,1.1f),std::max(2,min_views));
            if(complete>=2) fit_holes<<<blocks,threads>>>(camera,nm,d,support,w,h);
            else CK(cudaMemcpy(d,nm,size_t(count)*sizeof(float),cudaMemcpyDeviceToDevice));
        }
        lap(4);
        Grid tab{origin[0],origin[1],origin[2],voxel,slots-1,mem.alloc<Cell>(slots),mem.alloc<unsigned>(2)};
        CK(cudaMemset(tab.tab,0,sizeof(Cell)*slots)); CK(cudaMemset(tab.count,0,8));
        normals<<<blocks,threads>>>(camera,a,d,nm,support,w,h,tab);
        auto cloud_dev=mem.alloc<Point>(cap);
        emit<<<(slots+255)/256,256>>>(tab,camera,rgb,d,nm,w,h,cloud_dev,cap);
        unsigned counts[2]; CK(cudaMemcpy(counts,tab.count,8,cudaMemcpyDeviceToHost));
        if(counts[1]||counts[0]>unsigned(cap)) throw std::runtime_error(
           "Voxel grid overflow. Increase --slots or --voxel-px. Lost samples: "+std::to_string(counts[1]));
        lap(5);
        times[7]=std::chrono::duration<double>(Clock::now()-begin).count();
        CK(cudaMemcpy(cloud,cloud_dev,sizeof(Point)*counts[0],cudaMemcpyDeviceToHost));
        if(send) send(-1,int(counts[0]));
        // Hand completed chunks to the output queue as soon as CPU memory
        // is safe to read. Each callback only schedules independent file writes.
        for(int i=0;i<n;i+=8) {
            int num=std::min(n-i,8);
            size_t start=size_t(i)*w*h, bytes=size_t(num)*w*h*sizeof(float);
            CK(cudaMemcpy(depth+start,d+start,bytes,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(normal+3*start,nm+3*start,3*bytes,cudaMemcpyDeviceToHost));
            if(send) send(i,num);
        }
        CK(cudaMemcpy(provenance,support,count,cudaMemcpyDeviceToHost));

        lap(6);
        return int(counts[0]);
    } catch(const std::exception& e) { snprintf(err,1024,"%s",e.what()); return -1; }
}
