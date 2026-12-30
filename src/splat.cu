// Front-to-back differentiable splatting. The two projections share positions,
// tangent frames, material and learned opacity. Only the disk projection drops
// normal-axis extent and uses a projective (rather than affine) footprint.
#include <cub/device/device_radix_sort.cuh>
#include <vector>
#include <limits>
#include "gauss.cuh"
namespace gs {
constexpr int TW=8, TH=8;
struct Projected {
    float4 mu;     // center xy; perspective denominator slopes
    float4 conic;  // inverse covariance entries and opacity
    float4 col;    // RGB and axial depth
};
struct Grad {
    V3 c;
    float w;
    float dx,dy,alpha;
    V3 cov;
};
struct Target {
    int w,h,cols,rows;
    int view;
    Photos photos;
    const Cam* cam;
    float shiftx,shifty;
    float blur; int phase; const float* depth; float slack; float dssim; float min_grad;
    D Camera camera()const{return gs::view(*cam,w,h);}
};
struct Work {
    int cap;
    unsigned *keys,*ids,*num;
    unsigned *skeys,*sids;
    int2 *ranges;
    Projected *proj;
    Grad *grad;
};
D V3 screen(const Camera &c,V3 v,V3 tangent,float stdev){
    V3 a=c.rot(tangent)*stdev;
    float iz=1.f/v.z;
    return vec(c.fx*(a.x-a.z*v.x*iz)*iz,c.fy*(a.y-a.z*v.y*iz)*iz,a.z*iz);
}
D void accumulate(float* x,float* y,float* z,V3 d) {
    *x+=d.x*d.x;*y+=d.x*d.y;*z+=d.y*d.y;
}
template<bool Disk>
__global__ void project(Target t,const Gaussian* g,const SH* sh,int m,Work w,float radius){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m)return;
    Camera cam=t.camera();
    V3 d=v3(g[i].pos)-cam.c;
    V3 p=cam.rot(d);
    if(p.z<=.01f)return;
    float x=cam.fx*p.x/p.z+cam.cx-.5f-t.shiftx;
    float y=cam.fy*p.y/p.z+cam.cy-.5f-t.shifty;
    if(x<-128||y<-128||x>=t.w+128||y>=t.h+128)return;
    if(t.depth && x>0 && y>0 && x<t.w && y<t.h && g[i].rgb.w<.5f){
        const Cam& c=*t.cam;
        int j=int(y*c.h/t.h)*int(c.w)+int(x*c.w/t.w);
        float z=t.depth[size_t(t.view)*int(c.w)*int(c.h)+j];
        if(z>0.f && p.z>z*(1.f+t.slack)+2.5f*g[i].pos.w)return;
    }
    V3 n=v3(g[i].surf);
    V3 u=basis(n),v=cross(n,u);
    V3 scale=v3(g[i].axes);
    V3 a=screen(cam,p,u,scale.x),b=screen(cam,p,v,scale.y);
    float cxx=0,cxy=0,cyy=0,gx=0,gy=0;
    accumulate(&cxx,&cxy,&cyy,a); accumulate(&cxx,&cxy,&cyy,b);
    if constexpr(!Disk){
        V3 c=screen(cam,p,n,scale.z);
        accumulate(&cxx,&cxy,&cyy,c);
        cxx+=t.blur;cyy+=t.blur;
    }else{
        // For local disk coordinates u, delta = A*u / (1 + z^T*u).
        // Invert this projective transform per pixel, including grazing rays.
        float det=a.x*b.y-a.y*b.x;
        if(fabsf(det)>1.e-7f){
            gx=(a.z*b.y-b.z*a.y)/det;
            gy=(b.z*a.x-a.z*b.x)/det;
        }
        cxx+=.0001f;cyy+=.0001f;
    }
    float det=fmaxf(1.e-12f,cxx*cyy-cxy*cxy);
    float rx=clip(radius*sqrtf(cxx),1.8f,120.f);
    float ry=clip(radius*sqrtf(cyy),1.8f,120.f);
    if(x+rx<0||y+ry<0||x-rx>=t.w||y-ry>=t.h)return;
    int xmin=max(0,__float2int_ru(x-rx)/TW),xmax=min(t.cols-1,int(x+rx)/TW);
    int ymin=max(0,__float2int_ru(y-ry)/TH),ymax=min(t.rows-1,int(y+ry)/TH);
    int blocks=(xmax-xmin+1)*(ymax-ymin+1);
    if(blocks<=0)return;
    V3 rgb=read_rgb(g[i],sh,i,unit(d));
    w.proj[i]={make_float4(x,y,gx,gy),make_float4(cyy/det,-cxy/det,cxx/det,g[i].surf.w),f4(rgb,p.z)};
    unsigned offset=atomicAdd(w.num,blocks);
    if(offset+blocks>unsigned(w.cap))return;
    unsigned key=__half_as_ushort(__float2half(p.z));
    for(int yy=ymin;yy<=ymax;yy++)
        for(int xx=xmin;xx<=xmax;xx++){
            w.keys[offset]=((yy*t.cols+xx)<<16)|key;
            w.ids[offset++]=i;
        }
}
__global__ void boundaries(Work w,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int key=w.skeys[i]>>16;
    if(i==0||int(w.skeys[i-1]>>16)!=key)w.ranges[key].x=i;
    if(i==n-1||int(w.skeys[i+1]>>16)!=key)w.ranges[key].y=i+1;
}
struct Contribution {float a,sx,sy,qx,qy;};
template<bool Disk>
D Contribution splat(const Projected& u,float px,float py,float lowpass){
    auto m=u.mu,q=u.conic;
    float x=px-m.x,y=py-m.y;
    float sx=q.x*x+q.y*y,sy=q.y*x+q.z*y;
    float v=sx*x+sy*y;
    float kx=sx,ky=sy;
    if constexpr(Disk){
        float den=1.f-m.z*x-m.w*y;
        float l=(x*x+y*y)/lowpass;
        float r=1.f/fmaxf(.05f,den);
        if(den<=.05f||v*r*r>=l){
            v=l;sx=x/lowpass;sy=y/lowpass;kx=ky=0;
        }else{
            v*=r*r;
            sx=sx*r*r+v*r*m.z;sy=sy*r*r+v*r*m.w;
            kx*=r;ky*=r;
        }
    }
    float a=v<12.5f?fminf(.995f,q.w*__expf(-.5f*fmaxf(0.f,v))):0;
    return {a,sx,sy,kx,ky};
}
D float group_sum(unsigned mask,float x){
    #pragma unroll
    for(int d=8;d>0;d>>=1)x+=__shfl_xor_sync(mask,x,d,16);
    return x;
}
// Mean-negative SSIM gradient on the sixteen target samples of a sub-tile.
// Both statistics and loss are computed from the current step, no extra pass.
D float texture_loss(unsigned mask,float y,float x,float mass,float sample){
    float mx=group_sum(mask,x*sample)*mass;
    float my=group_sum(mask,y*sample)*mass;
    float a=x-mx,b=y-my;
    float den=group_sum(mask,(a*a+b*b)*sample)*mass+.0009f;
    float cs=(2.f*group_sum(mask,a*b*sample)*mass+.0009f)/den;
    float d=mx*mx+my*my+.0001f;
    float lum=(2.f*mx*my+.0001f)/d;
    return clip(.016f*(lum*(b-cs*a)/den+cs*(my-lum*mx)/d),-.22f,.22f);
}

// Half a warp per 8x8 tile. Coalesced preload of one chunk of splats per warp,
// followed by broadcasts from shared memory. The training mask can rotate
// through a sparse set of target pixels without downsampling the footprint.
template<bool Disk,bool Fit>
__global__ void shade(Target t,Work w,float4* frame){
    constexpr int ROW=16;
    __shared__ Projected pool[8*ROW];
    __shared__ int tags[8*ROW];
    unsigned mask=(threadIdx.x&16)?0xffff0000u:0x0000ffffu;
    int warp=threadIdx.x/ROW,lane=threadIdx.x%ROW;
    int tile=blockIdx.x*8+warp;
    if(tile>=t.cols*t.rows)return;
    Projected* data=pool+warp*ROW;
    int* ids=tags+warp*ROW;
    int2 range=w.ranges[tile];
    int phase=Fit?t.phase:0;
    int runs=phase>=3?1:(phase==0?4:2);
    int xx=(tile%t.cols)*TW;
    int yy=(tile/t.cols)*TH;
    float stop=Fit&&t.min_grad>0?.005f:.004f;
    for(int run=0;run<runs;run++){
        int x=xx+lane%8,y=yy+lane/8+run*2;
        if(phase>=1&&phase<=2)y=yy+(lane/8)*2+((phase-1+(lane%8))&1)+run*4;
        if(phase>=3){
            x=xx+2*(lane%4)+((phase-3)&1);
            y=yy+2*(lane/4)+((phase-3)>>1);
        }
        bool active=x<t.w&&y<t.h;
        float trans=active?1.f:0.f;
        V3 color=v3(0.f);
        int last=range.x;
        for(int base=range.x;base<range.y;base+=ROW){
            if(__all_sync(mask,trans<=stop))break;
            __syncwarp(mask);
            if(base+lane<range.y)data[lane]=w.proj[w.sids[base+lane]];
            __syncwarp(mask);
            int nr=min(ROW,range.y-base);
            #pragma unroll 4
            for(int k=0;k<nr;k++){
                auto p=data[k];
                float a=splat<Disk>(p,x,y,t.blur).a;
                if(a>=(Fit?.0078125f:1.f/255)&&trans>stop){
                    color+=v3(p.col)*(trans*a);
                    trans*=1.f-a;
                    last=base+k+1;
                }
            }
        }
        if(frame&&active)frame[y*t.w+x]=f4(color,1.f-trans);
        if constexpr(Fit){
            V3 target=t.photos.read(t.view,(x+.5f+t.shiftx)*t.photos.w/t.w,(y+.5f+t.shifty)*t.photos.h/t.h);
            V3 e=target-color;
            e=vec(e.x*rsqrtf(1.f+16.f*e.x*e.x),e.y*rsqrtf(1.f+16.f*e.y*e.y),e.z*rsqrtf(1.f+16.f*e.z*e.z));
            if(t.dssim>0){
                float mass=1.f/fmaxf(1,group_sum(mask,float(active)));
                V3 q=vec(texture_loss(mask,target.x,color.x,mass,active),
                         texture_loss(mask,target.y,color.y,mass,active),
                         texture_loss(mask,target.z,color.z,mass,active));
                e=e*(1.f-t.dssim)+q*t.dssim;
            }
            V3 remain=color;
            float T=1.f;
            int end=__reduce_max_sync(mask,last);
            for(int base=range.x;base<end;base+=ROW){
                __syncwarp(mask);
                if(base+lane<end){
                    int j=w.sids[base+lane];
                    data[lane]=w.proj[j]; ids[lane]=j;
                }
                __syncwarp(mask);
                int nr=min(ROW,end-base);
                #pragma unroll 2
                for(int k=0;k<nr;k++){
                    Projected p=data[k];
                    auto r=splat<Disk>(p,x,y,t.blur);
                    float a=r.a;
                    if(a<.0078125f||base+k>=last)continue;
                    V3 c=v3(p.col);
                    float weight=T*a;
                    float g=dot(e,c*T-remain)*(a/(1.f-a));
                    remain-=c*weight; T*=1.f-a;
                    // Keep the compositing recurrence intact. A small
                    // contribution can skip all ten scattered atomic writes.
                    if(weight<t.min_grad)continue;
                    Grad &m=w.grad[ids[k]];
                    atomicAdd(&m.c.x,e.x*weight);atomicAdd(&m.c.y,e.y*weight);atomicAdd(&m.c.z,e.z*weight);
                    atomicAdd(&m.w,weight);
                    atomicAdd(&m.dx,g*r.sx);atomicAdd(&m.dy,g*r.sy);
                    atomicAdd(&m.alpha,g);
                    atomicAdd(&m.cov.x,g*r.qx*r.qx);
                    atomicAdd(&m.cov.y,g*r.qx*r.qy);
                    atomicAdd(&m.cov.z,g*r.qy*r.qy);
                }
            }
        }
    }
}
D float contract(V3 a,V3 m){
    return m.x*a.x*a.x+2*m.y*a.x*a.y+m.z*a.y*a.y;
}
struct Rates {float color,opacity,scale,position,view;};
template<bool Disk>
__global__ void step(Target t,Gaussian* pts,SH* sh,int m,Work w,Rates r){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m)return;
    Grad g=w.grad[i];
    if(g.w<=.0001f)return;
    Gaussian a=pts[i];
    V3 d=v3(a.pos),n=v3(a.surf);
    auto cam=t.camera();
    V3 ray=d-cam.c;
    V3 p=cam.rot(ray);
    float inv=1.f/(g.w+(t.phase>=3?.12f:.2f));
    V3 change=g.c*inv;
    V3 color=clamp3(v3(a.rgb)+change*r.color,0.f,1.f);
    a.rgb=f4(color,a.rgb.w);
    if(sh){
        V3 v=viewdir(n,unit(ray))*r.view;
        SH &k=sh[i];
        k.r=clamp3(k.r+v*change.x,-.3f,.3f);
        k.g=clamp3(k.g+v*change.y,-.3f,.3f);
        k.b=clamp3(k.b+v*change.z,-.3f,.3f);
    }
    float alpha=clip(a.surf.w+r.opacity*inv*g.alpha,.015f,.97f);
    a.surf.w=alpha;
    V3 u=basis(n),v=cross(n,u);
    V3 A=screen(cam,p,u,a.axes.x),B=screen(cam,p,v,a.axes.y);
    float su=contract(A,g.cov),sv=contract(B,g.cov);
    float sa=0;
    if constexpr(!Disk)sa=contract(screen(cam,p,n,a.axes.z),g.cov);
    float h=a.pos.w;
    float scale=r.scale*inv;
    a.axes.x=clip(a.axes.x*__expf(clip(scale*su,-.16f,.16f)),.13f*h,2.3f*h);
    a.axes.y=clip(a.axes.y*__expf(clip(scale*sv,-.16f,.16f)),.13f*h,2.3f*h);
    if constexpr(!Disk)a.axes.z=clip(a.axes.z*__expf(clip(scale*sa,-.12f,.12f)),.04f*h,.72f*h);
    // Project screen-coordinate derivatives back to world length using a
    // diagonal step scaled by each sample's reference pixel footprint.
    float gx=g.dx*cam.fx/p.z,gy=g.dy*cam.fy/p.z;
    V3 flow=cam.inv(vec(gx,gy,-(gx*p.x+gy*p.y)/p.z));
    flow-=n*(.6f*dot(flow,n));
    float amp=r.position*inv*h*h;
    float safe=.13f*h/(1.e-10f+len(flow));
    d+=flow*fminf(amp,safe);
    a.pos=f4(d,h);
    pts[i]=a;
}
struct Workspace {
    unsigned char* base;
    size_t bytes,cursor=0;
    template<class T> T* get(size_t n) {
        auto off=cursor;
        cursor+=(n*sizeof(T)+255)&~size_t(255);
        if(cursor>bytes)throw std::runtime_error("Insufficient renderer workspace");
        return reinterpret_cast<T*>(base+off);
    }
};
int invoke(Gaussian* pts,SH* sh,int n,Photos im,const Cam* cams,const int* schedule,int iters,
           const float* lr,int capacity,void* storage,size_t bytes,float4* out,unsigned *stats,const float* depth,float tol,float min_grad){
    Workspace pool{(U8*)storage,bytes};
    auto ka=pool.get<unsigned>(capacity),kb=pool.get<unsigned>(capacity),ia=pool.get<unsigned>(capacity),ib=pool.get<unsigned>(capacity);
    auto num=pool.get<unsigned>(1);
    auto ranges=pool.get<int2>(65536);
    auto proj=pool.get<Projected>(n);
    auto grad=lr?pool.get<Grad>(n):nullptr;
    Work w{capacity,ka,ia,num,kb,ib,ranges,proj,grad};
    size_t sortsize=0;
    CK(cub::DeviceRadixSort::SortPairs(nullptr,sortsize,ka,kb,ia,ib,capacity));
    void* scratch=pool.get<char>(sortsize);
    unsigned high=0;
#ifdef PROFILE
    std::vector<cudaEvent_t> events(iters*5);
    for(auto &e:events)CK(cudaEventCreate(&e));
    #define LAP(j) CK(cudaEventRecord(events[it*5+j]))
#else
    #define LAP(j)
#endif
    for(int it=0;it<iters;++it){
        auto row=schedule+it*9;
        int j=row[0],width=row[1],height=row[2];
        bool disk=row[3];
        int nx=(width+TW-1)/TW,ny=(height+TH-1)/TH;
        if(nx*ny>65536)throw std::runtime_error("Image exceeds 65536 tiles");
        Target t{width,height,nx,ny,j,im,cams+j,row[4]/1000.f,row[5]/1000.f,row[6]/10000.f,row[7],depth,tol,row[8]/1000.f,min_grad};
        LAP(0);
        CK(cudaMemsetAsync(num,0,4));
        CK(cudaMemsetAsync(ranges,0,nx*ny*sizeof(int2)));
        float radius=lr?(min_grad>0?2.83f:2.9f):3.4f;
        if(disk)project<true><<<(n+255)/256,256>>>(t,pts,sh,n,w,radius);
        else project<false><<<(n+255)/256,256>>>(t,pts,sh,n,w,radius);
        LAP(1);
        unsigned m;
        CK(cudaMemcpy(&m,num,4,cudaMemcpyDeviceToHost));
        if(m>unsigned(capacity))throw std::runtime_error("Increase bin capacity, need "+std::to_string(m));
        high=std::max(high,m);
        if(m){
            size_t sz=sortsize;
            CK(cub::DeviceRadixSort::SortPairs(scratch,sz,ka,kb,ia,ib,int(m)));
            boundaries<<<(m+255)/256,256>>>(w,m);
        }
        LAP(2);
        if(lr){
            CK(cudaMemsetAsync(grad,0,n*sizeof(Grad)));
            auto l=lr+it*5;
            Rates r{l[0],l[1],l[2],l[3],l[4]};
            if(disk){
                shade<true,true><<<(nx*ny+7)/8,128>>>(t,w,nullptr);
                LAP(3);
                step<true><<<(n+255)/256,256>>>(t,pts,sh,n,w,r);
            }else{
                shade<false,true><<<(nx*ny+7)/8,128>>>(t,w,nullptr);
                LAP(3);
                step<false><<<(n+255)/256,256>>>(t,pts,sh,n,w,r);
            }
        }else{
            auto frame=out+size_t(it)*width*height;
            if(disk)shade<true,false><<<(nx*ny+7)/8,128>>>(t,w,frame);
            else shade<false,false><<<(nx*ny+7)/8,128>>>(t,w,frame);
        }
        LAP(4);
    }
#ifdef PROFILE
    CK(cudaDeviceSynchronize());
    if(lr){
        for(int t=0;t<4;t++){
            float sum=0;
            for(int it=0;it<iters;it++){
                float dt=0;
                CK(cudaEventElapsedTime(&dt,events[5*it+t],events[5*it+t+1]));
                sum+=dt;
            }
            printf("stage %d: %.3fms ",t,sum/iters);
        }
        puts("");
    }
    for(auto e:events)CK(cudaEventDestroy(e));
#endif
    stats[0]=high;
    stats[1]=unsigned(pool.cursor>>20);
    return 0;
}
}
extern "C" int splat_fit(gs::Gaussian* pts,gs::SH* sh,int n,const U8* rgb,int W,int H,const Cam* cams,
    const int* steps,int nsteps,const float* lr,int bins,void* scratch,size_t bytes,float4* out,unsigned* stat,const float* depth,float tol,float min_grad,char* err) {
    try{
        gs::invoke(pts,sh,n,{rgb,W,H},cams,steps,nsteps,lr,bins,scratch,bytes,out,stat,depth,tol,min_grad);
        FINISH;
    } FAILED
}
