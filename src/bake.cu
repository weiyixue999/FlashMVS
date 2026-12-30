// Multi-view UV baking. Visibility and depth tests reuse the original MVS
// output. The target atlas contains sRGB at capture time, including shadows.
#include "common.cuh"
#include "vectors.cuh"
namespace bake {
struct Surface {
    int width;
    const V3 *pos,*norm;
    const uchar3* fallback;
    const float2* uv;
    const int3* tri;
};
struct Bary {
    float2 a,b,c;
    float det;
    D void setup(Surface s,int3 f){
        a=s.uv[f.x];b=s.uv[f.y];c=s.uv[f.z];
        b.x-=a.x;b.y-=a.y;c.x-=a.x;c.y-=a.y;
        det=b.x*c.y-b.y*c.x;
    }
    D V3 weights(float x,float y)const{
        float dx=x-a.x,dy=y-a.y;
        float v=(dx*c.y-dy*c.x)/det,w=(dy*b.x-dx*b.y)/det;
        return vec(1.f-v-w,v,w);
    }
    D V3 bounded(V3 w)const{
        w=clamp3(w,0,1);
        return w/fmaxf(1.e-12f,w.x+w.y+w.z);
    }
};
__global__ void raster(Surface s,U64* index){
    int i=blockIdx.x;
    int3 f=s.tri[i];
    Bary b; b.setup(s,f);
    if(fabsf(b.det)<1.e-11f)return;
    int w=s.width;
    int l=max(0,int(b.a.x+fminf(0,fminf(b.b.x,b.c.x)))-1);
    int r=min(w-1,int(b.a.x+fmaxf(0,fmaxf(b.b.x,b.c.x)))+1);
    int d=max(0,int(b.a.y+fminf(0,fminf(b.b.y,b.c.y)))-1);
    int t=min(w-1,int(b.a.y+fmaxf(0,fmaxf(b.b.y,b.c.y)))+1);
    int W=r-l+1;
    for(int j=threadIdx.x;j<W*(t-d+1);j+=blockDim.x){
        int x=l+j%W,y=d+j/W;
        V3 u=b.weights(x+.5f,y+.5f);
        V3 q=b.bounded(u);
        float ex=b.a.x+b.b.x*q.y+b.c.x*q.z-x-.5f;
        float ey=b.a.y+b.b.y*q.y+b.c.y*q.z-y-.5f;
        float loss=ex*ex+ey*ey;
        if(loss<1.6f){
            U64 key=U64(__float_as_uint(loss))<<32|unsigned(i);
            atomicMin(&index[y*w+x],key);
        }
    }
}
D V3 asrgb(uchar3 p){return vec(p.x,p.y,p.z)*(1.f/255);}
// The live exporter first finds candidate cameras at face centroids. Interleaved
// bins keep views from neighboring positions in an ordered photo sequence.
constexpr int CANDIDATES=16;
__global__ void choose(Scene v,Surface s,int nf,short* result){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int face=k/CANDIDATES,lane=k%CANDIDATES;
    if(face>=nf)return;
    int3 f=s.tri[face];
    V3 p=(s.pos[f.x]+s.pos[f.y]+s.pos[f.z])*(1.f/3);
    V3 n=unit(s.norm[f.x]+s.norm[f.y]+s.norm[f.z]);
    float peak=0.f;
    short best=-1;
    for(int i=lane;i<v.n;i+=CANDIDATES){
        const Cam& c=v.cams[i];
        V3 d=at(c,p);
        if(!(d.z>0))continue;
        float u=c.fx*d.x/d.z+c.cx,t=c.fy*d.y/d.z+c.cy;
        if(u<=0||t<=0||u>=v.w||t>=v.h)continue;
        int j=(i*v.h+int(t))*v.w+int(u);
        float rel=v.z[j]/d.z-1.f;
        float facing=sat(dot(n,unit(center(c)-p)));
        float w=(.08f+facing*facing)*(.3f+.7f*sat(v.support[j]*.15f))/
                (d.z*d.z*(1.f+rel*rel*31000.f));
        if(w>peak){peak=w;best=i;}
    }
    result[k]=best;
}
D float linear(float a){return a<=.04045f?a/12.92f:powf((a+.055f)/1.055f,2.4f);}
D float srgb(float a){return a<=.0031308f?12.92f*a:1.055f*powf(a,1.f/2.4f)-.055f;}
__global__ void paint(Scene v,Surface s,const U64 *index,uchar4* out,float softness,float width,
                      const float2* material,uchar4* albedo,uchar4* mr,const short* shortlist){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=s.width*s.width)return;
    if(index[id]==~0ULL){
        out[id]=make_uchar4(0,0,0,0);
        if(material){albedo[id]=out[id];mr[id]=out[id];}
        return;
    }
    int3 f=s.tri[unsigned(index[id])];
    Bary b;b.setup(s,f);
    V3 q=b.bounded(b.weights(id%s.width+.5f,id/s.width+.5f));
    V3 p=s.pos[f.x]*q.x+s.pos[f.y]*q.y+s.pos[f.z]*q.z;
    V3 n=unit(s.norm[f.x]*q.x+s.norm[f.y]*q.y+s.norm[f.z]*q.z);
    V3 fallback=asrgb(s.fallback[f.x])*q.x+asrgb(s.fallback[f.y])*q.y+asrgb(s.fallback[f.z])*q.z;
    V3 avg=v3(0.f),sharp=v3(0.f),best=v3(0.f);
    float sum=0,hi=0,peak=0,second=0;
    const V3 y=vec(.2126f,.7152f,.0722f);
    int used=0;
    int limit=shortlist?CANDIDATES:v.n;
    for(int pass=0;pass<limit;pass++){
        int i=shortlist?int(shortlist[unsigned(index[id])*CANDIDATES+pass]):pass;
        if(i<0)continue;
        auto& c=v.cams[i];V3 d=at(c,p);
        if(d.z<=0.f)continue;
        float u=c.fx*d.x/d.z+c.cx,t=c.fy*d.y/d.z+c.cy;
        if(u<=.5f||u>=v.w-.5f||t<=.5f||t>=v.h-.5f)continue;
        int k=i*v.w*v.h+int(t)*v.w+int(u);
        float z=v.z[k];
        int conf=v.support[k];
        if(z<=0||conf==255)continue;
        float rel=(z-d.z)/d.z;
        if(fabsf(rel)>width)continue;
        V3 ray=center(c)-p;
        float front=dot(n,ray)/len(ray);
        if(front<-.08f)continue;
        float edge=fminf(fminf(u,v.w-u),fminf(t,v.h-t));
        float w=clip(edge/18.f,.04f,1.f)*(.3f+.7f*sat(.15f*conf));
        w*=(.04f+fmaxf(0.f,front)*front)/(d.z*d.z*(1.f+rel*rel*70000.f));
        if(w<.005f*peak)continue;
        V3 color=v.color(i,u,t);
        float lum=dot(y,color);
        second+=lum*lum*w;
        if(w>peak){best=color;peak=w;}
        float ws=w*w;
        avg+=color*w;sum+=w;
        sharp+=color*ws;hi+=ws;
        used++;
    }
    V3 col=fallback;
    if(used>0&&sum>0){
        V3 smooth=avg/sum;
        V3 detail=sharp/fmaxf(hi,1.e-20f);
        col=smooth*softness+(1.f-softness)*(.82f*detail+.18f*best);
    }
    out[id]=make_uchar4(pack8(col.x),pack8(col.y),pack8(col.z),used?255:128);
    if(material){
        float2 a=material[f.x],b=material[f.y],c=material[f.z];
        float gain=a.x*q.x+b.x*q.y+c.x*q.z;
        float roughness=a.y*q.x+b.y*q.y+c.y*q.z;
        float variance=0.f;
        if(sum>0&&used>=3){
            V3 mean=avg/sum;
            float l=dot(mean,y);
            variance=sqrtf(fmaxf(0,second/sum-l*l));
            // Suppress positive, view-dependent excursions. This is a
            // conservative diffuse proxy, not a measured BRDF.
            float pull=fminf(.08f,.33f*variance+.6f*fmaxf(dot(y,col)-l,0));
            col=clamp3(.82f*col+.18f*mean-v3(fminf(.20f*l,pull)),0.f,1.f);
        }
        V3 diffuse=vec(linear(col.x),linear(col.y),linear(col.z))*gain;
        albedo[id]=make_uchar4(pack8(srgb(diffuse.x)),pack8(srgb(diffuse.y)),pack8(srgb(diffuse.z)),255);
        float r=clip(roughness-.47f*fminf(variance,.16f),.37f,.96f);
        mr[id]=make_uchar4(255,pack8(r),0,255);
    }
}
// Extend the edge colors into the chart gutters before quantization.
__global__ void pad(int w,const uchar4* in,uchar4* dst){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=w*w)return;
    if(in[p].w){dst[p]=in[p];return;}
    int x=p%w,y=p/w;
    V3 c=v3(0.f);float mass=0;
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++){
        if((unsigned)(x+a)>=unsigned(w)||(unsigned)(y+b)>=unsigned(w))continue;
        auto k=in[p+a+b*w];
        if(k.w){
            float t=a*b?.7f:1.f;
            c+=vec(k.x,k.y,k.z)*t;mass+=t;
        }
    }
    if(mass==0){dst[p]=make_uchar4(0,0,0,0);return;}
    c*=1.f/mass;
    dst[p]=make_uchar4(c.x+.5f,c.y+.5f,c.z+.5f,1);
}
}
extern "C" int atlas(int n,int w,int h,int W,int H,const U8* rgb,const Cam* cams,const float* z,
        const U8* support,int size,const V3* x,const V3* normal,const uchar3* fallback,
        const float2* uv,const int3* tri,int nf,U64* index,uchar4* pixels,uchar4* buf,
        float softness,float tol,const float2* mat,uchar4* albedo,uchar4* mr,short* shortlist,char* err){
    try{
        bake::Surface dst{size,x,normal,fallback,uv,tri};
        int count=size*size;
        CK(cudaMemset(index,255,size_t(count)*8));
        bake::raster<<<nf,64>>>(dst,index);
        Scene scene{{rgb,W,H},cams,z,nullptr,support,n,w,h};
        if(shortlist)bake::choose<<<(nf*bake::CANDIDATES+127)/128,128>>>(scene,dst,nf,shortlist);
        bake::paint<<<(count+127)/128,128>>>(scene,dst,index,pixels,softness,tol,mat,albedo,mr,shortlist);
        for(auto map:{pixels,albedo,mr})if(map)
            for(int i=0;i<(shortlist?3:5);i++){
                bake::pad<<<(count+255)/256,256>>>(size,map,buf);
                bake::pad<<<(count+255)/256,256>>>(size,buf,map);
            }
        FINISH;
    } FAILED
}

// Optional photographic backdrop. Rasterize coverage from the actual UV mesh
// and collect only camera rays which missed it. Never feed the result back
// into the depth, point cloud, GS fitting, or mesh quality measurements.
namespace surround {
D V3 project(const Cam& c,V3 x){
    V3 p=at(c,x);
    return vec(c.fx*p.x/p.z+c.cx-.5f,c.fy*p.y/p.z+c.cy-.5f,p.z);
}
__global__ void cover(int n,const int3* tri,const V3* xyz,const Cam* cams,int w,int h,unsigned* mask){
    int i=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y;
    if(i>=n)return;
    auto t=tri[i]; auto &c=cams[k];
    V3 a=project(c,xyz[t.x]),b=project(c,xyz[t.y]),d=project(c,xyz[t.z]);
    if(a.z<=.02f||b.z<=.02f||d.z<=.02f)return;
    int x0=max(0,__float2int_ru(fminf(a.x,fminf(b.x,d.x))));
    int y0=max(0,__float2int_ru(fminf(a.y,fminf(b.y,d.y))));
    int x1=min(w-1,__float2int_rd(fmaxf(a.x,fmaxf(b.x,d.x))));
    int y1=min(h-1,__float2int_rd(fmaxf(a.y,fmaxf(b.y,d.y))));
    if(x0>x1||y0>y1)return;
    b-=a;d-=a;
    float det=b.x*d.y-b.y*d.x;
    if(fabsf(det)<1.e-10f)return;
    b=b/det;d=d/det;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        float u=(x-a.x)*d.y-(y-a.y)*d.x,v=b.x*(y-a.y)-b.y*(x-a.x);
        if(u>=-.00001f&&v>=-.00001f&&u+v<=1.00001f){
            int j=(k*h+y)*w+x;
            atomicOr(mask+(j>>5),1u<<(j&31));
        }
    }
}
__global__ void collect(int w,int h,const Cam* cams,Photos photos,const unsigned* mask,
                        float radius,float low,float high,int tw,int th,float4* sum,float4* ground){
    int p=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y,j=k*w*h+p;
    if(p>=w*h||(mask[j>>5]&(1u<<(j&31))))return;
    float u=p%w+.5f,v=p/w+.5f;
    auto &c=cams[k];
    V3 ray=tmul(c.R,vec((u-c.cx)/c.fx,(v-c.cy)/c.fy,1.f)),a=center(c);
    float q=ray.x*ray.x+ray.z*ray.z,b=a.x*ray.x+a.z*ray.z,d=a.x*a.x+a.z*a.z-radius*radius;
    if(q<.0001f||d>=0.f)return;
    float t=(sqrtf(b*b-q*d)-b)/q;
    V3 point=a+t*ray;
    V3 rgb=photos.read(k,u*photos.w/w,v*photos.h/h);
    float4* s;
    if(point.y<low){
        if(ray.y>=0||a.y<=low)return;
        point=a+((low-a.y)/ray.y)*ray;
        int x=min(th-1,max(0,int((.5f+.5f*point.x/radius)*th)));
        int y=min(th-1,max(0,int((.5f-.5f*point.z/radius)*th)));
        s=ground+y*th+x;
    }else{
        float ty=(high-point.y)/(high-low);
        if(!(ty>=0&&ty<1))return;
        float tx=atan2f(point.x,point.z)*.1591549430918953f+.5f;
        int x=min(tw-1,max(0,int(tx*tw))),y=min(th-1,int(ty*th));
        s=sum+y*tw+x;
    }
    atomicAdd(&s->x,rgb.x);atomicAdd(&s->y,rgb.y);atomicAdd(&s->z,rgb.z);atomicAdd(&s->w,1.f);
}
}
extern "C" int missed_rays(int n,int w,int h,const Cam* cams,int W,int H,const U8* rgb,
            int nf,const int3* f,const V3* x,unsigned* mask,float radius,float low,float high,
            int tw,int th,float4* sum,float4* ground,char* err){
    try{
        surround::cover<<<dim3((nf+127)/128,n),128>>>(nf,f,x,cams,w,h,mask);
        surround::collect<<<dim3((w*h+255)/256,n),256>>>(w,h,cams,{rgb,W,H},mask,radius,low,high,tw,th,sum,ground);
        FINISH;
    }FAILED
}
