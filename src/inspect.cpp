// Independent CPU z-buffer for inspecting an exported colored triangle mesh.
// Depth and attributes are interpolated perspective-correctly. Unknown pixels
// remain alpha=0 for coverage measurement, including in the evaluation views.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
struct Vertex2 {float x,y,q;};
extern "C" void inspect_mesh(int w,int h,const float* K,const float* R,const float* C,int nv,
        const float* xyz,const float* normal,const uint8_t* rgb,int nf,const int* tri,
        float* depth,float* normals,uint8_t* colors,const float* uv,int tw,int th,const uint8_t* texture){
    std::vector<Vertex2> pts(nv);
    for(int i=0;i<nv;++i){
        auto x=xyz+3*i;
        float a=x[0]-C[0],b=x[1]-C[1],c=x[2]-C[2];
        float z=a*R[6]+b*R[7]+c*R[8];
        if(!(z>1.e-5f)){pts[i]={0,0,0};continue;}
        pts[i]={K[0]*(a*R[0]+b*R[1]+c*R[2])/z+K[2]-.5f,
                K[1]*(a*R[3]+b*R[4]+c*R[5])/z+K[3]-.5f,1.f/z};
    }
    for(int i=0;i<nf;++i){
        auto f=tri+3*i;
        auto a=pts[f[0]],b=pts[f[1]],c=pts[f[2]];
        if(a.q*b.q*c.q==0)continue;
        float x0=std::max(0.f,std::min(a.x,std::min(b.x,c.x)));
        float y0=std::max(0.f,std::min(a.y,std::min(b.y,c.y)));
        float x1=std::min(float(w-1),std::max(a.x,std::max(b.x,c.x)));
        float y1=std::min(float(h-1),std::max(a.y,std::max(b.y,c.y)));
        if(x0>x1||y0>y1)continue;
        float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
        float det=bx*cy-by*cx;
        if(std::abs(det)<1.e-10f)continue;
        float inv=1.f/det;
        for(int y=int(std::ceil(y0));y<=int(y1);++y)for(int x=int(std::ceil(x0));x<=int(x1);++x){
            float dx=x-a.x,dy=y-a.y;
            float v=(dx*cy-dy*cx)*inv,t=(bx*dy-by*dx)*inv,u=1.f-v-t;
            if(u<-.00001f||v<-.00001f||t<-.00001f)continue;
            int p=y*w+x;
            u*=a.q;v*=b.q;t*=c.q;
            float z=1.f/(u+v+t);
            if(depth[p]>0&&depth[p]<=z)continue;
            depth[p]=z;
            int x0=0,y0=0,x1=0,y1=0;
            float fx=0,fy=0;
            if(uv){
                float tx=z*(u*uv[2*f[0]]+v*uv[2*f[1]]+t*uv[2*f[2]])*tw-.5f;
                float ty=z*(u*uv[2*f[0]+1]+v*uv[2*f[1]+1]+t*uv[2*f[2]+1])*th-.5f;
                tx=std::clamp(tx,0.f,float(tw-1));ty=std::clamp(ty,0.f,float(th-1));
                x0=int(tx);y0=int(ty);x1=std::min(tw-1,x0+1);y1=std::min(th-1,y0+1);
                fx=tx-x0;fy=ty-y0;
            }
            for(int k=0;k<3;++k){
                int ii=f[0]*3+k,jj=f[1]*3+k,kk=f[2]*3+k;
                normals[3*p+k]=z*(u*normal[ii]+v*normal[jj]+t*normal[kk]);
                if(uv){
                    float a=texture[3*(y0*tw+x0)+k]*(1-fx)+texture[3*(y0*tw+x1)+k]*fx;
                    float b=texture[3*(y1*tw+x0)+k]*(1-fx)+texture[3*(y1*tw+x1)+k]*fx;
                    colors[3*p+k]=std::clamp(int(a*(1-fy)+b*fy+.5f),0,255);
                }else{
                    colors[3*p+k]=std::clamp(int(z*(u*rgb[ii]+v*rgb[jj]+t*rgb[kk])+.5f),0,255);
                }
            }
        }
    }
}
