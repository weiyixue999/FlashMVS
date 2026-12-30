#pragma once
using U8 = unsigned char;
using V3 = float3;
D V3 vec(float a,float b,float c){return make_float3(a,b,c);}
D V3 v3(float a){return vec(a,a,a);}
D V3 v3(float4 p){return vec(p.x,p.y,p.z);}
D V3 operator+(V3 a,V3 b){return vec(a.x+b.x,a.y+b.y,a.z+b.z);}
D V3 operator-(V3 a,V3 b){return vec(a.x-b.x,a.y-b.y,a.z-b.z);}
D V3 operator-(V3 a){return vec(-a.x,-a.y,-a.z);}
D V3 operator*(V3 a,float b){return vec(a.x*b,a.y*b,a.z*b);}
D V3 operator*(float a,V3 b){return b*a;}
D V3 operator*(V3 a,V3 b){return vec(a.x*b.x,a.y*b.y,a.z*b.z);}
D V3 operator/(V3 a,float b){return a*(1.f/b);}
D V3 &operator+=(V3 &a,V3 b){a=a+b;return a;}
D V3 &operator-=(V3 &a,V3 b){a=a-b;return a;}
D V3 &operator*=(V3 &a,float b){a=a*b;return a;}
D V3 clamp3(V3 a,float l,float h){return vec(clip(a.x,l,h),clip(a.y,l,h),clip(a.z,l,h));}
D float dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D V3 cross(V3 a,V3 b){return vec(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
D float sq(V3 a){return dot(a,a);}
D float len(V3 a){return sqrtf(sq(a));}
D V3 unit(V3 a){return a*rsqrtf(fmaxf(sq(a),1.e-20f));}
D V3 rot(const Cam &c,V3 a){return mul(c.R,a.x,a.y,a.z);}
D V3 center(const Cam &c){return vec(c.C[0],c.C[1],c.C[2]);}
D V3 at(const Cam &c,V3 a){return rot(c,a-center(c));}
D float sat(float x){return __saturatef(x);}
D U8 pack8(float x){return (U8)__float2int_rn(sat(x)*255);}
struct Photos {
    const U8* rgb;
    int w,h;
    D V3 fetch(int i,int x,int y)const{
        int n=w*h;
        const U8* p=rgb+3ull*i*n+max(0,min(y,h-1))*w+max(0,min(x,w-1));
        return vec(p[0],p[n],p[2*n])*(1.f/255);
    }
    D V3 read(int i,float u,float v)const{
        u-=.5f;v-=.5f;
        int x=__float2int_rd(u),y=__float2int_rd(v);
        float a=u-x,b=v-y;
        return (fetch(i,x,y)*(1-a)+fetch(i,x+1,y)*a)*(1-b)+
               (fetch(i,x,y+1)*(1-a)+fetch(i,x+1,y+1)*a)*b;
    }
};
struct Scene {
    Photos im;
    const Cam* cams;
    const float* z;
    const float* normals;
    const U8* support;
    int n,w,h;
    D V3 normal(int i,int p)const{
        const float* s=normals+3ull*i*w*h+p;
        return vec(s[0],s[w*h],s[2*w*h]);
    }
    D V3 pos(int i,int p,float d)const{
        return world(cams[i],p%w+.5f,p/w+.5f,d);
    }
    D V3 color(int i,float x,float y)const{
        return im.read(i,x*im.w/w,y*im.h/h);
    }
};
#define FINISH CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); return 0
#define FAILED catch(const std::exception& e){snprintf(err,1024,"%s",e.what());return -1;}
