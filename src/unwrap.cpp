// Local tangent charts for scanned triangle soups. No dependency on a mesh library.
// Positive local orientation alone does not prevent a chart from folding across
// an open boundary, so also check planar intersections before sharing texels.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using std::vector;
using std::min;
using std::max;
struct P {
    float x,y,z;
    P operator+(P a)const{return {x+a.x,y+a.y,z+a.z};}
    P operator-(P a)const{return {x-a.x,y-a.y,z-a.z};}
    P operator*(float k)const{return {x*k,y*k,z*k};}
    float dot(P a)const{return x*a.x+y*a.y+z*a.z;}
    P cross(P a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
    float len()const{return std::sqrt(this->dot(*this));}
};
struct XY {
    float x,y;
    XY operator-(XY p)const{return {x-p.x,y-p.y};}
    float cross(XY p)const{return x*p.y-y*p.x;}
};
using Face=std::array<int,3>;
struct Projected {
    XY uv[3];
    float x0,x1,y0,y1;
    int id;
    void bounds(){
        x0=min(uv[0].x,min(uv[1].x,uv[2].x));x1=max(uv[0].x,max(uv[1].x,uv[2].x));
        y0=min(uv[0].y,min(uv[1].y,uv[2].y));y1=max(uv[0].y,max(uv[1].y,uv[2].y));
    }
};
// Separating axes of two counterclockwise triangles. Allow a shared edge.
bool separated(const Projected& a,const Projected& b){
    for(int j=0;j<3;j++){
        XY o=a.uv[j],v=a.uv[(j+1)%3]-o;
        float e=v.cross(a.uv[(j+2)%3]-o)*1e-6f;
        if(v.cross(b.uv[0]-o)<=e && v.cross(b.uv[1]-o)<=e && v.cross(b.uv[2]-o)<=e)return true;
    }
    return false;
}

struct Chart {
    int first,last;
    float dx,dy,ox,oy;
    int px,py;
    bool rotate;
};
struct Layout {
    vector<Chart> charts;
    int count=0,verts=0;
    const Face* f;
    const P* x;
    int* map;
    Face* faces;
    XY* uv;
    vector<int> used;
    vector<int> local;
    vector<int> strip;
    vector<Projected> proj;
    Layout(int n,const P* x,const Face* f, int* map,Face* faces,XY* uv):
      f(f),x(x),map(map),faces(faces),uv(uv),used(n,-1),local(n){}

    void emit(int n,float scale){
        if(!n)return;
        int cid=int(charts.size()),first=verts;
        float x0=proj[0].x0,y0=proj[0].y0,x1=proj[0].x1,y1=proj[0].y1;
        for(int i=0;i<n;i++){
            auto& p=proj[i];
            x0=min(x0,p.x0);x1=max(x1,p.x1);
            y0=min(y0,p.y0);y1=max(y1,p.y1);
            for(int j=0;j<3;j++){
                int v=f[p.id][j];
                if(used[v]!=cid){
                    used[v]=cid;local[v]=verts;map[verts]=v;
                    uv[verts++]={p.uv[j].x*scale,p.uv[j].y*scale};
                }
                faces[p.id][j]=local[v];
            }
            count++;
        }
        float w=(x1-x0)*scale,h=(y1-y0)*scale;
        bool rotate=w<h;
        charts.push_back({first,verts,max(w,h),min(w,h),x0*scale,y0*scale,0,0,rotate});
    }
    void add(const vector<int>& comp,P axis,float scale){
        P c=x[f[comp[0]][0]];
        P u=(x[f[comp[0]][1]]-c);
        // Start with a well-conditioned tangent. For larger patches select the
        // least-area of eight bounding frames to save space in the texture.
        u=u-axis*axis.dot(u);
        float ul=u.len();
        if(ul<1.e-15f)throw std::runtime_error("degenerate edge");
        u=u*(1.f/ul);
        P v=axis.cross(u);
        if(comp.size()>=4){
            float best=std::numeric_limits<float>::max(); P bu=u,bv=v;
            for(int k=0;k<8;k++){
                float a=k*0.19634954085f,cs=std::cos(a),sn=std::sin(a);
                P p=u*cs+v*sn,q=v*cs-u*sn;
                float l=0,r=0,b=0,t=0;
                for(int i:comp)for(int j:f[i]){
                    P d=x[j]-c;
                    float s=d.dot(p),z=d.dot(q);
                    l=min(l,s);r=max(r,s);b=min(b,z);t=max(t,z);
                }
                float area=(r-l)*(t-b);
                if(area<best){bu=p;bv=q;best=area;}
            }
            u=bu;v=bv;
        }
        int n=int(comp.size());
        proj.resize(n);
        for(int i=0;i<n;++i){
            auto& a=proj[i];
            a.id=comp[i];
            for(int j=0;j<3;++j){
                P d=x[f[a.id][j]]-c;
                a.uv[j]={d.dot(u),d.dot(v)};
            }
            a.bounds();
        }
        if(n<2){emit(n,scale);return;}
        std::sort(proj.begin(),proj.end(),[](const Projected& a,const Projected& b){return a.x0<b.x0;});
        // Sweep in X. If a strip overlaps, reserve it for another rectangle.
        while(n){
            int total=0;
            strip.clear();
            for(int i=0;i<n;i++){
                auto& a=proj[i];int len=0;
                bool ok=true;
                for(int k:strip){
                    auto& b=proj[k];
                    if(b.x1<=a.x0)continue;
                    strip[len++]=k;
                    if(ok&&b.y0<a.y1&&a.y0<b.y1&&!separated(a,b)&&!separated(b,a))ok=false;
                }
                strip.resize(len);
                if(ok){
                    if(total!=i)std::swap(a,proj[total]);
                    strip.push_back(total++);
                }
            }
            emit(total,scale);
            n-=total;
            if(n){
                std::move(proj.begin()+total,proj.begin()+total+n,proj.begin());
                std::sort(proj.begin(),proj.begin()+n,[](const Projected& a,const Projected& b){return a.x0<b.x0;});
            }
        }
    }

    bool pack(int res,int gutter,float scale,const vector<int>& order){
        // Shelves are sorted by descending height. A prefix-maximum tree of
        // remaining widths yields first-fit placement without searching pixels.
        int base=1;
        while(base<int(order.size()))base*=2;
        vector<int> free(2*base,0),top;
        int height=0;
        for(int id:order){
            Chart& c=charts[id];
            int w=max(1,int(std::ceil(c.dx*scale)))+2*gutter;
            int h=max(1,int(std::ceil(c.dy*scale)))+2*gutter;
            if(w>res||h>res)return false;
            int row=1;
            if(free[1]<w){
                if(height+h>res)return false;
                row=base+int(top.size());
                free[row]=res;
                top.push_back(height);
                height+=h;
            }else{
                while(row<base)row=2*row+(free[2*row]<w);
            }
            c.px=res-free[row]+gutter;c.py=top[row-base]+gutter;
            free[row]-=w;
            while(row>1){
                row/=2;
                free[row]=max(free[2*row],free[2*row+1]);
            }
        }
        return true;
    }

    float finish(int res,int gutter){
        vector<int> order(charts.size());
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return charts[a].dy>charts[b].dy;});
        double area=0;
        float md=0;
        for(auto& c:charts){area+=double(c.dx)*c.dy;md=max(md,c.dx);}
        if(!(area>0))throw std::runtime_error("empty chart area");
        float low=0,high=min(res/std::sqrt(float(area)),res/md);
        for(int k=0;k<11;k++){
            float t=(low+high)*.5f;
            if(pack(res,gutter,t,order))low=t;else high=t;
        }
        if(!(low>0&&pack(res,gutter,low,order)))throw std::runtime_error("too many islands for texture, enlarge --atlas or reduce the triangle count");
        for(auto& c:charts)for(int j=c.first;j<c.last;++j){
            float u=uv[j].x-c.ox,v=uv[j].y-c.oy;
            if(c.rotate){float t=u;u=v;v=c.dy-t;}
            uv[j]={(c.px+u*low)/res,(c.py+v*low)/res};
        }
        return low;
    }
};
}

extern "C" int tangent_atlas(const P* x,int nv,const Face* tri,int nf,const float* weights,
        int res,int gutter,int budget,float cosine,int* mapping, Face* indices,XY* uv,
        int* chart_count,float* density,char* error){
    try{
        if(nv<3||nf<1||budget<1||res<32||gutter<1||!(cosine>0&&cosine<1))
            throw std::runtime_error("invalid chart settings");
        vector<int> head(nv,-1),next(3*nf),adj(3*nf,-1);
        vector<P> axis(nf);
        vector<float> area(nf);
        float average=0;
        for(int i=0;i<nf;i++){
            Face f=tri[i];
            for(int j=0;j<3;j++){
                int a=f[j];
                if(a<0||a>=nv)throw std::runtime_error("mesh index out of range");
                next[i*3+j]=head[a];
                head[a]=i*3+j;
            }
            P n=(x[f[1]]-x[f[0]]).cross(x[f[2]]-x[f[0]]);
            area[i]=n.len();
            if(!(area[i]>1.e-18f))throw std::runtime_error("degenerate face");
            axis[i]=n*(1.f/area[i]);
            average+=area[i];
        }
        for(int i=0;i<nf;i++){
            Face f=tri[i];
            for(int j=0;j<3;j++){
                int src=i*3+j;
                if(adj[src]>=0)continue;
                int a=f[j],b=f[(j+1)%3];
                for(int dst=head[b];dst>=0;dst=next[dst]){
                    if(tri[dst/3][(dst%3+1)%3]==a&&adj[dst]<0){
                        adj[src]=dst/3;
                        adj[dst]=i;break;
                    }
                }
            }
        }
        // Larger triangles are usually reliable anchors in a simplified scan,
        // unless they have extreme area relative to connected neighbors.
        std::array<vector<int>,32> buckets;
        float normalization=nf/average;
        for(int i=0;i<nf;i++){
            int k=int(std::log2(max(area[i]*normalization,1.e-18f)))+16;
            buckets[min(31,max(k,0))].push_back(i);
        }
        vector<unsigned char> seen(nf,0);
        vector<int> cluster;
        Layout m(nv,x,tri,mapping,indices,uv);
        for(int k=31;k>=0;k--)for(int root:buckets[k]){
            if(seen[root])continue;
            P n=axis[root];
            float weight=weights[root];
            seen[root]=1;
            cluster.clear();
            cluster.push_back(root);
            for(int j=0;j<int(cluster.size())&&int(cluster.size())<budget;j++){
                int p=cluster[j];
                for(int d=0;d<3;d++){
                    int q=adj[p*3+d];
                    if(q<0||seen[q]||axis[q].dot(n)<cosine||axis[q].dot(axis[p])<.18f)continue;
                    if(weights[q]<weight*.56f||weights[q]>weight*1.79f)continue;
                    seen[q]=1;cluster.push_back(q);
                }
            }
            m.add(cluster,n,weight);
        }
        if(m.count!=nf)throw std::runtime_error("chart coverage mismatch");
        *density=m.finish(res,gutter);
        *chart_count=int(m.charts.size());
        return m.verts;
    }catch(const std::exception& e){
        std::snprintf(error,1024,"%s",e.what());
        return -1;
    }
}

// Compact, deduplicate and filter disconnected components in linear storage.
// Original vertex IDs are returned for cached attributes such as sky transfer.
namespace {
struct Sets {
    vector<int> next;
    explicit Sets(int n):next(n,-1){}
    int root(int i){
        while(next[i]>=0){
            int j=next[i];
            if(next[j]>=0)next[i]=next[j];
            i=j;
        }
        return i;
    }
    void merge(int a,int b){
        a=root(a);b=root(b);
        if(a==b)return;
        if(next[a]>next[b])std::swap(a,b);
        next[a]+=next[b];next[b]=a;
    }
};
Face ordered(Face f){
    if(f[0]>f[1])std::swap(f[0],f[1]);
    if(f[1]>f[2])std::swap(f[1],f[2]);
    if(f[0]>f[1])std::swap(f[0],f[1]);
    return f;
}
}
extern "C" int clean_soup(const P* x,int nv,const Face* f,int nf,int minimum,
                           int* ids,Face* out,int* count,char* err){
    try{
        Sets sets(nv);
        size_t capacity=1;
        while(capacity<size_t(nf)*2)capacity*=2;
        vector<int> slots(capacity,-1);
        int m=0;
        for(int i=0;i<nf;i++){
            Face v=f[i];
            auto key=ordered(v);
            if(key[0]<0||key[2]>=nv)throw std::runtime_error("invalid vertex index");
            P p=x[v[0]],q=x[v[1]],r=x[v[2]];
            P n=(q-p).cross(r-p);
            float a=n.dot(n);
            if(!(a>1.e-20f)||!std::isfinite(a))continue;
            unsigned h=unsigned(key[0])*73856093u^unsigned(key[1])*19349663u^unsigned(key[2])*83492791u;
            h&=capacity-1;
            while(slots[h]!=-1&&ordered(out[slots[h]])!=key)h=(h+1)&(capacity-1);
            if(slots[h]!=-1)continue;
            slots[h]=m;
            out[m++]=v;
            sets.merge(v[0],v[1]);sets.merge(v[1],v[2]);
        }
        vector<int> size(nv,0),remap(nv,-1);
        for(int i=0;i<m;i++)size[sets.root(out[i][0])]++;
        int k=0,total=0;
        for(int i=0;i<m;i++){
            Face v=out[i];
            if(size[sets.root(v[0])]<minimum)continue;
            for(auto& a:v){
                if(remap[a]<0){ids[total]=a;remap[a]=total++;}
                a=remap[a];
            }
            out[k++]=v;
        }
        if(k==0)throw std::runtime_error("empty surface after cleanup");
        *count=k;
        return total;
    }catch(const std::exception& e){std::snprintf(err,1024,"%s",e.what());return -1;}
}

// Gather per-part normals, weights and the spatial partitions in one pass
// over the index buffer. Compute normals before cuts to avoid shading seams.
extern "C" int chart_inputs(const P* x,int nv,const Face* f,int nf,int garden,int depth,
        P* normals,float* weight,int* order,char* err){
    try{
        if(nv<1||nf<1||depth<0||depth>6||nf<(1<<depth))
            throw std::runtime_error("invalid input to spatial partition");
        std::fill(normals,normals+nv,P{0,0,0});
        vector<P> c(nf);
        for(int i=0;i<nf;i++){
            Face v=f[i];
            for(int j:v)if(j<0||j>=nv)throw std::runtime_error("mesh index out of range");
            P a=x[v[0]],b=x[v[1]],d=x[v[2]],n=(b-a).cross(d-a);
            for(int j:v)normals[j]=normals[j]+n;
            P p=c[i]=(a+b+d)*(1.f/3.f);
            // The generic camera frame centers the high-resolution volume
            // at the optical target, with median subject depth of three.
            // Without this falloff a few distant triangles exhaust an atlas.
            weight[i]=garden?1.f/(1.f+p.dot(p)/(garden==1?48.f:4.5f)):1.f;
            order[i]=i;
        }
        for(int i=0;i<nv;i++){
            float a=normals[i].len();
            normals[i]=a>1e-12f?normals[i]*(1.f/a):P{0,1,0};
        }
        for(int j=0;j<depth;j++)for(int group=0;group<(1<<j);group++){
            int first=group*nf/(1<<j),last=(group+1)*nf/(1<<j),mid=(2*group+1)*nf/(2<<j);
            P low=c[order[first]],high=low;
            for(int k=first+1;k<last;k++){
                P p=c[order[k]];
                low={min(low.x,p.x),min(low.y,p.y),min(low.z,p.z)};
                high={max(high.x,p.x),max(high.y,p.y),max(high.z,p.z)};
            }
            P v=high-low;
            auto member=(v.x>=v.y&&v.x>=v.z)?&P::x:(v.y>=v.z?&P::y:&P::z);
            std::nth_element(order+first,order+mid,order+last,[&](int a,int b){
                return c[a].*member<c[b].*member;
            });
        }
        return 0;
    }catch(const std::exception& e){std::snprintf(err,1024,"%s",e.what());return -1;}
}
