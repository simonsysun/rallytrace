// One prediction from [median, t-3, t-2, t-1, t]. Float BGR, range 0..255.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace std;
constexpr int W = 512, H = 288, N = W*H;
struct Pixel { float b, g, r; };
struct Dot { float x, y, score, yellow, light=0, tint=0, width=0; };
using Frame = array<float, N>;
using List = vector<Dot>;
thread_local Frame light[5], flash;

float relative(float signal, float noise) {
    return clamp(signal / (7 + noise), -4.f, 10.f);
}

// Favor a small temporary flash over a moving edge. Estimate its subpixel center.
List candidates(const Pixel* frames, int t) {
    int u = t <= 2 ? t+1 : t-1;
    auto &a = light[t], &b = light[u], &bg = light[0];
    for (int i=0; i<N; ++i)
        flash[i] = (4*a[i]-light[1][i]-light[2][i]-light[3][i]-light[4][i])/3;

    List dots;
    for (int y=6; y<H-6; ++y) for (int x=6; x<W-6; ++x) {
        int i = y*W+x;
        float d = flash[i];
        if (d<8 || a[i]<72 || d<=flash[i-1] || d<flash[i+1] ||
            d<=flash[i-W] || d<flash[i+W]) continue;

        float near=0,traffic=0,noise=0,peak=0,sx=0,sy=0,energy=0;
        for(int dy=-4;dy<=4;dy++) for(int dx=-4;dx<=4;dx++) {
            int j=i+dy*W+dx,r=dx*dx+dy*dy;
            float v=flash[j];
            if(r<=9){
                float w=max(0.f,v-.25f*d);
                sx+=w*dx;sy+=w*dy;energy+=w;
                if(r<=4) near=max(near,b[j]);
            } else {
                traffic+=abs(v);
                noise+=abs(a[j]-bg[j]);
                peak=max(peak,v);
            }
        }
        auto c=frames[t*N+i];
        float yellow=max(0.f,min(c.r,c.g)-c.b);
        float value=2*min(60.f,d)+.5f*d+.4f*a[i]+.6f*(c.g-c.r+yellow)
            +14*relative(d,traffic/52)+15*relative(a[i]-bg[i],noise/52)
            +.6f*clamp(a[i]-near,-80.f,60.f)-.25f*peak-.5f*abs(y-116)
            -.45f*max(0,abs(x-256)-118);
        value+=.85f*max(0.f,yellow-abs(c.r-c.g)*.5f);
        dots.push_back({x+sx/energy,y+sy/energy,value,yellow});
    }
    stable_sort(dots.begin(),dots.end(),[](Dot a,Dot b){return a.score>b.score;});
    List kept;
    for (auto p:dots) {
        bool overlap=false;
        for (auto q:kept) if (abs(p.x+.5f-q.x)<4 && abs(p.y+.5f-q.y)<4) overlap=true;
        if (!overlap) { p.x+=.5f; p.y+=.5f; kept.push_back(p); }
        if (kept.size()==(t==4 ? 96 : 32)) break;
    }
    return kept;
}

// Fit a translation to the rim of the patch. Test how well it also explains the center.
float unmatched(int q, const Frame &a, const Frame &b) {
    float rim=1e6f, copy=1e6f, diff=0, pos=0, contrast=0;
    for (int dy=-4; dy<=4; ++dy) for (int dx=-4; dx<=4; ++dx) {
        int j=q+dy*W+dx;
        if (dx*dx+dy*dy>=10) contrast+=abs(a[q]-a[j]);
        if (j%W<4 || j%W>=W-4 || j<4*W || j>=(H-4)*W) continue;
        float err=0, rise=0, fall=0;
        for (int k : {-3*W,-3*W+3,-3*W-3,3*W,3*W+3,3*W-3,-3,3,-4*W+2,4*W-2,-4-W,4+W})
            err+=min(abs(a[q+k]-b[j+k]),65.f);
        for (int k : {0,1,-1,W,-W}) {
            rise+=max(a[q+k]-b[j+k],0.f);
            fall+=max(b[j+k]-a[q+k],0.f);
        }
        if (err<rim) { rim=err; pos=rise/5; diff=a[q]-b[j]; }
        copy=min(copy,.4f*err+rise+fall);
    }
    rim/=12;
    return (.336f*pos-.136f*diff)/(6+rim)+.0175f*min(diff,65.f)
         -.63f*log1pf(contrast/52)+.026f*(copy/5-rim);
}

float color(int q, const Pixel* rgb, int t, int u) {
    float chroma=0, change=0, white=0, weight=.001f, total=.001f, stale=0, flicker=0, yellow=0, outside=0;
    int r=min({8,q%W,W-1-q%W,q/W,H-1-q/W});
    for (int y=-r; y<=r; ++y) for (int x=-r; x<=r; ++x) {
        int j=q+y*W+x;
        auto a=rgb[t*N+j], b=rgb[u*N+j];
        float hue=min(a.r,a.g)-a.b-.5f*abs(a.r-a.g);
        if (x*x+y*y>9) { outside=max(outside,hue); continue; }
        yellow=max(yellow,hue);
        float v=max(0.f,flash[j]), w=v*v;
        float lo=255, hi=0;
        for (int k=1; k<=4; ++k) if (k!=t) { lo=min(lo,light[k][j]); hi=max(hi,light[k][j]); }
        total+=w; stale+=w*(hi-lo);
        float f=min({a.r,a.g,a.b});
        flicker+=w*abs(f-min({b.r,b.g,b.b}));
        if (abs(x)>2 || abs(y)>2) continue;
        float c=abs(a.r-a.g)+abs(a.b-a.g);
        chroma+=w*c;
        change+=w*(c-abs(b.r-b.g)-abs(b.b-b.g));
        white+=w*f; weight+=w;
    }
    stale/=total;
    return (.0154f*chroma-.00515f*change+.01445f*white)/weight
         +.0242f*max(0.f,yellow-outside)-.0201f*yellow
         -.513f*log1pf(stale)-.0105f*stale-.84f*log1pf(flicker/total);
}

struct Band { float up=0, down=0, diff=0, drift=0, peak=0, range=0, count=0; };

// The center may be a streak. Compare it with successively wider surroundings.
// The constants approximate a linear score fitted to labeled development clips.
void describe(Dot &p, const Pixel* rgb, int t) {
    int u=t<=2?t+1:t-1, x=int(p.x), y=int(p.y), i=y*W+x, q=i;
    auto &a=light[t], &b=light[u], &bg=light[0];
    for (int dy=-2; dy<=2; ++dy) for (int dx=-2; dx<=2; ++dx) {
        int j=i+dy*W+dx;
        if (x+dx>=4 && y+dy>=4 && x+dx<W-4 && y+dy<H-4 && flash[j]>flash[q]) q=j;
    }
    if (q%W<4 || q%W>=W-4 || q<4*W || q>=(H-4)*W) { p.score=-100; return; }
    Band band[4];
    float d=flash[q], mass=.001f, sx=0, sy=0, xx=0, yy=0, xy=0, total=.001f, shift=0, fg=0;
    int radius=min({12,x,y,W-1-x,H-1-y});
    for (int dy=-radius; dy<=radius; ++dy) for (int dx=-radius; dx<=radius; ++dx) {
        int j=i+dy*W+dx, r=dx*dx+dy*dy;
        float v=flash[j], delta=abs(a[j]-bg[j]);
        Band &h=band[r<=5?0:r<=17?1:r<=53?2:3];
        h.up+=max(0.f,v); h.down+=max(0.f,-v);
        h.diff+=abs(a[j]-b[j]); h.drift+=delta; h.peak=max(h.peak,v); h.count++;
        if (r<=17) h.range+=max({light[1][j],light[2][j],light[3][j],light[4][j]})
                          -min({light[1][j],light[2][j],light[3][j],light[4][j]});
        if (r<=49) {
            float w=max(0.f,v-.24f*d); w*=w;
            mass+=w; sx+=w*dx; sy+=w*dy; xx+=w*dx*dx; yy+=w*dy*dy; xy+=w*dx*dy;
        }
        if (r<=9) {
            auto c=rgb[t*N+j], prev=rgb[u*N+j];
            float w=max(0.f,v);
            shift+=w*((c.g-prev.g)-(c.r-prev.r)); fg+=w*delta; total+=w;
        }
    }
    sx/=mass; sy/=mass; xx=xx/mass-sx*sx; yy=yy/mass-sy*sy; xy=xy/mass-sx*sy;
    p.width=sqrtf(max(0.f,(xx+yy-hypotf(xx-yy,2*xy))*.5f));
    auto c=rgb[t*N+q];
    p.light=a[q]; p.tint=c.g-c.r; shift/=total;
    float off=a[q]-bg[q], inv=1/(8+d);
    auto [h,j,k,l]=band;  // center, inner ring, outer ring, surroundings
    l.count=max(1.f,l.count);
    p.score=-9.25f-.0368f*max(0.f,abs(p.x-256)-120)-.0135f*abs(p.y-115)
        -.017f*max(0.f,p.y-150)-.096f*max(0.f,30-p.y)
        +.0139f*p.yellow-.0051f*max(0.f,c.b-c.g)+.0223f*shift-.0374f*abs(shift)
        +.91f*log1pf(d)+.041f*max(0.f,p.light-230)+.565f*log1pf(fg/total)-.007f*off
        -1.78f*max(0.f,.65f-p.width)+1.074f*log1pf(mass/(d*d+.01f))
        +1.091f*log1pf(h.up/h.count)+.723f*log1pf(h.peak)-.261f*log1pf(h.range/h.count)
        +.571f*relative(off,h.drift/h.count)+6.83f*h.peak*inv
        -.595f*log1pf(j.down/j.count)-.502f*log1pf(j.drift/j.count)-.734f*log1pf(j.peak)
        +.722f*log1pf(j.range/j.count)-.357f*log1pf(k.down/k.count)-.663f*log1pf(k.peak)
        -(2.29f*h.up/h.count+6.61f*j.up/j.count+6.16f*k.up/k.count)/(7+d)
        -.257f*log1pf(l.up/l.count)-.113f*log1pf(l.diff/l.count)-.533f*log1pf(l.peak)
        +unmatched(q,a,b)+color(q,rgb,t,u);
}

// Ask how well one velocity explains all the frames relative to their best alternatives.
// At a bounce, a nearby dot can still help without satisfying the velocity model.
float track(const List *dots, Dot p, float& pairs) {
    float prior=0, still=0, peaks=0, best=0, relativeBest=0, pair[3]={}, high[3]={};
    for (int k=1; k<=3; ++k) {
        auto &prev=dots[3-k];
        high[k-1]=prev.empty()?-100.f:prev.front().score;
        float d=prev.empty()?1000.f:hypotf(prev.front().x-p.x,prev.front().y-p.y);
        prior+=clamp(high[k-1]-d/(15*k),-5.f,5.f);
        peaks+=clamp(high[k-1],0.f,4.f);
        float nearby=0;
        for (auto q:prev) nearby=max(nearby,q.score+6-2*hypotf(q.x-p.x,q.y-p.y));
        still+=nearby;
    }
    for (int lag=1; lag<=3; ++lag) for (auto q:dots[3-lag]) {
        float dx=(p.x-q.x)/lag, dy=(p.y-q.y)/lag, s=hypotf(dx,dy);
        if (s<1.15f || s>80) continue;
        float tax=max(0.f,(s-24)*.06f)+max(0.f,3.5f-s)*.75f;
        float support[3]={}, total=0;
        for (int k=1; k<=3; ++k) {
            float radius=(1.4f+.065f*s)*(1+.55f*max(k-lag,0)), rel=0;
            for (auto z:dots[3-k]) {
                float x=p.x-k*dx-z.x, y=p.y-k*dy-z.y, along=(x*dx+y*dy)/s;
                float e=(x*x+y*y-.63f*along*along)/(radius*radius);
                if (e>=12) continue;
                float cost=.008f*(abs(z.light-p.light)+abs(z.tint-p.tint))
                          +.3f*min(2.f,abs(z.width-p.width));
                float error=1.6f*log1pf(e);
                support[k-1]=max(support[k-1],min(7.5f,z.score+5.5f)-cost-error-(s<2.7f));
                pair[k-1]=max(pair[k-1],min(10.f,z.score+5.5f-cost)-tax-error);
                rel=max(rel,4+z.score-max(-2.f,high[k-1])-.5f*tax-cost-error);
            }
            total+=rel;
        }
        sort(support,support+3);
        best=max(best,.26f*support[2]+support[1]+.65f*support[0]);
        relativeBest=max(relativeBest,total);
    }
    pairs=pair[0]+pair[1]+pair[2];
    return 1.57f+.72f*p.score-.27f*max(2.f,p.score)+.42f*relativeBest+.255f*best
        -.26f*(pair[0]+pair[1]+pair[2])+.18f*prior+.19f*still-.22f*peaks;
}

// Keep half the places open to sudden turns. For the rest, compare a cheap
// projection of the previous dots before doing the expensive patch work.
float support(const List* old, Dot p, const Pixel* rgb) {
    float near=0, line=0, arc=0, white=0;
    auto low=[](Pixel c){return min({c.r,c.g,c.b});};
    int i=int(p.x)+W*int(p.y);
    for (int h : {0,1,-1,W,-W}) {
        float bg=0;
        for (int t=1;t<4;t++) for(int l : {0,1,-1,W,-W})
            bg=max(bg,low(rgb[t*N+i+h+l]));
        white=max(white,low(rgb[4*N+i+h])-bg);
    }
    for (int l=1;l<=3;l++) for (auto u:old[3-l]) {
        float x=(p.x-u.x)/l,y=(p.y-u.y)/l,s=sqrtf(x*x+y*y);
        if (s>75) continue;
        float b=clamp(6+u.score-.1f*s,0.f,11.f);
        near=max(near,b);
        if (s<1.5f) continue;
        float total=0,single=0;
        for (int k=1;k<=3;k++) if(l!=k) {
            float v=0;
            for (auto q:old[3-k]) {
                float dx=p.x-k*x-q.x,dy=p.y-k*y-q.y;
                v=max(v,min(10.f,6+q.score)-.22f*(dx*dx+dy*dy)/(3+.15f*s));
            }
            total+=v;single=max(single,v);
        }
        line=max(line,min(b,single));arc=max(arc,min(b,total*.5f));
    }
    return 5*near+14*line+4*arc+.8f*white;
}

// Score the prefix and four-frame paths separately on the same input window.
// Allow an intermediate dropout. Smooth deceleration is an alternative to constant speed.
struct Step {float x,y,cost;};
Step step(Dot a, Dot b,int lag) {
    float x=(b.x-a.x)/lag,y=(b.y-a.y)/lag,s=sqrtf(x*x+y*y+.01f);
    float c=.009f*abs(a.light-b.light)+.022f*abs(a.tint-b.tint)+.2f*abs(a.width-b.width)+.009f*abs(a.yellow-b.yellow);
    return {x,y,.6f*c+.06f*s+.6f*max(0.f,2.8f-s)+.018f*max(0.f,s-25)};
}
float route(const List* old, const Dot* target) {
    auto gain=[](Dot p){return clamp(p.score+4,-3.f,7.f);};
    auto sq=[](float x){return x*x;};
    float evidence=0;
    for(int u=0;u<2;u++) for(int v=u+1;v<3;v++){
        if (!target && (u!=0 || v!=1)) continue;
        int t=target?3:2;
        for (auto p:old[u]) for(auto q:old[v]){
            Step a=step(p,q,v-u);
            float s=gain(p)+gain(q)-a.cost;
            auto rate=[&](Dot r){
                Step b=step(q,r,t-v);
                float var=sq(1.5f+.045f*(hypotf(a.x,a.y)+hypotf(b.x,b.y)));
                float drift=log1pf((sq(b.x-a.x)+sq(b.y-a.y))/var);
                bool full=u+1==v && v+1==t;
                if (full) drift=min(drift,.35f+log1pf((sq(b.x-.78f*a.x)+sq(b.y-.78f*a.y-.48f))/var));
                if(target) return s-b.cost-(full?1.6f:1.3f)*drift;
                return gain(q)+gain(r)-b.cost+max(0.f,gain(p)-a.cost-1.45f*drift);
            };
            if(target)evidence=max(evidence,rate(*target));
            else for(auto r:old[2]) evidence=max(evidence,rate(r));
        }
    }
    return evidence;
}

// Does the surrounding texture travel with the dot? A logo often moves with
// its shirt. A passing ball can have a completely different moving background.
float context(const List* old,Dot p,const Pixel* rgb) {
    auto dist=[](Pixel a,Pixel b){return min(80.f,(abs(a.r-b.r)+abs(a.g-b.g)+abs(a.b-b.b))/3);};
    int i=int(p.x)+int(p.y)*W;
    int r=min({11,i%W,W-1-i%W,i/W,H-1-i/W}),h=min(5,r),v=(r/2)*W;
    int rim[]={r,-r,r*W,-r*W,v+h,v-h,-v+h,-v-h,h,-h,h*W,-h*W};
    auto cur=rgb+4*N;
    float change=0,shift=0,streak=0;
    for(int k=1;k<=3;k++){
        auto before=cur-k*N;
        float same=0,move=0,link=0;
        for(int l:rim)same+=dist(cur[i+l],before[i+l]);
        same/=12;
        for(auto q:old[3-k]){
            int j=int(q.x)+int(q.y)*W;
            float x=p.x-q.x,y=p.y-q.y,s=sqrtf(x*x+y*y+.001f);
            if(s>67*k||j%W<r||j%W>=W-r||j<r*W||j>=(H-r)*W)continue;
            float corr=0,side=0;
            for(int l:rim)corr+=dist(cur[i+l],before[j+l]);
            move=max(move,(same-corr/12)/(10+same));
            float b=clamp(q.score+6,0.f,11.f)-.08f*s/k-.4f*min(4.f,abs(p.width-q.width))-.012f*abs(p.light-q.light);
            if(r>=4 && s>2) for(int a=-2;a<=2;a++){
                auto at=[&](float t){return flash[i+int(roundf((a*x-t*y)/s))+W*int(roundf((a*y+t*x)/s))];};
                side+=at(0)-.5f*(at(3)+at(-3));
            }
            link=max(link,b+.004f*side);
        }
        change+=same;shift+=move;streak+=link;
    }
    return .4574f*streak/3+.0282f*change/3-9.1721f*log1pf(shift/3);
}
// Reject a plausible copy of the same texture, including from the offline median.
// Score a moving streak only when it also agrees with its proposed previous location.
float verify(Dot p,const List* pool,const Pixel* image,float base){
    auto &a=light[4];
    int i=int(p.x)+W*int(p.y),center=i;
    for(int d:{-1,0,1,-W,W})if(flash[i+d]>flash[center])center=i+d;
    i=center;
    int r=min({i%W,W-1-i%W,i/W,H-1-i/W});
    auto low=[&](int j){auto c=image[4*N+j];return min(c.g,c.r);};
    auto fresh=[&](int j){return a[j]-max({light[1][j],light[2][j],light[3][j]});};
    float penalty=0;
    for(int radius:{2,4,11}){
        int u=min(radius,r),v=int(round(.7071f*u)),b=(u+1)/2;
        float hot=0,ridge=0,edge=0;
        for(int h:{u,u*W,v+v*W,v-v*W,u+b*W,u-b*W,b+u*W,b-u*W}){
            hot+=max(0.f,max(fresh(i+h),fresh(i-h)));
            ridge+=clamp(low(i)-max(low(i+h),low(i-h)),0.f,15.f);
            edge+=max(0.f,max(flash[i+h],flash[i-h])-flash[i]);
        }
        if(radius==2)penalty-=.2604f*log1pf(hot);
        if(radius==4)penalty+=.00162f*ridge;
        if(radius==11)penalty+=.0079f*edge-.00018f*ridge;
    }
    float copy=1e5f,rim=1e5f,gap=0,error=0;
    int u=min(4,r),v=min(3,r),m=min(6,r-u);
    for(int t=0;t<4;t++)for(int y=-m;y<=m;y++)for(int x=-m;x<=m;x++){
        auto &ref=light[t];
        int j=i+x+y*W;
        float outer=0,inner=0,change=0;
        for(int h:{u,-u,u*W,-u*W,v+v*W,v-v*W,-v+v*W,-v-v*W})
            outer+=min(70.f,abs(a[i+h]-ref[j+h]));
        for(int h:{-1,1,0,W,-W}){float d=a[i+h]-ref[j+h];inner+=abs(d);change+=d;}
        copy=min(copy,outer/8+.2f*inner);
        if(outer<rim){rim=outer;gap=change/5;error=inner/5;}
    }
    float evidence=.01317f*gap-.01178f*error+.51735f*log1pf(copy);
    float stroke=0;
    for(int t=1;t<4;t++){
        float axis=0,cross=0,match=0,pulse=0;
        for(auto q:pool[t-1]){
            float dx=p.x-q.x,dy=p.y-q.y,len=hypotf(dx,dy),s=len/(4-t);
            if(s<1 || s>75 || r<4)continue;
            int j=int(q.x)+int(q.y)*W;
            int rad=min({r,j%W,W-1-j%W,j/W,H-1-j/W,12});
            int h=min(rad-3,int(1.6f+.26f*s));if(h<1)continue;
            float along=0,across=0,paired=0,transient=0;
            for(int l=-h;l<=h;l++){
                auto off=[&](int x,int y){return int(roundf((x*dx-y*dy)/len))+W*int(roundf((x*dy+y*dx)/len));};
                auto line=[](const Frame &a,int i,int c,int u,int v){return a[i+c]-max(a[i+u],a[i+v]);};
                int c=off(l,0),m=off(l,3),o=off(l,-3);
                float z=line(a,i,c,m,o);
                along+=clamp(z,-12.f,55.f);
                across+=clamp(line(a,i,off(0,l),off(3,l),off(-3,l)),-12.f,55.f);
                paired+=clamp(min(z,line(light[t],j,c,m,o)),-12.f,55.f);
                transient+=clamp(min(z,line(flash,i,c,m,o)),-12.f,55.f);
            }
            float scale=.076f/sqrtf(1.f+2*h),prior=clamp(q.score+7,0.f,12.f)-s*.09f;
            axis=max(axis,prior+scale*(along-across));
            cross=max(cross,prior+scale*(across-along));
            match=max(match,prior+scale*paired);
            pulse=max(pulse,prior+scale*transient);
        }
        stroke+=.02167f*match+.03518f*pulse-.02696f*axis-.03598f*cross;
    }
    return -.806f+.857f*base+penalty+evidence+stroke;
}

// Refine the center of the connected blur, weighting by estimated opacity.

// A strike can invalidate a good extrapolation in a single frame.
// Test the new heading against the previous three peaks and the local streak.
float departure(const List* old,Dot p,float prefix,const Pixel* frames,float& risk){
    auto cap=[](float x){return clamp(x,0.f,1.f);};
    auto get=[&](int k){return old[k].empty()?Dot{0,0,-12,0}:old[k].front();};
    Dot a=get(0),b=get(1),c=get(2);
    float vx=c.x-b.x,vy=c.y-b.y,dx=p.x-c.x,dy=p.y-c.y;
    float s=hypotf(dx,dy),u=hypotf(vx,vy),speed=max(.01f,s);
    float turn=1-(vx*dx+vy*dy)/(speed*max(u,.01f));
    float dev=hypotf(vx-b.x+a.x,vy-b.y+a.y),accel=hypotf(dx-vx,dy-vy);
    float in=log1pf(dev/(2+.1f*u)),out=log1pf(accel/(2+.1f*u));
    float trust=cap((min({a.score,b.score,c.score})+4)*.25f)*cap(1.5f-in)*cap((prefix-4)/9);
    float bend=cap((turn-.3f)*1.1f)*cap(out-.6f)*cap(u*.5f)*cap((log1pf(s)-1)*1.5f);
    float gate=trust*cap((.9f-s/75)*1.4f)*bend;
    risk=1.65f*cap(1-prefix/8)*cap((25-u)/10);
    if(gate==0 && risk==0)return 0;

    int i=int(p.x)+W*int(p.y),r=min({i%W,W-1-i%W,i/W,H-1-i/W,14});
    int h=min(max(1,int(.21f*s+.65f)),r-3);
    float along=0,across=0,solid=0,ripple=0;
    auto lum=[&](int j){auto q=frames[4*N+j];return min(q.g,q.r);};
    for(int l=-h;l<=h;l++){
        auto at=[&](int x,int y){return i+int(roundf((x*dx-y*dy)/speed))+W*int(roundf((y*dx+x*dy)/speed));};
        int j=at(l,0),m=at(l,3),n=at(l,-3);
        ripple+=abs(flash[m])+abs(flash[n]);
        if(gate==0)continue;
        float contrast=lum(j)-max(lum(m),lum(n));
        float fresh=light[4][j]-max({light[1][j],light[2][j],light[3][j]});
        along+=clamp(contrast,-20.f,60.f);
        across+=clamp(lum(at(0,l))-max(lum(at(3,l)),lum(at(-3,l))),-20.f,60.f);
        solid+=cap(min(contrast,fresh)*.07f);
    }
    float q=1.f/max(1,2*h+1),noise=log1pf(q*ripple);
    risk*=cap(noise-1.5f);
    float shape=(solid*q-.5f)*2-.025f*(across*q)+.012f*(along*q)-.6f*(noise-2);
    return gate*max(0.f,3+shape);
}

void recenter(float* point,int radius){
    int x=int(point[0]),y=int(point[1]),i=y*W+x;
    if(min({x,y,W-1-x,H-1-y})<radius)return;
    float peak=4,total=.001f,sx=0,sy=0;
    for(int v=-2;v<=2;v++)for(int u=-2;u<=2;u++)
        if(u*u+v*v<=4)peak=max(peak,flash[i+v*W+u]);
    for(int v=-radius;v<=radius;v++)for(int u=-radius;u<=radius;u++){
        if(u*u+v*v>radius*radius)continue;
        int j=i+v*W+u;
        float d=flash[j],prior=light[4][j]-d;
        if(d<=.25f*peak)continue;
        int n=max(abs(u),abs(v));bool connected=true;
        for(int t=1;t<n;t++)
            if(flash[i+int(roundf(float(v*t)/n))*W+int(roundf(float(u*t)/n))]<.18f*peak){connected=false;break;}
        if(!connected)continue;
        float w=clamp(d/peak-.25f,0.f,1.f)*min(1.f,d/(25+max(0.f,215-prior)));
        sx+=w*(x+u+.5f-point[0]);sy+=w*(y+v+.5f-point[1]);total+=w;
    }
    point[0]+=sx/total;point[1]+=sy/total;
}
}

extern "C" void locate(const Pixel* frames,float* result,int /*reserved*/) {
    for(int t=0;t<5;t++) for(int j=0;j<N;j++){
        auto p=frames[t*N+j];light[t][j]=.5f*(p.g+p.r);
    }
    List dots[4], shortList[3], pool[3], recent[3];
    for(int k=0;k<4;k++){
        auto &v=dots[k];v=candidates(frames,k+1);
        auto higher=[](Dot a,Dot b){return a.score>b.score;};
        if(k==3 && v.size()>32){
            for(size_t j=16;j<v.size();j++)v[j].score+=support(shortList,v[j],frames);
            stable_sort(v.begin()+16,v.end(),higher);
            v.resize(32);
        }
        for(auto& p:v) describe(p,frames,k+1);
        stable_sort(v.begin(),v.end(),higher);
        if(k==3)break;
        pool[k]=v;
        shortList[k].assign(v.begin(),v.begin()+min<size_t>(7,v.size()));
        for(auto q:shortList[k])if(q.score>-7)recent[k].push_back(q);
        if(v.size()>10)v.resize(10);
        while(!v.empty() && v.back().score<=-9)v.pop_back();
    }
    float prefix=route(recent,nullptr), best=-1e5f,next=-1e5f;
    float h=dots[2].empty()?-5.f:clamp(dots[2].front().score,-5.f,4.f);
    result[0]=result[1]=0;
    float alt=-1e5f,runner=-1e5f,backup[2]={},risk=0;
    bool gained=false;
    for(auto p:dots[3]){
        if(p.score<=-13)break;
        float pairs=0,base=track(dots,p,pairs);
        float score=-1.0264f+.6708f*base-.1171f*pairs-.1154f*prefix-.2202f*h
            +.2602f*p.score+.2321f*route(recent,&p)+context(pool,p,frames);
        score=verify(p,pool,frames,score);
        float clutter,bonus=departure(pool,p,prefix,frames,clutter);
        if(score>best){
            next=best;best=score;result[0]=p.x;result[1]=p.y;risk=clutter;
        }else next=max(next,score);
        score+=bonus;
        if(score>alt){
            runner=alt;alt=score;backup[0]=p.x;backup[1]=p.y;gained=bonus>0;
        }else runner=max(runner,score);
    }
    // Keep a convincing incumbent. Only reopen a rejection for a real bend.
    float margin=best+min(5.f,best-next);
    bool recover=gained && alt+min(5.f,alt-runner)>0;
    if(margin<=risk){
        result[0]=recover?backup[0]:0;
        result[1]=recover?backup[1]:0;
    }
    if(result[0]>0)recenter(result,6);
}
