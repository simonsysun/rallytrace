// Optional development-only preprocessor. The detector sees no perturbation parameters.
#include <cmath>
#include <algorithm>
extern "C" void align(const float* last,const float* old,int* shift) {
    const int W=512;
    auto err=[&](int x,int y){
        float cost=0;int n=0;
        for (int j=12;j<278;j+=11) for(int i=13;i<500;i+=13){
            int a=3*(j*W+i),b=a+3*(y*W+x);
            cost+=std::min(40.f,std::abs(last[a+1]-old[b+1]));n++;
        }
        return cost/n;
    };
    float start=err(0,0),best=start;
    shift[0]=shift[1]=0;
    if(start<=1.5f)return;
    for(int y=-8;y<=8;y++) for(int x=-8;x<=8;x++){
        float cost=err(x,y);
        if(cost<best && cost<.75f*start && start-cost>1.5f){
            best=cost;shift[0]=x;shift[1]=y;
        }
    }
}
