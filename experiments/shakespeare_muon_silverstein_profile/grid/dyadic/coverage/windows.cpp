// Scoring only. z and F are knots from WW 0.9.3's Silverstein solver.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
using namespace std;
inline double ad(const double *p,int n,double base,double inv) {
    double t=0;
    #pragma omp simd reduction(+:t)
    for(int i=0;i<n;++i) {
        double v=min(1.-1e-12,max(1e-12,(p[i]-base)*inv));
        t+=(2*i+1)*log(v)+(2*(n-i)-1)*log(1.-v);
    }
    return max(0.,-1.-t/(double(n)*n));
}
// Destinations = AD, 30, 40, 50, mean(30,40,50), h=k, h=k-1, matched AD.
// h=k needs the (k+1)-st point as anchor. h=k-1 anchors on the k-th point.
inline double tail_component(const double *p,int n,int h){
    if (h<2||h>=n)return 1e60;
    double base=p[n-h-1],surv=1.-base;
    return surv<=1.e-12?1e60:ad(p+n-h,h,base,1./surv);
}
inline void scores(const double *p,int n,const int *hs,double *v){
    const double a=ad(p,n,0.,1.);
    v[0]=a;
    double s=0.;
    for(int j=0;j<3;++j){
        double t=tail_component(p,n,hs[j]);
        v[1+j]=a+t;
        s+=t;
    }
    v[4]=a+s/3.;
    v[5]=a+tail_component(p,n,hs[3]);
    v[6]=a+tail_component(p,n,hs[3]-1);
    v[7]=(v[5]<1e45)?a:1e60;
}
extern "C" void evaluate(int M,int n,int B,int L,const double *x,const double *s,
                           const double *z,const double *F,const int *hs,double *out,uint8_t *ix){
    constexpr int D=8;
    vector<double> p(n);
    for(int m=0;m<M;++m){
        double *best=out+m*D;
        fill(best,best+D,1e100);
        for(int b=0;b<B;++b){
            double scale=s[m*B+b];
            int k=0;
            for(int i=0;i<n;++i){
                const double v=x[m*n+i]/scale;
                while(k<L && z[k]<=v)++k;
                p[i]=k==0?0.:(k==L?1.:F[k-1]+(v-z[k-1])*((F[k]-F[k-1])/(z[k]-z[k-1])));
            }
            double v[D];
            scores(p.data(),n,hs,v);
            for(int j=0;j<D;++j)if(v[j]<best[j]){
                best[j]=v[j];ix[m*D+j]=b;
            }
        }
    }
}
