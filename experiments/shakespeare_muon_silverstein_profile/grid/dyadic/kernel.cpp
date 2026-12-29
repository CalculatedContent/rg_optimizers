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
extern "C" void evaluate(int M,int n,int B,int L,const double *x,const double *s,
                           const double *z,const double *F,const int *hs,double *out,uint8_t *ix){
    constexpr int D=6;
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
            double ks=0.;
            #pragma omp simd reduction(max:ks)
            for(int i=0;i<n;++i)ks=max(ks,abs(p[i]-(i+.5)/n));
            const double full=ad(p.data(),n,0.,1.);
            double win[9],weighted=0,den=0;
            for(int j=0;j<9;++j){
                int h=hs[j];
                double base=p[n-h-1],surv=1.-base;
                win[j]=surv<=1.e-12?1e60:ad(&p[n-h],h,base,1./surv);
                if(j>=3 && (j==3 || h!=hs[j-1])){weighted+=h*win[j];den+=h;}
            }
            double plain=0,large=0,ref=0;
            int nw=0,nl=0,nr=0;
            for(int j=0;j<3;j++)if(!j||hs[j]!=hs[j-1]){ref+=win[j];nr++;}
            for(int j=3;j<9;j++)if(j==3||hs[j]!=hs[j-1]){plain+=win[j];nw++;}
            for(int j=5;j<9;j++)if(j==5||hs[j]!=hs[j-1]){large+=win[j];nl++;}
            double v[D]={ks+.5/n,full,full+ref/nr,
                         full+plain/nw,full+large/nl,full+weighted/den};
            for(int j=0;j<D;++j) if(v[j]<best[j]){
                best[j]=v[j];ix[m*D+j]=b;
            }
        }
    }
}
