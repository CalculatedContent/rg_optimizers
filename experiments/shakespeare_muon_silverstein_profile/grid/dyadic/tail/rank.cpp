// Score the exact WWFit candidate alphas or a fixed-bulk MP + Pareto grid.
// Columns: KS, AD/n, joint(10,20,30), dyadic, drop2, weighted, AD, fixed(2,4,8).
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
double ad(const double *p,int m,double base=0.) {
    if (1-base<=1.e-12)return 1.e60;
    double inv=1./(1.-base),a=0.;
    #pragma omp simd reduction(+:a)
    for(int i=0;i<m;++i) {
        double v=min(1.-1.e-12,max(1.e-12,(p[i]-base)*inv));
        a+=(2*i+1)*log(v)+(2*(m-i)-1)*log(1.-v);
    }
    return max(0.,-1.-a/(double(m)*m));
}
static inline void scores(const double *p,int n,const int *h,double *out,bool extra) {
    double ks=0.;
    #pragma omp simd reduction(max:ks)
    for(int i=0;i<n;++i) ks=max(ks,abs(p[i]-(i+.5)/n));
    double a=ad(p,n), w[9],s=0.,z=0.;
    for(int j=0;j<9;++j){
        int r=h[j];
        w[j]=ad(p+n-r,r,p[n-r-1]);
        if(j>=3&&(j==3||r!=h[j-1])){s+=r*w[j];z+=r;}
    }
    auto mean=[&](int b,int e){
        double sum=0.;int k=0;
        for(int j=b;j<e;++j) if(j==b||h[j]!=h[j-1]){sum+=w[j];k++;}
        return sum/k;
    };
    out[0]=ks+.5/n;
    out[1]=a;
    out[2]=a+mean(0,3);
    out[3]=a+mean(3,9);
    out[4]=a+mean(5,9);
    out[5]=a+s/z;
    if(extra){
        out[6]=n*a;
        double fixed=0.;
        for(int r:{2,4,8})fixed+=ad(p+n-r,r,p[n-r-1]);
        out[7]=a+fixed/3.;
    }
}
extern "C" void mle(int n, const double *lx, const double *alpha,const int *h,double *out){
    vector<double> p(n);
    for(int j=0;j<n-10;++j){
        int m=n-j-1;
        #pragma omp simd
        for(int i=0;i<m;++i)p[i]=1.-exp((1-alpha[j])*(lx[i+j+1]-lx[j]));
        scores(p.data(),m,h+9*j,out+8*j,true);
    }
}
extern "C" void mix(int n,int shapes,int masses,const double *lx,const double *b,
        const double *alpha,const double *lt,const double *f,const int *h,double *out){
    vector<double> p(n),t(n);
    for(int j=0;j<shapes;++j){
        #pragma omp simd
        for(int i=0;i<n;++i)t[i]=1.-exp((1-alpha[j])*max(0.,lx[i]-lt[j]));
        for(int k=0;k<masses;++k){
            #pragma omp simd
            for(int i=0;i<n;++i)p[i]=(1.-f[k])*b[i]+f[k]*t[i];
            scores(p.data(),n,h,out+6*(masses*j+k),false);
        }
    }
}
