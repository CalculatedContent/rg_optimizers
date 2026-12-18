// Float64 CPU bisection primitive for WW._forward. Match NumPy pairwise reduction.
#include <cmath>
#include <algorithm>
#include <vector>
static inline double pair_sum(const double *x,int n){
    if(n<8){double a=-0.;for(int i=0;i<n;i++)a+=x[i];return a;}
    if(n>128){int k=(n/2)/8*8;return pair_sum(x,k)+pair_sum(x+k,n-k);}
    double v[8];
    for(int i=0;i<8;i++)v[i]=x[i];
    int j=8;
    for(;j+7<n;j+=8)for(int i=0;i<8;i++)v[i]+=x[j+i];
    double s=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
    for(;j<n;j++)s+=x[j];
    return s;
}
extern "C" void steps(int rows,int n,int its,double c,const double* tau,const double* w,
                      const double* dn,double* lo,double* hi){
    std::vector<double> tmp(n),ds(n);
    for(int j=0;j<rows;j++){
        for(int i=0;i<n;i++)ds[i]=dn[j*n+i]*dn[j*n+i];
        double l=lo[j],h=hi[j];
        for(int step=0;step<its;step++){
            const auto mid=std::sqrt(l)*std::sqrt(h);
            for(int i=0;i<n;i++){
                double v=mid/tau[i];tmp[i]=w[i]/std::max(ds[i]+v*v,1e-30);
            }
            if(c*pair_sum(tmp.data(),n)>1.)l=mid;else h=mid;
        }
        lo[j]=l;hi[j]=h;
    }
}
