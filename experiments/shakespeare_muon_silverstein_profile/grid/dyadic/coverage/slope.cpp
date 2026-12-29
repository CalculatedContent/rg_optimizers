#include "windows.cpp"
extern "C" void mix(int n,int shapes,int masses,const double *lx,const double *b,
        const double *alpha,const double *lt,const double *f,const int *h,double *out){
    vector<double> p(n),t(n);
    for(int j=0;j<shapes;++j){
        #pragma omp simd
        for(int i=0;i<n;++i)t[i]=1.-exp((1-alpha[j])*max(0.,lx[i]-lt[j]));
        for(int k=0;k<masses;++k){
            #pragma omp simd
            for(int i=0;i<n;++i)p[i]=(1.-f[k])*b[i]+f[k]*t[i];
            double result[8];
            scores(p.data(),n,h,result);
            copy(result,result+5,out+5*(masses*j+k));
        }
    }
}
