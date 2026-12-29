#include "windows.cpp"
// Only the covariance controls and eight Muon probes use this check.
// Return full AD plus conditional AD times h/n at the *candidate's* count.
extern "C" void scaled(int m,int n,int ns,int nz,const double*x,const double*s,
          const double*z,const double*F,const int*hs,double*out,uint8_t*ix){
    std::vector<double> p(n);
    for(int i=0;i<m;i++){
        double* best=out+3*i;
        fill(best,best+3,1.e60);
        for(int j=0;j<ns;j++){
            int c=0;
            for(int t=0;t<n;t++){
                double q=x[i*n+t]/s[i*ns+j];
                while(c<nz && z[c]<=q)++c;
                p[t]=c==0?0.:(c==nz?1.:F[c-1]+(q-z[c-1])*((F[c]-F[c-1])/(z[c]-z[c-1])));
            }
            double a=ad(p.data(),n,0.,1.);
            int k=hs[3];
            double b=tail_component(p.data(),n,k);
            double d=tail_component(p.data(),n,k-1);
            double v[3]={a+b,a+b*k/n,a+d*(k-1)/n};
            if(k<2)continue;
            for(int r=0;r<3;++r)if(v[r]<best[r]){best[r]=v[r];ix[3*i+r]=j;}
        }
    }
}
