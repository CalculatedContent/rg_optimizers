// Compile the shared rank-window kernel and add disjoint eigenvalue-band losses.
#include "../kernel.cpp"
extern "C" void count_scores(int m,int n,int num,int knots,int bins,
 const double* X,const double* S,const double* Z,const double* F,
 const double* E,const double* O,const int* lengths,double* out,uint8_t* ix){
    vector<double> p(n),limits(bins);
    for(int i=0;i<m;++i){
        const double *x=X+i*n;
        const int *h=lengths+i*3;
        double *best=out+6*i;
        fill(best,best+6,1e99);
        for(int j=0;j<num;++j){
            double scale=S[i*num+j];
            int k=0;
            auto cdf=[&](double a){
                while(k<knots && Z[k]<=a)++k;
                if(!k)return 0.;
                if(k==knots)return 1.;
                return F[k-1]+(a-Z[k-1])*((F[k]-F[k-1])/(Z[k]-Z[k-1]));
            };
            for(int l=0;l<n;++l)p[l]=cdf(x[l]/scale);
            const double full=ad(p.data(),n,0.,1.);
            k=0;
            for(int l=0;l<=4*h[2];++l)limits[l]=cdf(E[i*bins+l]/scale);
            for(int r=0;r<3;++r){
                const int stride=1<<r;
                double loss=0.;
                for(int b=0;b<=h[r];++b){
                    double prob=max(0.,(b==h[r]?1.:limits[(b+1)*stride])-limits[b*stride]);
                    double d=O[(3*i+r)*bins+b]-sqrt(n*prob+.375);
                    loss+=d*d;
                }
                loss*=4./(n*(h[r]+1.));
                for(int u=0;u<2;++u){
                    int rj=r+3*u;
                    double target=u==0?full+loss:loss;
                    if(target<best[rj]){best[rj]=target;ix[6*i+rj]=j;}
                }
            }
        }
    }
}
