// Equal logarithmic eigenvalue bins. CDF knots come from WeightWatcher Silverstein.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;

extern "C" void score(int m, int n, int steps, int knots, int bmax,
                      const double* x, const double* scales, const double* z, const double* F,
                      const double* edges, const int* lengths, const double* counts,
                      double* losses, uint8_t* selected) {
    vector<double> p(n), limits(bmax+1);
    for (int i=0; i<m; ++i){
        const double *y=x+i*n;
        const double *e=edges+i*bmax;
        double *best=losses+4*i;
        fill(best,best+4,1e99);
        for (int s=0;s<steps;++s){
            double scale=scales[i*steps+s];
            int k=0;
            auto cdf = [&](double v) {
                if (k==0) return 0.;
                if (k==knots) return 1.;
                return F[k-1]+(v-z[k-1])*((F[k]-F[k-1])/(z[k]-z[k-1]));
            };
            for (int l=0;l<n;++l){
                double v=y[l]/scale;
                while (k<knots && z[k]<=v) ++k;
                p[l]=min(1.-1.e-12,max(1.e-12,cdf(v)));
            }
            double ad=0.;
            #pragma omp simd reduction(+:ad)
            for(int l=0;l<n;++l)
                ad+=(2*l+1)*log(p[l])+(2*(n-l)-1)*log(1.-p[l]);
            ad=max(0.,-1.-ad/(double(n)*n));
            auto choose = [&](int r,double loss) {
                if (loss<best[r]) {
                    best[r]=loss;
                    selected[4*i+r]=s;
                }
            };
            choose(0,ad);
            k=0;
            const int *num=lengths+3*i;
            for(int l=0;l<=4*num[2];++l){
                const double v=e[l]/scale;
                k=upper_bound(z+k,z+knots,v)-z;
                limits[l]=cdf(v);
            }
            for (int r=0;r<3;++r){
                const int stride=1<<r, bins=num[r];
                const double* target=counts+(3*i+r)*bmax;
                double residual=0.;
                for (int t=0;t<=bins;++t) {
                    double prob=max(0.,(t==bins?1.:limits[(t+1)*stride])-limits[t*stride]);
                    double diff=target[t]-sqrt(n*prob+0.375);
                    residual+=diff*diff;
                }
                choose(1+r,ad+4.*residual/(n*(bins+1.)));
            }
        }
    }
}
