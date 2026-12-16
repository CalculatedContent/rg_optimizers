// Float64 Silverstein companion boundary. Keep the same 34 geometric
// bisections, clipping and summation order as the NumPy CPU implementation.
// No reciprocal approximations, reassociation, or fast-math.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
inline double square(double a) { return a*a; }

// Match NumPy's contiguous pairwise reduction (8 accumulators, 128
// element leaves). The 41-atom case permits a vectorized inner loop.
template<class Term>
inline double leaf(int n, const Term &term) {
    double value = -0.;
    int i = 0;
    if (n >= 8) {
        alignas(64) double accum[8] = {};
        for (; i <= n-8; i+=8)
            for (int j=0; j<8; ++j) accum[j] += term(i+j);
        value = ((accum[0]+accum[1]) + (accum[2]+accum[3])) +
                ((accum[4]+accum[5]) + (accum[6]+accum[7]));
    }
    for (; i<n; ++i) value += term(i);
    return value;
}

template<class Term>
double pair_sum(int start, int n, const Term &term) {
    if (n <= 128) return leaf(n, [&](int i) {return term(start+i);});
    const int left = (n/16)*8;
    return pair_sum(start, left, term)+pair_sum(start+left, n-left, term);
}

// Predict a branch path for the bisections. Only accept it after validating
// both endpoints against the original floating-point mass function.
template<int N>
inline double root_hint(const double *tau,const double *w, double c, double a) {
    alignas(64) double numer[N], denom[N];
    static_assert(N == 41);
    double x=0.;
    for (int j=0;j<N;++j) {
        numer[j]=c*w[j]*square(tau[j]);
        denom[j]=square(a-tau[j]);
        x=std::max(x,numer[j]-denom[j]);
    }
    // Newton on the reciprocal of the sum of rational terms, in x=b^2.
    for (int it=0;it<8;++it) {
        alignas(64) double sum[8]={}, der[8]={};
        for (int j=0;j<N-1;j+=8)
            for (int l=0;l<8;++l) {
                double r=1./(denom[j+l]+x);
                double p=numer[j+l]*r;
                sum[l]+=p;
                der[l]+=p*r;
            }
        double r=1./(denom[N-1]+x);
        double v=numer[N-1]*r, d=v*r;
        for(int l=0;l<8;++l) { v+=sum[l]; d+=der[l]; }
        const double step=v*(v-1.)/d;
        x+=step;
        if (std::abs(step)<x*1.e-6) break;
    }
    return std::sqrt(x);
}

template<int N>
void boundary(int n, const double *tau, const double *w, double c, double top,
              int k, const double *grid, double *out, double *z) {
    if constexpr (N) n = N;
    std::vector<double> distance(n);
    for (int i=0; i<k; ++i) {
        const double a = grid[i];
        if (i && a == grid[i-1]) {
            out[i] = out[i-1];
            z[i] = z[i-1];
            continue;
        }
        for (int j=0; j<n; ++j) distance[j] = square((a-tau[j])/tau[j]);
        const auto mass = [&](double b) {
            const auto term = [&](int j) {
                return w[j] / std::max(distance[j]+square(b/tau[j]), 1.e-30);
            };
            if constexpr (N) return c*leaf(N, term);
            else return c*pair_sum(0,n,term);
        };
        double lo = std::max(a*1.e-13, 1.e-16), hi = std::max(top, lo*2);
        if (mass(0.) > 1.) {
            bool resolved=false;
            if constexpr (N == 41) {
                const double hint=root_hint<N>(tau,w,c,a);
                double qlo=lo, qhi=hi;
                for(int it=0;it<34;++it) {
                    const double b=std::sqrt(qlo)*std::sqrt(qhi);
                    if (b<hint) qlo=b;
                    else qhi=b;
                }
                // Since mass is nonincreasing in b, the two tests certify
                // the signs of every discarded midpoint. If either fails,
                // run all 34 steps with the original mass criterion.
                if (mass(qlo)>1. && mass(qhi)<=1.) {
                    lo=qlo; hi=qhi;
                    resolved=true;
                }
            }
            if (!resolved) for (int it=0; it<34; ++it) {
                const double b = std::sqrt(lo)*std::sqrt(hi);
                if (mass(b)>1.) lo = b;
                else hi = b;
            }
            out[i] = std::sqrt(lo)*std::sqrt(hi);
        } else out[i] = lo;
        const double b = out[i];
        const auto real = [&](int j) {
            const double d = a-tau[j];
            const double s = std::max(std::abs(d), b);
            const double ds = d/s, bs = b/s;
            return w[j]*(tau[j]*((a/s)*ds + bs*bs)/(ds*ds + bs*bs));
        };
        if constexpr (N) z[i] = a + c*leaf(N,real);
        else z[i] = a + c*pair_sum(0,n,real);
    }
}
}

extern "C" void solve_boundary(int n, const double *tau, const double *w,
                               double c, double top, int k, const double *grid,
                               double *out, double *z) {
    if (n == 41) boundary<41>(n,tau,w,c,top,k,grid,out,z);
    else boundary<0>(n,tau,w,c,top,k,grid,out,z);
}
