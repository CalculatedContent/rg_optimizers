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
    static_assert(N == 41 || N == 131);
    double x=0.;
    for (int j=0;j<N;++j) {
        numer[j]=c*w[j]*square(tau[j]);
        denom[j]=square(a-tau[j]);
        x=std::max(x,numer[j]-denom[j]);
    }
    // Newton on the reciprocal of the sum of rational terms, in x=b^2.
    for (int it=0;it<8;++it) {
        alignas(64) double sum[8]={}, der[8]={};
        for (int j=0;j<=N-8;j+=8)
            for (int l=0;l<8;++l) {
                double r=1./(denom[j+l]+x);
                double p=numer[j+l]*r;
                sum[l]+=p;
                der[l]+=p*r;
            }
        double v=0., d=0.;
        for (int j=(N/8)*8;j<N;++j){
            double r=1./(denom[j]+x);
            v+=numer[j]*r; d+=numer[j]*r*r;
        }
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
            if constexpr (N == 41) return c*leaf(N, term);
            else if constexpr (N == 131) return c*(leaf(64, term)+leaf(67, [&](int j) {return term(64+j);}));
            else return c*pair_sum(0,n,term);
        };
        double lo = std::max(a*1.e-13, 1.e-16), hi = std::max(top, lo*2);
        if (mass(0.) > 1.) {
            bool resolved=false;
            if constexpr (N == 41 || N == 131) {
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
        if constexpr (N == 41) z[i] = a + c*leaf(N,real);
        else if constexpr (N == 131) z[i] = a + c*(leaf(64, real)+leaf(67, [&](int j) {return real(64+j);}));
        else z[i] = a + c*pair_sum(0,n,real);
    }
}
}

#if defined(__AVX512F__)
#include <immintrin.h>
namespace {
template<class Term> inline __m512d grid_leaf(int n, const Term &term) {
    __m512d x[8]={};
    int j=0;
    for(;j<=n-8;j+=8) for(int l=0;l<8;l++) x[l]+=term(j+l);
    __m512d r=((x[0]+x[1])+(x[2]+x[3]))+((x[4]+x[5])+(x[6]+x[7]));
    for(;j<n;++j)r+=term(j);
    return r;
}
template<int N,class Term> inline __m512d grid_sum(const Term &term) {
    if constexpr (N==41) return grid_leaf(N,term);
    else return grid_leaf(64, term)+grid_leaf(67,[&](int j){return term(64+j);});
}

inline __m512d reciprocal(__m512d a){
    __m512d r=_mm512_rcp14_pd(a);
    r=r*(2.-a*r);
    return r*(2.-a*r);
}

template<int N>
void simd_boundary(int n, const double *tau, const double *w, double c, double top,
              int k, const double *grid, double *out, double *z) {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d tiny = _mm512_set1_pd(1.e-30);
    alignas(64) double numer[N];
    for(int j=0;j<N;++j)numer[j]=c*w[j]*square(tau[j]);
    int i=0;
    for(;i<=k-8;i+=8) {
        const __m512d a=_mm512_loadu_pd(grid+i);
        __m512d denom[N],distance[N],x=zero;
        for(int j=0;j<N;++j){
            __m512d d=a-tau[j],dn=d/tau[j];
            denom[j]=d*d;
            distance[j]=dn*dn;
            x=_mm512_max_pd(x,numer[j]-denom[j]);
        }
        const auto mass=[&](__m512d b){
            return c*grid_sum<N>([&](int j){
                __m512d bn=b/tau[j];
                return w[j]/_mm512_max_pd(distance[j]+bn*bn,tiny);
            });
        };
        auto active=_mm512_cmp_pd_mask(mass(zero),_mm512_set1_pd(1.),_CMP_GT_OQ);
        __m512d b=_mm512_max_pd(a*1.e-13,_mm512_set1_pd(1.e-16));
        if(active){
            for(int it=0;it<8;it++){
                __m512d sum=zero,der=zero;
                for(int j=0;j<N;j++){
                    __m512d r=reciprocal(denom[j]+x);
                    __m512d p=numer[j]*r;
                    sum+=p;
                    der+=p*r;
                }
                __m512d step=sum*(sum-1.)/der;
                x+=step;
                if(!(active&_mm512_cmp_pd_mask(_mm512_abs_pd(step),x*1.e-6,_CMP_GE_OQ))) break;
            }
            __m512d hint=_mm512_sqrt_pd(_mm512_max_pd(x,zero));
            __m512d lo=b,hi=_mm512_max_pd(_mm512_set1_pd(top),2.*b);
            for(int it=0;it<34;it++){
                __m512d mid=_mm512_sqrt_pd(lo)*_mm512_sqrt_pd(hi);
                auto mask=_mm512_cmp_pd_mask(mid,hint,_CMP_LT_OQ);
                lo=_mm512_mask_mov_pd(lo,mask,mid);
                hi=_mm512_mask_mov_pd(hi,~mask,mid);
            }
            auto cert=_mm512_cmp_pd_mask(mass(lo),_mm512_set1_pd(1.),_CMP_GT_OQ)&
                      _mm512_cmp_pd_mask(mass(hi),_mm512_set1_pd(1.),_CMP_LE_OQ);
            if(active & ~cert){
                boundary<N>(n,tau,w,c,top,8,grid+i,out+i,z+i);
                continue;
            }
            b=_mm512_mask_mov_pd(b,active,_mm512_sqrt_pd(lo)*_mm512_sqrt_pd(hi));
        }
        __m512d v=grid_sum<N>([&](int j){
            const __m512d d=a-tau[j],s=_mm512_max_pd(_mm512_abs_pd(d),b),ds=d/s,bs=b/s;
            return w[j]*(tau[j]*((a/s)*ds+bs*bs)/(ds*ds+bs*bs));
        });
        _mm512_storeu_pd(z+i,a+c*v);
        _mm512_storeu_pd(out+i,b);
    }
    if(i<k)boundary<N>(n,tau,w,c,top,k-i,grid+i,out+i,z+i);
}
}
#else
#define simd_boundary boundary
#endif

extern "C" void solve_boundary(int n, const double *tau, const double *w,
                               double c, double top, int k, const double *grid,
                               double *out, double *z) {
    if (n == 41) simd_boundary<41>(n,tau,w,c,top,k,grid,out,z);
    else if (n == 131) simd_boundary<131>(n,tau,w,c,top,k,grid,out,z);
    else boundary<0>(n,tau,w,c,top,k,grid,out,z);
}
