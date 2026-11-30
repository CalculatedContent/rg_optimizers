/* WeightWatcher 0.7.7 standard continuous fit, for sorted positive samples with N>=26.
   The validating Python driver compares fits with the published strict-six adapter.
   Compile as a shared library with a C99 compiler. */
#include <math.h>
#include <stddef.h>
typedef struct { double a, D, xmin; int k, removed; } Fit;

static Fit fit(const double *x, const double *logs, int n) {
    Fit best = {.D = 2.};
    double sum = 0.;
    for (int i = n - 1; i >= 0; --i) {
        sum += logs[i];
        const int k = n - i;
        if (k == 1) continue;
        const double alpha = 1. + k / (sum - k * logs[i]);
        double dist = 0.;
        for (int j = i; j < n; ++j) {
            double err = fabs(1. - exp((1. - alpha) * (logs[j] - logs[i])) - (double)(j-i) / k);
            if (err > dist) dist = err;
            /* For an xmin whose current distance already exceeds the incumbent,
               omitted remaining points cannot change the minimum. */
            if (dist > best.D) break;
        }
        if (dist <= best.D) {
            best.a=alpha; best.D=dist; best.k=k; best.xmin=x[i];
        }
    }
    return best;
}
void evaluate(const double *x, int n, Fit *raw, Fit *strict) {
    double logs[n];
    for(int j=0;j<n;++j) logs[j]=log(x[j]);
    *raw=fit(x,logs,n); *strict=*raw;
    for(int m=2;m<=6;++m) {
        Fit candidate=fit(x,logs,n-m);
        if(candidate.a+1.<raw->a) {candidate.removed=m; *strict=candidate; break;}
        if(candidate.a<=2.) break;
    }
}
