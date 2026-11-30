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
/* For studentized descriptive scales and empirical-tail calibration. Input is sorted. */
static Fit at_index(const double *x,int n,int index) {
    double logsum=0., logmin=log(x[index]); int k=n-index;
    for(int j=index;j<n;++j) logsum+=log(x[j])-logmin;
    double a=1.+k/logsum, d=0.;
    for(int j=index;j<n;++j) {
        double diff=fabs(1.-exp((1.-a)*(log(x[j])-logmin))-(double)(j-index)/k);
        if (diff>d) d=diff;
    }
    Fit r={.a=a,.D=d,.xmin=x[index],.k=k,.removed=0}; return r;
}
void statistics(const double *x, int n, int rows, int fixed_k, double *out) {
    for(int i=0;i<rows;++i) {
        const double *s=x+i*n; double *y=out+i*12;
        Fit raw, clipped; evaluate(s,n,&raw,&clipped);
        Fit restored=clipped.removed?at_index(s,n,n-clipped.k-clipped.removed):raw;
        Fit fixed=at_index(s,n,n-fixed_k);
        y[0]=raw.D; y[1]=raw.D*sqrt(raw.k); y[2]=clipped.D; y[3]=clipped.D*sqrt(clipped.k);
        y[4]=restored.D; y[5]=restored.D*sqrt(restored.k);
        y[6]=raw.a-clipped.a; y[7]=clipped.removed; y[8]=raw.k; y[9]=clipped.k;
        y[10]=fixed.D; y[11]=restored.D-raw.D;
    }
}
