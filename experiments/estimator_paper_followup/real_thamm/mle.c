/* Exhaustive powerlaw 1.5 continuous xmin search. The upper endpoint
   conditions the CDF. The alpha likelihood is the ordinary Pareto law.
   Return the zero-based sorted index of the chosen lower threshold. */
#include <math.h>
#include <stddef.h>

static inline double delta(const double *logx, int i, int j,
                           double rate, double inv, double invk) {
    const double cdf = (1.0 - exp(rate * (logx[i] - logx[j]))) * inv;
    return fabs(cdf - (j-i) * invk);
}

int mle_index(const double *x, const double *logx, int n) {
    int winner = -1, hi = n-1;
    while (hi > 0 && x[hi-1]==x[hi]) --hi;
    double best = INFINITY, sum = 0.0;
    for (int i = hi-1; i >= 0; --i) {
        const int k = n - i;
        /* r_i = sum_{j>=i} log(x_j / x_i). */
        sum += (k-1) * (logx[i+1] - logx[i]);
        if ((i && x[i]==x[i-1]) || !(sum>0)) continue;
        const double invk = 1.0/k;
        double d = (n-hi) * invk;  /* Left CDF at xmax. */
        if (d > best) continue;
        const double rate = k/sum;
        const double norm = 1.0 - exp(rate * (logx[i] - logx[hi]));
        if (!(norm > 0.0)) continue;
        const double inv = 1.0/norm;
        /* If any point already exceeds best, this xmin cannot win. */
        if (k >= 64) {
            for (int j = i+(k >> 4); j < hi; j += (k >> 4)) {
                if (x[j]!=x[j-1]) {
                    double e = delta(logx,i,j,rate,inv,invk);
                    if (e > d) d = e;
                    if (d > best) break;
                }
            }
        }
        if (d > best) continue;
        for (int j = i+1; j < hi; ++j) {
            if (x[j]==x[j-1]) continue;
            double e = delta(logx,i,j,rate,inv,invk);
            if (e > d) d = e;
            if (d > best) break;
        }
        /* Reverse scan, so the smallest xmin wins an exact tie. */
        if (d <= best) { best = d; winner = i; }
    }
    return winner;
}
