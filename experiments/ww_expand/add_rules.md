# Twenty checkpoint averages

Within each checkpoint, estimator and projection set, use each matrix once. KQ pools K and Q before averaging. The block set pools all available attention and feed-forward projections. MLE and Slope-MP have separate fit masks. No candidate uses perplexity to select weights.

Let `a` be fitted α, `k` the fitted tail count, `M ≤ N` the matrix dimensions, `D` the KS distance and `c = 1/(D + 0.02)`. The confidence score is a fit-quality heuristic. Effective rank `r` is the source value of exp(entropy) for normalized squared singular values. The earlier archives use WeightWatcher's entropy convention. Define `E_w(x) = Σ(w x)/Σw` over valid fits and `E(x)` as the equal-weight mean.

| Earlier name | Column | Rule |
|---|---|---|
| Tail k/N | `alpha_k_over_N` | E_w(a), w = k/N |
| Confidence + tail | `alpha_C_k_over_M` | E_w(a), w = c k/M |
| Inverse KS | `alpha_inverse_ks` | E_w(a), w = 1/D |
| Effective rank | `rank_alpha` | E_w(a), w = r |
| ERWAM | `alpha_erwam` | E_w(a), frozen rank weights below |
| Arithmetic | `mean_alpha` | E(a) |
| Tail k/M | `alpha_k_over_M` | E_w(a), w = k/M |
| Root tail | `alpha_root_tail` | E_w(a), w = √(k/N) |
| Regularized KS | `alpha_C` | E_w(a), w = c |
| Confidence x k/N | `alpha_C_k_over_N` | E_w(a), w = c k/N |
| Confidence x sqrt k | `alpha_T` | E_w(a), w = c √k |
| Precision proxy | `alpha_precision` | E_w(a), w = k/(a−1)² |
| Relative rank | `alpha_relative_rank` | E_w(a), w = r/M |
| Root rank | `alpha_root_rank` | E_w(a), w = √r |
| Confidence x rank | `alpha_C_rank` | E_w(a), w = c r |
| RG geometric | `alpha_geometric` | exp(E(log a)) |
| Shifted geometric | `alpha_shifted_geometric` | 1 + exp(E(log(a−1))) |
| Harmonic | `alpha_harmonic` | 1/E(1/a) |
| Shifted harmonic | `alpha_shifted_harmonic` | 1 + 1/E(1/(a−1)) |
| Tail geometric | `alpha_tail_geometric` | exp(E_w(log a)), w = k/N |

ERWAM sorts all matrices by decreasing effective rank, breaking ties by ascending native role then block number. It transfers the frozen 36-position Shakespeare profile by linearly interpolating its cumulative mass at equal quantile boundaries for the current matrix count and differencing adjacent values. The coefficients are embedded in `add_rules.py`.

After assigning rank positions, drop failed fits and renormalize all weights over the valid subset. All 20 entries are missing if `valid = 0`. Use `valid`, `total`, `coverage` and `complete` to check support. For inverse KS, if any valid fit has D = 0, the limiting average gives equal weight to those zero-distance fits alone.

The precision proxy mechanically favors smaller α at fixed k. Several rules coincide for equal matrix dimensions. The extra `dilation_alpha` and `shifted_harmonic_pi` columns use c √k weights and are outside this historical set.
