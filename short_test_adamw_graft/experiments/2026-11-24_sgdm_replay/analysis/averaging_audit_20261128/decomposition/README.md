# Why the SGDM Shakespeare model-average alpha rises after 8,000 updates

## Main finding

The increase is driven primarily by changes in fitted layer alpha, including
large changes in the fitted tail region. The changing confidence/tail weights
partly suppress the increase. Embeddings do not explain it, and no single-layer
deletion eliminates it.

This is a diagnostic of the original five-seed SGDM cohort. It performs **zero
training updates and zero new spectral fits**. It neither changes the primary
estimator nor selects an averaging rule to obtain alpha=2.

## Sources and estimator

Repository: `CalculatedContent/rg_optimizers`.

Immutable archive commit: `23ba932c01d63653985c28ef9df5ef3804ee4297`.

Experiment: `short_test_adamw_graft/experiments/2026-11-24_sgdm_replay`.

Training run: https://github.com/CalculatedContent/rg_optimizers/actions/runs/45386899611

Five seeds 1340–1344 each have 41 measurements and 18 unique matrices. All 3,690
matrix fits are included. The tied token/output embedding counts once. Each
matrix uses its ordinary fitted alpha and weight `sqrt(num_pl_spikes)/(D+0.02)`;
the weights are normalized within each seed/model. No extra matrix-size factor
or WeightWatcher `alpha_weighted` field is used. Seeds receive equal weight.

The script verifies the five original result JSON files against their archived
Git blob hashes before computing any statistic.

All confidence intervals below are 95% Student-t intervals across five seed
statistics, with four degrees of freedom. Layer dispersion is a different
quantity and is not used as seed uncertainty. The 8k comparison was chosen after
viewing the trajectory; these are exploratory diagnostics, not a new
prespecified hypothesis test or multiplicity-adjusted inference.

## Exact decomposition

Write the original model mean as `A_t = sum(p_l,t * alpha_l,t)`, with normalized
weights `p`. Its two-time-point change has the exact symmetric decomposition

```
Delta A = sum(mean(p_8k,p_20k) * Delta alpha)
        + sum(mean(alpha_8k,alpha_20k) * Delta p).
```

| Quantity | Mean ± 95% CI half-width |
|---|---:|
| Original alpha at 8k | 1.974114 ± 0.046436 |
| Original alpha at 20k | 2.213622 ± 0.086760 |
| Paired increase | +0.239508 ± 0.099290 |
| Fitted-alpha-change component | +0.305391 ± 0.122965 |
| Reweighting component | −0.065883 ± 0.035969 |

All five seeds have positive fitted-alpha changes and negative symmetric
reweighting components. Holding each seed's 8k weights fixed while substituting
the 20k fitted alphas gives **2.404893 ± 0.134124**, higher than the original 20k
mean. Freezing those weights therefore does not explain away the upward drift.

The decomposition is arithmetic, not causal. Alpha, tail size, KS distance, and
cutoff come from the same fits and can change together. An asymmetric decomposition
gives a different allocation of their interaction; the symmetric decomposition
averages the two orders. The total observed change is invariant.

For layer/family attribution we additionally decompose `p*(alpha-2)`. This changes
individual reweighting attributions but leaves the total reweighting term
unchanged because `sum(Delta p)=0`. The CSV files retain both raw and centered
decompositions. The table below concerns the change in weighted departure from2.

| Layer (human block numbers start at1) | Contribution to increase ± 95% CI | Seeds with positive contribution |
|---|---:|---:|
| Block2 MLP expansion | +0.065301 ± 0.020178 | 5/5 |
| Block2 QKV | +0.057414 ± 0.020662 | 5/5 |
| Block3 MLP expansion | +0.052742 ± 0.024222 | 5/5 |
| Block1 attention output | +0.052712 ± 0.049987 | 5/5 |

The first three layers illustrate the changing fitted support. Values below are
arithmetic means of the same layer's fit across seeds, not new model averages.

| Layer | Alpha:8k →20k | Tail eigenvalues:8k →20k | Fitted log10 span:8k →20k |
|---|---:|---:|---:|
| Block2 MLP expansion | 1.800 →3.903 | 99.6 →13.6 | 1.772 →0.671 decades |
| Block2 QKV | 1.808 →3.461 | 93.0 →14.8 | 1.738 →0.659 decades |
| Block3 MLP expansion | 2.149 →3.729 | 81.0 →13.0 | 1.540 →0.646 decades |

Their fitted cutoffs move upward, so the later estimates describe much smaller
upper tails. A changed fitted alpha therefore does not by itself demonstrate a
uniform change in the same spectral region. Distinguishing genuine changes in
the spectra from cutoff/fit instability requires further fit diagnostics.

## A narrow-tail outlier has appreciable influence

Block1 attention output has alpha>6 in **all five** 20k fits. The five tails
contain only7–15 eigenvalues and span0.097–0.236 decades. The mean fitted alpha is
8.492, compared with5.755 at8k.

The most extreme case is seed1340 at20k:

- Fitted alpha:13.568183.
- Tail count:7.
- xmin:3.662069; xmax:4.578353—a range of only a factor1.25.
- KS distance D:0.129867.
- Normalized model weight:1.414%.
- Original seed model mean:2.239421.
- Leave-that-matrix-out seed mean:2.076930, a difference of0.162490.

This fit's `success` status means the fitting routine returned a result; it does
not establish a reliable power law over an extensive scale range. A small
confidence weight can still have appreciable influence when multiplied by a
large alpha. This example motivates inspecting tail support before selecting a
different aggregator; it does not authorize silently deleting the fit.

## Heterogeneity and cancellation

| Diagnostic | 8k | 20k |
|---|---:|---:|
| Weight on alpha<2 layers | 67.95% | 68.12% |
| Sum positive weighted departures from2 | +0.243334 | +0.512231 |
| Sum negative weighted departures from2 | −0.269220 | −0.298608 |
| Mean weighted within-model layer SD | 0.834061 | 1.290891 |
| Descriptive weight effective count,1/sum(p²) | 15.0409 | 13.6556 |

The model mean does not describe a typical layer approaching2. It combines
substantial weight below2 with a smaller group of high-alpha fits. The high-side
contribution grows while the low-side contribution becomes slightly more
negative. The weight effective count describes concentration of the averaging
weights; it is not a count of independent statistical replicates.

The embeddings' combined contribution to the change in weighted departure from2
is only **+0.000702**. Token and position contributions largely cancel. Excluding
both embeddings yields a 20k mean of **2.244056 ± 0.098487**, slightly higher than
the original mean.

## Sensitivity checks, not replacement estimators

| Diagnostic exclusion | Alpha at8k | Alpha at20k |
|---|---:|---:|
| None: primary estimator | 1.974114 | 2.213622 |
| Embeddings | 1.975916 | 2.244056 |
| Entire first transformer block | 1.784837 | 1.923632 |
| Fits with alpha>6 | 1.941261 | 2.069706 |
| Fits with fewer than10 tail eigenvalues | 1.974114 | 2.137514 |

These thresholds and exclusions are displayed to diagnose leverage, not to
select a preferred answer. Removing only one matrix never removes the positive
8k→20k mean change: across the18 leave-one-layer-out comparisons, the increase
ranges from+0.180206 to+0.291514. The full per-seed and per-layer tables preserve
all original observations and quantify each sensitivity.

## Reproduce

Install Python with SciPy, then run:

```bash
python decompose_sgdm_average.py --source /path/to/data/raw/sgdm/runs
```

`--source` must contain `seed_1340/sgdm/seed_1340/result.json` through seed1344,
downloaded from the immutable experiment above. The script verifies their Git
blob identities and writes CSV/JSON outputs only in its own directory.

## Outputs

- `summary.json`: provenance, estimator, exact model decomposition and confidence intervals.
- `layer_measurements.csv`: all3,690 original fits with normalized weights, contributions and leave-one-out statistics.
- `model_measurements.csv`: all205 model measurements and diagnostic sensitivities.
- `layer_endpoints_summary.csv`:2k,8k,20k layer statistics across seeds.
- `decomposition_per_seed_layer.csv`, `decomposition_per_layer_summary.csv`: exact layer attribution.
- `decomposition_per_seed_model.csv`: exact model changes and held-weight counterfactuals.
- `group_endpoints_per_seed.csv`, `group_endpoints_summary.csv`: family and block summaries.
- `group_decomposition_per_seed.csv`, `group_decomposition_summary.csv`: family and block attribution.
- `leave_one_out_drift.csv`: sensitivity of the time change to each matrix.
