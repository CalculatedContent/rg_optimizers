# How ClipXMax changes a fitted exponent

**WeightWatcher searches for a decrease in the exponent.** Version 0.7.7 first selects the raw lower cutoff that minimizes the KS distance. For each candidate upper-tail deletion, it fits a new lower cutoff to the remaining eigenvalues. It accepts the first candidate whose exponent drops by **more than one** from the raw fit. It checks this acceptance condition before checking the stopping condition at α ≤ 2. An accepted exponent can therefore fall below two. The extra three fits at the end only produce log messages. [Acceptance and stopping rules](https://github.com/CalculatedContent/WeightWatcher/blob/28dcb9700f7d9dce0888daafa6b3ffc5b92add91/weightwatcher/RMT_Util.py#L1002-L1073) · [Fit and cutoff selection](https://github.com/CalculatedContent/WeightWatcher/blob/28dcb9700f7d9dce0888daafa6b3ffc5b92add91/weightwatcher/WW_powerlaw.py#L32-L92)

**The study caps actual removals at six.** The inner loop starts at two and excludes its upper bound. An upper bound of seven tests removal counts 2 through 6. On acceptance, the package reports one fewer than the number physically removed. The public wrapper resets a cap smaller than half the original eigenvalue count to the default of ten. Consequently, public `max_fingers=6` can test 2 through 9 for these matrices. The published adapter verifies the removal count from the fit object. The default analysis itself leaves finger correction turned off. The four relevant source files match the installed PyPI 0.7.7 wheel byte for byte. [Public wrapper](https://github.com/CalculatedContent/WeightWatcher/blob/28dcb9700f7d9dce0888daafa6b3ffc5b92add91/weightwatcher/weightwatcher.py#L4275-L4285) · [Study adapter](https://github.com/CalculatedContent/rg_optimizers/blob/b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/adapter.py)

**The feature targets unusually steep upper tails.** Martin proposed that a few extreme eigenvalues can obscure a broader power-law fit, particularly when a truncated tail is too sparsely sampled to fit reliably. The implementation tests for an exponent drop. It does not fit that truncated model, prove that the discarded values are outliers, or require the KS distance to improve. Screening first for raw α > 6 adds another selection on a high estimated exponent. [Feature announcement and original motivation](https://calculatedcontent.com/2023/03/21/weightwatcher-advanced-features-fix_fingers/)

## Two fixed-cutoff controls

Both controls hold the raw lower cutoff fixed. Let the raw fitted tail have `k` values and let strict-six remove its largest `r`. Ordinary deletion applies the same unbounded Pareto estimator to the retained values. Removing the largest logarithms reduces their mean, so this estimate can only increase. For a second control, treat the `r` discarded values as right-censored at the largest retained value `u`. With `x0` equal to the raw lower cutoff, the Type-II estimate is

```text
alpha = 1 + (k-r) / (sum_retained log(x/x0) + r log(u/x0)).
```

This likelihood uses the information that all discarded values exceeded `u`. The comparison reuses the removal count selected by ClipXMax and assumes a common Pareto tail above the cutoff. One SGDM observation retained only the cutoff itself, making the fixed-cutoff estimates undefined. No observation in this archive uses WeightWatcher's special small-matrix fitter.

## What the controls show

The five common saved steps are 20k, 40k, 60k, 80k and 100k. Five seeds contribute 18 matrix spectra per optimizer at each step. Among fits that accepted any clipping, reselecting the lower cutoff took α from above two to below two for **136 of 183** SGDM fits and **60 of 187** modified AdamW fits. Neither fixed-cutoff control crossed two in any of the 182 identifiable SGDM or 187 modified AdamW fits. Median changes for ordinary deletion, censoring and full strict-six were +1.710, +0.277 and −1.721 in SGDM and +3.463, +0.432 and −2.227 in modified AdamW.

| Common-grid observations with raw α > 6 | SGDM | Modified AdamW |
|---|---:|---:|
| High raw α among all 450 observations per optimizer | 21 | 55 |
| Accepted strict-six removal | 20 | 51 |
| Strict-six result below six | 20 / 20 | 48 / 51 |
| Fixed-cutoff censored result below six | 0 / 19 | 1 / 51 |
| Lower KS distance on the trimmed fit than the raw fit | 1 / 20 | 0 / 51 |
| Median trimmed minus raw KS distance, accepted fits | +0.0349 | +0.0405 |
| Median intact KS increase at the strict lower cutoff, accepted fits | +0.0336 | +0.0262 |
| At least 3× the retained raw count and intact KS increase ≤ 0.01 | 2 / 20 | 5 / 51 |

Ordinary and clipped KS distances refer to different samples and fitted ranges. On the intact spectrum, the raw cutoff already minimizes KS. The meaningful comparison is how closely a broader candidate approaches that minimum. A direct search over intact candidates with at least 3× the raw count found a candidate within 0.01 of the raw KS for 2 of 20 accepted high-α SGDM fits and 6 of 51 modified AdamW fits. The alternative search uses the same spectrum and cannot validate a power law. The same layers recur over time in each seed.

## Reproduce

In a checkout of this results branch, run these commands from the parent `trajectories/` directory. The trajectory package pins the tested CPU environment. Pass the path to this script if you saved it separately. The first command rebuilds the intact alternate-cutoff audit without training.

```sh
python -m pip install -r requirements.txt
python single_checkpoint/audit_spectra.py --source . --all-checkpoints --output /tmp/candidate_audit_all.csv
python clipping_mechanism/method/audit_method.py spectra.zip /tmp/candidate_audit_all.csv /tmp/clip_controls
```

The second script reconstructs all 1,800 raw fits from the saved spectra, checks the archived lower cutoffs, exponents and distances, and writes `per_matrix_controls.csv` and `summary.csv`. The summary distinguishes the five common checkpoints, optimizer-specific perplexity minima, and four later common checkpoints. [Input spectra and original fit tables](https://github.com/CalculatedContent/rg_optimizers/tree/b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories)
