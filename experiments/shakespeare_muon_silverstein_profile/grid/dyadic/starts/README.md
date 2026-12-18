# Where to start the Silverstein fit

The grid and the local solve answer different questions. The grid scores the entire set of population shapes using a chosen distance. Here we take **one winning grid shape**, hand it to the 0.9.3 optimizer and let all four parameters move. The original CDF residual and conditional-KS acceptance rule then determine which solutions survive. A grid minimum can land on an unresolved boundary after refinement.

### Protocol

Each method calls `WW_silverstein.fit_silverstein` at the pinned 0.9.3 revision in the parent directory. The complete spectrum goes into WeightWatcher. Its own rank filter removes values at or below 10⁻¹² times the largest eigenvalue, updates the effective aspect ratio and requires at least 20 resolved modes. A `small` record means insufficient resolution. The grid uses the original empirical spectrum, so the filtered fit and the grid seed can have different dimensions. All five single starts use the identical CDF objective with `local_search=False`, free α and no penalty.

| Method | Starting values |
|---|---|
| slope | WeightWatcher's built-in Slope-MP center |
| mle | WWFit on the resolved spectrum. Initialize α and tail fraction from the KS fit, scale from the mean of the excluded bulk (sample median if empty), and onset ratio from xmin divided by that scale. Clip to WW admissible bounds. This sample-to-population mapping is experimental. |
| AD | Full AD winner on the common 13,300-candidate grid |
| dyadic | Six logarithmic rank windows on the same grid |
| drop2 | Four larger logarithmic rank windows on the same grid |
| default | WW 0.9.3 with no overrides. Slope-MP plus up to eight one-coordinate perturbations, then upper-tenth conditional KS with cost as tiebreaker. |

Each solver follows the public CPU path in float64 with 52 bisections. The optional local accelerator substitutes the bisection primitive only. It checks for bitwise equality against NumPy on 18 forward calls spanning three aspect ratios, three exponents and both quadratures before use. GitHub can also run the pure NumPy implementation by leaving off `--fast`.

An `ok` record means WW returned a fit. `alpha_bound` marks WW's refusal within 10⁻⁵ of either α bound. `no_valid` includes failures to converge, low implied rank and unsupported tail scores. `slope_failed` means initialization failed. We retain these distinctions because a refusal does not by itself imply numerical instability. The `within_001_bound` column flags accepted solutions within 0.01 of the boundary as a separate sensitivity check. A resolved estimate can still be unreliable.

### Two cutoffs

- `onset` denotes population scale times onset ratio. This is the known quantity on the positive controls.
- `rank` is WW's integer proxy, round(population fraction × resolved dimension). `xmin` is the observed eigenvalue of that descending rank, including the threshold. Rank and xmin can differ dramatically between solutions with similar population onset. A truncated SVD uses this sample rank.
- `alpha0` through `ratio0` give the center after WW clipping. `raw_alpha` and `clipped` track WW's own processing. Explicit MLE inputs have already been clipped before that step.

### Comparisons

For each solution, recompute the full KS, AD per point and both joint scores at 130 population nodes with the 2,048-point bulk refinement. Verify that the upper-tenth conditional KS reproduces WW's reported value. Score each synthetic fit unchanged on its independently generated partner. Each of the two positive suites contains 16 replicated pairs for each of three designs. The null suite has 16 MP and 16 two-atom pairs. The rate of accepted fits on these nulls is a warning about specificity. It is not a calibrated false-positive rate.

We also choose among the **same five single-start results** by full AD (`poolAD`), six-window or four-window Joint AD (`pool6`, `pool4`), and WW's tail KS (`poolKS`). Resolve ties by optimization cost then name. Reject missing or infinite scores. These comparisons separate the effect of the criterion from the effect of initialization. The pools have more chances to return a fit. Neither training criterion nor success count proves generalization.

- `recovery.csv` gives success counts and conditional statistics on resolved controls. `hits` requires a population onset within 25% of truth. `joint_hits` also requires |Δα| ≤ 0.25 and |Δrank| ≤ 4. Unresolved cases contribute zero hits.
- `contrasts.csv` gives paired method-minus-baseline differences and descriptive 95% bootstrap intervals from 5,000 resamples within design. Error and held-out metrics require both methods to resolve. Hit contrasts use every positive replicate. No multiplicity correction.
- `refinement.csv` compares each grid seed to its own solution. Paired mean errors and test scores use only resolved rows. The two hit counts include every positive pair.
- `starts_*.csv.gz` contain the six raw methods. `control_fits.csv.gz` adds the pools on simulations. `pooled_choices.csv.gz` identifies each pool's selected source on trained matrices.
- `results.csv` excludes spectra below 20 modes, and `stability.csv` measures the spread across successful single starts with at least two solutions. Counts by model, K/Q, near-zero modes and atlas membership overlap. `close_to_2` uses |α − 2| ≤ 0.2 as a post-fit description.

### Reproduce

Run from `grid/` after restoring both JSON inputs and the common reduced-grid tables. Include the pinned WeightWatcher modules used by the parent workflow plus `WW_powerlaw.py` and `constants.py`. Install `powerlaw==2.0.0` alongside the parent dependencies. The Linux script uses a forked process pool.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/dyadic:$PYTHONPATH"
python dyadic/starts/start.py --workers 2 --with-default
python dyadic/starts/compare.py dyadic/starts/run-00-of-01.csv --keep all
```

For a parallel replay pass `--shard i --shards 10` for i = 0 through 9 and use all ten CSV paths in the comparison command. Each job flushes results after each fit and skips completed label–method pairs on restart. To reproduce only the controls and eight original Muon-control matrices from any complete sweep, use `--keep pilot` in the comparison command. To include the entire 392-matrix K/Q atlas, use `--keep atlas`.

### Single-start and default sensitivity

The complete sweep in `full/` counts 1,768 trained spectra and 128 control pairs. To make the full tables after running the fit jobs, use `python dyadic/starts/compare.py dyadic/starts/run-00-of-01.csv --keep all --folder dyadic/starts/full`, then `python dyadic/starts/designs.py dyadic/starts/full` and `python dyadic/starts/stability_summary.py dyadic/starts/full` from `grid/`. The last script computes the across-start comparison from the compressed fit values saved to twelve significant digits.

- `variation.csv` compares the range over five **single-start** solutions with the CDF objective and the same bounds. The eligible-count columns distinguish at least two successful fits from all five. The exponent and rank ranges can come from different pairs. A span of ten percent means a difference in selected count of at least one tenth of the original matrix dimension.
- `versus_default.csv` compares each seed or pool against the standard multistart on the same label. Report lost and gained fits alongside paired differences. Each real spectrum can contribute to multiple family or K/Q summaries. Model and checkpoint repetition preclude treating those counts as independent samples.
- An exponent that remains close across starts can coexist with a moving sample rank. The rank is obtained from the population fraction and the numerical fit dimension. The number of modes in the KS test is a separate quantity.

### Investigation of refused initializers

The unmodified default returned 1,476 fits among 1,617 matrices of dimension at least 20. The 151 smaller output layers in the 1,768-matrix panel remain marked `small`. Among eligible matrices, there were 41 exponent-bound refusals, 74 other invalid-start refusals and 26 Slope MP initialization failures. The four-window start returned 1,512 fits. It gained 56 cases and lost 20 against the default. The coverage improvement of 2.2 percentage points cannot establish the accuracy of the new fits.

All 26 failed initializers exhausted the Slope MP limit of 65 function evaluations on the lower-cost start. Thirteen had a more expensive converged alternative. When the limit rose to 130, each selected solution converged in 66–107 evaluations. A limit of 260 produced the same recorded exponents and counts. In two cases the recovered initializer nevertheless reached the upper bound. Numerical convergence and identification of a tail remain separate questions.

Of those 26 failures, 23 occurred on JEPA, including 11 keys or queries. Only nine of the 23 had any modes below the numerical threshold. These failures therefore need no hypothesis of rank collapse. The follow-up targets only the refused starts. It cannot establish how globally changing this limit would affect the already accepted fits.

From `grid/`, with the same inputs and environment as above, run the following. The first command instruments the two Slope MP starts in the local process. The second repeats the standard multistart Silverstein fit on those same 26 inputs, changing only the Slope MP evaluation limit. For the local accelerated replay, add `--fast` to the second command. The original results are preserved.

```sh
python dyadic/starts/inspect_seeds.py dyadic/starts/full
python dyadic/starts/retry_slope.py dyadic/starts/full
```

Read [slope_budgets.csv](full/slope_budgets.csv) for each start's cost, evaluations, optimality and exit status. The [downstream retries](full/retry_slope.csv) use rank and xmin as defined above. These retries are an experiment on the solver's stopping rule. They do not alter the WeightWatcher source.

With the 130-evaluation retry, Silverstein returned 25 of the 26 previously refused fits. All 23 JEPA cases and the two Modern-29M cases returned an estimate. The Muon hold010 validation-selected block 3 key still hit an exponent bound. A retry restricted to these specific failures would bring JEPA coverage from 362/386 (93.8%) to 385/386 (99.7%) and overall coverage from 1,476/1,617 (91.3%) to 1,501/1,617 (92.8%). The remaining JEPA refusal was an output projection that had already passed initialization before reaching a bound.

**The improved coverage does not establish that these fits describe the extreme tail.** For the 11 recovered JEPA K/Q observations, α ranged from 1.212 to 1.243. The median implied rank was 1,033 of 1,280 and median full-spectrum KS was 0.070. Yet the median conditional upper-tenth KS was 0.524, with a minimum of 0.439. The 117 originally accepted JEPA K/Q fits also had high median upper-tenth KS (0.472). The stopping rule explains why the initializer refused those 11 cases. It leaves the systematic upper-tail misfit unresolved.
