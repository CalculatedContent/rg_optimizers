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
