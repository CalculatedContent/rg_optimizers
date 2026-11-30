# Can upper-end clipping change which tail a fit describes?

The experiment separates three questions. Does WeightWatcher's strict-six procedure trim a spectrum with no planted modes? Does it recover planted modes? Can trimming divert a fit from a genuine upper tail to a broader part of the spectrum? We generated independent spectra with known distributions and refit each spectrum before and after clipping. These controls use no trained weights.

## Results

Each row below summarizes 3,000 independent spectra. “Newly below two” counts cases in which the raw exponent was at least two and the strict-six exponent was below two. Percentages use all spectra in the stated condition.

| Spectrum | N | Original population | Clipping accepted | Newly below two |
|---|---:|---|---:|---:|
| One Pareto slope | 128 | α=2.2 | 5 (0.17%) | 0 |
| One Pareto slope | 128 | α=3 | 12 (0.40%) | 0 |
| One Pareto slope | 128 | α=4 | 26 (0.87%) | 0 |
| One Pareto slope | 128 | α=6 | 43 (1.43%) | 0 |
| Two contiguous slopes | 64 | α=1.6 below one; α=4 above one | 178 (5.93%) | 166 (5.53%) |
| Two contiguous slopes | 128 | Same | 286 (9.53%) | 284 (9.47%) |
| Two detached modes | 128 | α=2.2 core | 0 | 0 |
| Six detached modes | 128 | α=2.2 core | 25 (0.83%) | 20 (0.67%) |
| Six detached modes | 64 | α=2.2 core | 203 (6.77%) | 190 (6.33%) |

**A pure power law can trigger clipping.** In the ten no-finger Pareto settings, 314 of 30,000 spectra triggered the rule. Every one of those 314 fits ended closer to the known exponent after clipping. In this experiment, falsely calling ordinary samples “fingers” and worsening the numerical exponent were different outcomes. None of the 30,000 changed from a raw estimate at or above two to a clipped one below two. Sampling uncertainty alone put the raw estimate below two in 104 of 3,000 spectra at N=128 and true α=2.2.

**A real change of slope can mimic a removable finger.** In the two-regime N=128 case, no artificial gap or detached mode existed. In 218 fits the raw cutoff lay within the true α=4 upper regime, but clipping moved it below the breakpoint and gave an exponent below two. Among those 218 cases, the median raw exponent was 4.58 on 17 observations; the median clipped exponent was 1.65 on 126. Trial 31 gives a concrete example: clipping two values shifted the estimate from 4.917 (13 values, KS 0.0672) to 1.666 (126 values, KS 0.0893). Across all 3,000 trials, **284 newly crossed below two** (9.47%; Wilson 95% interval 8.47%–10.57%). The untrimmed fit already lay below two in 2,676 other trials because the KS cutoff search often selected the broad regime in the first place. The relevant “truth” depends on whether the target is the extreme upper tail or the broader distribution.

**A genuine gap need not trigger clipping.** Two planted modes never triggered the rule across the four size/slope combinations. Six such modes sometimes did, but every accepted change removed only two to four values. None recovered all six. Even a large gap can flatten the raw fit; this heuristic seeks an exponent drop, and does not test for a gap. The results apply to the particular insertion mechanism below.

## Generating mechanisms

* A pure spectrum consists of N independent, continuous Pareto values with lower bound one and density proportional to x raised to −α. We used α=2.05, 2.2, 3, 4, and 6 at N=64 and N=128. Each case uses its own random stream.
* A detached spectrum consists of N−m pure Pareto core values and m independent values from a steeper Pareto (α=7) whose lower bound equals **five times the realized core maximum**. We used m=2 and 6, and core α=2.2 and 4. The definition guarantees separation and conditions the implanted group on the sampled core. A conventional random spike model can behave differently.
* A two-regime spectrum has a continuous survival function, crosses its breakpoint at x=1, and has positive density immediately on both sides. Below one the survival follows exponent α−1=0.6 with minimum x=(1/8)^(1/0.6); above one it equals (1/8)x^(−3). Thus the genuine asymptotic density exponent is 4. The probability of an upper-regime draw is 1/8. The density can jump at the breakpoint; the model has no empty interval or detached modes.

Strict-six replicates WeightWatcher 0.7.7's internal rule on these inputs. For each candidate it removes the uppermost two through six observations, reselects the lower cutoff by minimizing KS distance, and accepts the first exponent more than one below the raw exponent. A candidate at or below two terminates the search after that acceptance test. Diagnostic KS values concern different fitted intervals and do not constitute a hypothesis test. The simulation's Monte Carlo intervals reflect only sampling in the specified design. It does not estimate a false-discovery rate for real neural-network spectra, and the twenty settings cover a limited family of examples.

## Reproduce

Use Python with NumPy, pandas, the Shakespeare experiment's pinned WeightWatcher environment, and a C99 compiler. Supply the directory with the study's [original strict-six adapter](https://github.com/CalculatedContent/rg_optimizers/blob/5c1a6de32c8850a0dfbc255ecfeb9a540816c852/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/single_checkpoint/adapter.py). From this directory run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python simulate.py --adapter-dir /path/to/adapter_directory --out results
```

The C implementation uses the same continuous Pareto MLE, all admissible lower cutoffs, the same empirical CDF and the same acceptance order. It applies only when all eligible spectra stay above the package's small-N branch (here at least 58 values). The Python driver checks the first three replications of each setting plus the first occurrence of each distinct removal count/crossing outcome against the original package. Across 117 such spectra, raw and strict α, KS distance, and lower cutoff matched within relative tolerance 1e−9 or absolute tolerance 1e−11, and tail counts/removal counts matched exactly. The check verifies comparability for these controls, not for untested library options or tied/degenerate inputs.

The complete 60,000-fit run took 7.9 seconds after imports on this machine, including validation, summaries and compressed output. `trials.csv.gz` records each sample's raw/strict fit and observed regime counts. `summary.csv` contains all twenty settings and per-setting Wilson intervals. `provenance.json` records versions, seed and runtime.
