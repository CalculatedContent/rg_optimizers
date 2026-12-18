# How stable is the Silverstein cutoff across numerical solvers?

**A common starting point leaves substantial uncertainty about the cutoff.** Across 7,162 trained matrix–start combinations where all three solvers returned an accepted fit, the population onset differed by a factor of two or more in 1,023 (14.3%). The exponent spanned at least one unit in 818 (11.4%). In 257 of the 5,221 cases where the three exponents agreed within 0.10, the retained ranks still spanned at least 10% of the smaller matrix dimension.

The [full solver study](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50219674382) compares trust-region reflective (TRF), dogbox and L-BFGS-B using WeightWatcher 0.9.3. Within each triplet the input spectrum, starting coordinates, parameter bounds and soft-L1 CDF objective are identical. Stopping rules differ. Each start supplies a candidate for refinement. AD enters this comparison through the grid initialization or subsequent selection. See the [solver protocol](../README.md) and [starting vectors](../../starts/README.md).

## Trained matrices

The 1,768 trained spectra include 151 ten-mode classifiers ineligible for refinement. The remaining 1,617 spectra give 8,085 combinations of matrix and starting point. Initialization succeeded in 8,059. Solvers disagreed on whether to return a fit in 497. Among 524 K/Q spectra, 2,416 of 2,620 combinations had three accepted fits. Their population onsets differed twofold in 454 (18.8%) and their implied ranks spanned at least 10% of the dimension in 365 (15.1%). Starts on the same matrix and layers from the same checkpoint are dependent. [Sensitivity by family, role and start](sensitivity.csv) also reports two-solver comparisons.

To hold coverage fixed, the [matched analysis](all15.csv) uses 1,335 matrices where every one of the 15 combinations was accepted. Each count below measures disagreement **across solvers at one fixed start**. Difficult matrices with one or more refusals are excluded.

| Initial center | α span ≥ 1 | Rank span ≥ 10% | Population onset ratio ≥ 2 | Sample cutoff ratio ≥ 2 |
|---|---:|---:|---:|---:|
| Full AD | 21 (1.6%) | 103 | 43 | 114 |
| Slope-MP | 63 (4.7%) | 93 | 108 | 120 |
| Four logarithmic windows | 145 (10.9%) | 170 | 158 | 170 |
| Six logarithmic windows | 249 (18.7%) | 212 | 247 | 186 |
| MLE | 247 (18.5%) | 403 | 331 | 347 |

Full AD produced the fewest extreme exponent and onset disagreements. Slope-MP produced the fewest large rank disagreements. These counts describe stability. The trained matrices have no known true onset. On [Muon control final K1](muon.csv), the four-window start gave α from 1.173 to 2.244 and population onsets from 7.46 to 78.17. On [Muon hold010 best K2](examples.csv), even a common Slope-MP start gave ranks from 5 to 117 of 128.

## Controls distinguish initialization from selection

In [96 paired positive controls](start_control.csv), the four-window **initialization** yielded 90 onset hits with each solver. Requiring simultaneous recovery of onset, α and rank yielded 52 with L-BFGS-B and 50 each with TRF and dogbox. An onset hit requires a relative error of at most 25%. The simultaneous criterion also requires absolute exponent error ≤ 0.25 and absolute rank error ≤ 4. A refusal counts as a miss.

A separate [selection experiment](control_comparison.csv) chooses among the same 15 candidates for each control, using only training scores. Four-window Joint AD recovered all three targets 46/96 times, six-window Joint AD 49/96, full AD 45/96 and full KS 40/96. The six-window advantage over four windows was 3.1 percentage points with a [paired 95% interval](paired_contrasts.csv) from −4.2 to +10.4, using 5,000 resamples within six design cells. The [underlying selections](selected_controls.csv.gz) include CDF errors on a separate draw. These controls differ from the [64-seed overlap experiment](../../distorted/expanded/README.md).

At least one candidate survived on 28 of 32 [controls without a Pareto tail](no_tail.csv), including all 16 two-atom controls. A successful optimization alone provides little evidence that a power law exists.

## Reproduction and integrity

The [archive manifest](archive.csv) contains byte counts and SHA-256 digests. The audit reconciled all 28,440 solver records and 11,376 starting-point records across the 16 original shards and their aggregate. An [independent TRF replay](trf_replay.csv) agreed on all monitored outcomes for the 575 keys assigned to the same shard. Of 8,905 keys assigned to different shards, 24 changed status, 63 changed rank and 807 changed Slope-MP initial coordinates beyond tolerance. These comparisons do not establish a hardware cause. [Individual discrepancies](trf_differences.csv.gz) are retained.

Run the following from this folder with NumPy and pandas. The first command uses the archived solver tables in this directory and the [matrix metadata](../../out/matrices_AD.csv). The optional second command verifies the original downloaded ZIPs named in the manifest and regenerates the replay tables. For new fits use the [full 16-shard instructions](../README.md#reproduce).

```sh
python measure.py
python audit.py /path/to/paired-starts-and-solvers.zip --shards /path/to/shard-directory
```
