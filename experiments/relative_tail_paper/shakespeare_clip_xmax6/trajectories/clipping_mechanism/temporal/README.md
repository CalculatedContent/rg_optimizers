# Why the fitted Shakespeare exponent jumps at 21,000 updates

The first block's attention QKV matrix switches between two competing lower cutoffs. In Shakespeare SGDM seed 1342, the raw fit selected 124 of 128 eigenvalues at 20,500 updates, 19 at 21,000, and 124 again at 21,500. The corresponding exponents were 1.3991, 3.0014 and 1.3997. A 1,500-update replay recovered the complete 128-value spectra to examine the switch directly.

## Fit each complete spectrum

The cutoff search minimizes the Kolmogorov–Smirnov distance D over lower cutoffs. The table compares two fixed *ranks* on each complete spectrum. Fixing a rank keeps the support count constant across times while its cutoff value is allowed to follow the changing weights.

| Updates | Raw best k | Raw α | D at k = 19 | D at k = 124 | Difference, short minus broad |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 124 | 1.3993 | 0.082472 | 0.079265 | +0.003207 |
| 20,500 | 124 | 1.3991 | 0.081445 | 0.079853 | +0.001593 |
| 21,000 | 19 | 3.0014 | 0.079381 | 0.080067 | −0.000686 |
| 21,500 | 124 | 1.3997 | 0.085190 | 0.079910 | +0.005280 |

Small changes in the spectrum reversed the ordering of the two candidate cutoffs. Between 20,500 and 21,000 updates, the median absolute change between eigenvalues of the same rank was 0.186%, the 90th percentile was 0.385%, and the maximum was 0.811%. The largest eigenvalue rose 0.175%. The ratio of the two largest eigenvalues changed from 1.56861 to 1.56643. The weight matrix changed by 1.458% and its uncentered Gram matrix changed by 0.713%, each measured by the Frobenius norm relative to its starting norm. The distance between the two complete empirical spectral CDFs was 1/128. On the return to the broad solution, between 21,000 and 21,500 updates, the median and maximum rank-wise changes were 0.140% and 0.710%.

The finer samples resolve more switches. Across 31 replayed spectra measured every 50 updates, the global optimum chose either 19 or 124 eigenvalues at every observation, changing eight times. On the eight adjacent samples that changed branch, the median rank-wise change ranged from 0.051% to 0.067%. Every individual eigenvalue changed by less than 0.40% on each such pair. These intermediate matrices come from the verified trajectory replay; the historical experiment recorded uncorrected fit summaries only every 500 updates.

## Change one fitting choice at a time

The 21,000-update spectrum separates the effects of the lower cutoff and removal of the two largest eigenvalues. We evaluated the same two lower thresholds before and after removing the two largest eigenvalues.

| Lower threshold | Top values removed | Retained k | α | D |
| --- | ---: | ---: | ---: | ---: |
| 9.218728 | 0 | 19 | 3.0014 | 0.079381 |
| 0.058044 | 0 | 124 | 1.3997 | 0.080067 |
| 9.218728 | 2 | 17 | 4.0966 | 0.175925 |
| 0.058044 | 2 | 122 | 1.4120 | 0.080570 |

Changing the lower threshold while keeping every eigenvalue lowered the exponent from 3.0014 to 1.3997. At either fixed lower threshold, deleting two upper values *raised* the exponent. Strict-six refitting changes both choices and returns 1.4120. In this matrix the change in lower threshold accounts for the large reduction; the two deletions by themselves cannot produce it. The scores describe agreement on two different supports, so their closeness does not establish a single true power law or identify defective upper eigenvalues.

## Recover the measurements

The archive contains the model, SGDM momentum, progress history, and the training minibatch and global RNG states at 20,000 updates. We checked the archive's SHA-256 and the frozen run identity, restored all states, and executed the original float32 one-thread CPU updates. The code sampled weights without consuming training random numbers. Original evaluations checked the validation and test losses at four checkpoints. The replay took 104 seconds through the final evaluation on this machine.

All 72 layer/checkpoint pairs reproduced their recorded k and N. Across these pairs the largest absolute differences were 0.000001772 in α and 0.000000121 in D. The largest absolute error was 0.000000030 for test cross-entropy and 0.000000017 for validation cross-entropy. The tests establish a numerical reproduction. The source archive is identified by its byte hash `f4e3714a41e2ae66f1ea5801e0954e0657606d34df3872a11fe5d90cc49d822b`. [Original 20k checkpoint](https://github.com/CalculatedContent/rg_optimizers/blob/23ba932c01d63653985c28ef9df5ef3804ee4297/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay/runs/seed_1342/checkpoints.zip) · [Frozen continuation source](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k)

For a small offline reproduction, run the following command beside `qkv_spectra_50.npz` (38 KB). It requires NumPy, compares every eligible rank, prints the four archived-checkpoint results, and writes the four controlled fits.

```sh
python inspect_qkv.py
```

The full analysis includes `replay_branch.py` for checkpoint restoration, `check_profiles.py` for comparison with the unmodified WeightWatcher 0.7.7 fit, `qkv_profiles.csv` and `qkv_cutoff_candidates.csv.gz` for all 31 complete candidate sweeps, and `spectrum_changes.csv` for rank, gap, Gram, and weight differences. The short offline spectrum file has SHA-256 `8e6203ca1a24412de8c44954199e4596a02d3ede04cead9b2d1f11dcd3a54905`.

### Optional fresh replay from the 20k training checkpoint

The supplied 38 KB spectrum file is sufficient for the NumPy-only check above. To reconstruct every spectrum again from the original trained weights, use Python 3.12.14 and the CPU packages recorded by the frozen experiment. The commands take place in this folder. The optional replay downloads the original seed checkpoint archive and the frozen study input archive only after the user runs the command. Both URLs specify immutable commits, and the runner verifies the SHA-256 digests before use. The input archive supplies the original contiguous Shakespeare text.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python -m pip install -r requirements-full.txt
python rebuild_from_checkpoint.py --work replay
```

For a fully offline replay with those dependencies already installed, supply the two original archives with `--checkpoint /path/to/checkpoints.zip --study-inputs /path/to/experiment_inputs.zip`. Add `--prepare-only` to verify the input bytes and stage the source without training. The launcher restores seed 1342, writes fresh results into `replay/recovered/`, and verifies all 72 archived fits in the four checkpoints before running the controlled cutoff comparison. The archive contains no checkpoint pickles or training corpus. The frozen code package contains the original short training sources and settings. The file `sources.json` identifies the commits and hashes for every training dependency and the two original reference CSVs. Their 72 matrix rows and four loss rows are included here for offline verification. Different CPU numerical libraries may introduce roundoff; the code checks exact counts and records numerical differences of the recovered fits.

The file `checksums.sha256` identifies the bundled analysis inputs, tables and code. On systems with SHA-256 utilities, `sha256sum -c checksums.sha256` checks that copy.
