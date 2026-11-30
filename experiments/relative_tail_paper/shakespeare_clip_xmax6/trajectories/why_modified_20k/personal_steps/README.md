# Modified AdamW at each seed’s minimum test perplexity

Each Shakespeare run contributes 161 full-test evaluations from 20,000 to 100,000 updates, spaced 500 updates apart. The analysis selects the lowest recorded test perplexity within each seed, taking the earlier step if values tie. This retrospective selection describes a test-set trajectory. Selecting training duration for deployment would require independent validation.

## Results

The five seed-specific minima gave a mean strict alpha of 1.9936 ± 0.0245 and mean test perplexity of 5.1048 ± 0.0148 (seed SEM). At 20,000 updates, the corresponding values were 1.9769 ± 0.0214 and 5.1113 ± 0.0158. Three seeds moved closer to two and two moved farther away. The paired change in absolute distance from two averaged −0.0025 ± 0.0189.

| Seed | Test-selected step | Test PPL | Strict alpha at selected step | Strict alpha at 20k |
| ---: | ---: | ---: | ---: | ---: |
| 1340 | 21,500 | 5.05288 | 2.0885 | 2.0251 |
| 1341 | 21,000 | 5.09460 | 1.9630 | 1.9686 |
| 1342 | 21,500 | 5.13070 | 1.9820 | 2.0277 |
| 1343 | 23,500 | 5.11154 | 1.9502 | 1.9288 |
| 1344 | 25,500 | 5.13422 | 1.9844 | 1.9340 |

All 90 untrimmed tail counts and spectrum sizes matched the original fits. The largest differences in layer exponent and KS distance were 0.00000408 and 0.000000175, respectively. The largest test or validation cross-entropy difference was 0.000000035 nats per character.

## Reproduce the results on a CPU

Use Python 3.12 and run the following commands in this directory. The five saved spectra make training unnecessary for the numerical reproduction.

```sh
python -m pip install -r requirements.txt
python reproduce.py --out rebuilt
```

The script recovers the selected steps from the archived grid in `inputs/`. It verifies each SHA-256 digest, refits the 18 matrices per seed, recomputes each model average, and compares the original untrimmed fits with those from the replay. The output matches `personal_minima.csv`, `matrix_results.csv.gz` and `summary.csv` to the reported precision. Each error estimate uses five independent seeds. The paired differences subtract each seed’s own 20,000-step baseline.

Each strict fit removes at most six upper-end eigenvalues using WeightWatcher 0.7.7. The layer weight uses the retained fitted count divided by the original spectrum size, then divides by the fitted Kolmogorov–Smirnov distance plus 0.02. The model averages all layer exponents with those weights. The reported mean and SEM operate on the five model averages. Each test perplexity comes from exponentiating that run’s full-test cross-entropy (natural logarithms).

## Replay the weights from a parent checkpoint

The optional script `replay_from_parent.py` resumes the original AdamW moment and RNG states at 20,000 updates. It uses the verified original training source and continues through the selected step. It stores one spectral snapshot and layer-fit and evaluation tables in the selected output directory. Both held-out splits contain 55,769 predicted characters. The canonical optimizer design, input data, CPU PyTorch installation and permitted frozen dependencies appear in the [original experiment instructions](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/README.md).

1. Check out the pinned repository at `5703e5f10c2551ee6164fad7498c0162216ddc1d`. Keep the sibling frozen source directories together as in that checkout. From its repository root, unpack the original data with `python -m zipfile -e short_test_adamw_graft/experiments/2026-11-24_five_seeds/experiment_inputs.zip short_test_adamw_graft/experiments/2026-11-24_five_seeds`.
2. Download the modified parent archive for the desired seed from the [parent checkpoint index](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/parent_sources.json). The original `fetch_parent.py --arm modified --seed 1342 --output checkpoints.zip` command retrieves that seed’s archive. The replay checks its Git blob when loading it.
3. Supply the paths to the pinned experiment directory and the downloaded archive. For example,

```sh
python replay_from_parent.py 1342 --experiment path/to/2026-11-30_adamw_long100k --parent-archive path/to/seed_1342/checkpoints.zip --out rebuilt_states
```

The replay checks each original raw exponent, tail count, spectrum size and fit distance. The two per-seed cross-entropies provide independent numerical checks of the replay. The smaller reproduction uses each selected eigenvalue file once. Seed 1341 reuses the independently verified 21,000-step continuation from the common-time analysis.

- [Original test-perplexity grid and raw weighted exponents](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/analysis/seed_trajectories.csv)
- [Original per-layer fit tables, one folder per seed](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/runs/modified)
