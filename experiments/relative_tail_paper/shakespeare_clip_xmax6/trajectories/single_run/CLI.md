# Screen one training run

`run_screen.py` counts the matrices whose **raw** exponent exceeds six at each checkpoint. A checkpoint qualifies if at least two distinct matrices exceed six. The script prints `inspect_for_clipping` when **more than half** of the selected checkpoints qualify. Otherwise it prints `keep_raw_by_default`. Different matrices can qualify at different checkpoints. A flag prompts inspection of the original spectra and fitted tails before choosing what to report.

## Reproduce the Shakespeare examples

The SGDM file contains five seeds. The modified AdamW file below contains seed 1340. Download the two source tables and run the screen on the same 161 checkpoints. These commands use only Python's standard library after download. [SGDM source CSV](https://github.com/CalculatedContent/rg_optimizers/blob/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k/analysis/per_matrix.csv) · [Modified AdamW seed 1340 source CSV](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/runs/modified/seed_1340/per_matrix.csv)

```sh
base=https://raw.githubusercontent.com/CalculatedContent/rg_optimizers
curl -fLsS "$base/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k/analysis/per_matrix.csv" -o sgdm.csv
curl -fLsS "$base/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results/runs/modified/seed_1340/per_matrix.csv" -o modified_1340.csv
python run_screen.py sgdm.csv --seed 1340 --start 20000 --end 100000 --stride 500 --output sgdm_counts.csv
python run_screen.py modified_1340.csv --arm modified --seed 1340 --start 20000 --end 100000 --stride 500 --output modified_counts.csv
```

| Seed 1340 | Qualifying checkpoints | Fraction | Screen |
|---|---:|---:|---|
| SGDM | 73 / 161 | 45.3% | `keep_raw_by_default` |
| Modified AdamW | 120 / 161 | 74.5% | `inspect_for_clipping` |

## Use your own fit table

Supply a CSV or gzipped CSV with one row for each matrix at each sampled checkpoint. Use the exponents before clipping. The command `python run_screen.py fits.csv` screens all observed checkpoints if the input contains one run.

| Input column | Accepted names |
|---|---|
| Integer training step | `step` |
| Named matrix | `layer`, `matrix`, or `name` |
| Raw fitted exponent | `raw_alpha`, `fit_alpha`, or `alpha`, in that order of preference |
| Optional seed and optimizer | `seed` and `arm` or `optimizer` |

The screen checks that the seed, optimizer and any `run_id` or `run` column identify a single run in the selected window. Use `--seed` or `--arm` to filter exact values. If the file omits run identifiers, supply one training run per file. Include at least two distinct checkpoints. Every checkpoint must contain the same matrix names exactly once and give each a finite exponent.

`--start` and `--end` include both bounds. Each observed checkpoint contributes equally. If the logging schedule is known, add `--stride` to detect a wholly missing checkpoint or specified endpoint. For example, `--stride 500` requires exactly 500 updates between consecutive records for the run. Without that option the screen accepts irregular sampling and reports a fraction of observed checkpoints.

The optional `--output` CSV records `step`, `n_matrices`, `n_raw_alpha_gt6`, and `at_least_two` (1 or 0). The terminal summary reports the numerator, denominator, percentage and screening decision.
