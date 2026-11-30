# Shakespeare experiments

The relative tail fraction measures how much of a layer's spectrum enters its power-law fit. For each matrix, the analysis takes its fitted exponent `alpha`, tail count `k`, spectrum size `N`, and Kolmogorov–Smirnov distance `D`. It gives the matrix weight `w = (k / N) / (D + 0.02)`. Each seed contributes one model average, `sum(w * alpha) / sum(w)`, at each checkpoint. The same rule applies within each matrix family. All 18 matrix fits enter the model average, including the tied token/output embedding once. The 16 block matrices have 128 eigenvalues each. The token and position matrices have 65 and 64, respectively.

## Regenerate the figures on a CPU

Run the following commands in this directory. The compact tables contain the actual per-matrix fits and per-seed observations needed to rebuild every result. Reanalysis takes about five seconds on our CPU and requires no checkpoints, network, or GPU.

```sh
python -m pip install numpy pandas scipy matplotlib
python reproduce.py
```

The driver checks the four compressed input files against their SHA-256 digests. It also checks every historical square-root-count model average before it applies the relative-fraction rule. The `data/sources.json` manifest records the original input revisions, file hashes, and source packages. The optional `prepare_inputs.py` script extracts the compact tables from those three packages if they are already available.

The `results/` directory holds the full per-seed trajectories and pointwise summaries. Columns ending in `_n` count the contributing seeds. Columns ending in `_sem` give the sample standard deviation divided by the square root of that count. Columns ending in `_err95` give two-sided, pointwise 95% Student-t half-widths (four degrees of freedom for five seeds). Missing values denote unmeasured quantities. Paired comparisons take endpoint differences within each seed before computing uncertainty.

## Read the figures

The primary figure follows the five SGDM runs from 20,000 to 100,000 updates. Every dot represents one of the 161 measured checkpoints. The plot shows mean test perplexity per character against the relative-tail mean exponent. Each seed contributes its own perplexity, computed as exp(test cross-entropy), before the five-seed mean and SEM are taken. Colored dots and connecting lines follow training order. Horizontal and vertical bars show one SEM across five independent seeds at each 10,000-update mark and at the starred minimum. The file `results/test_figure_audit.csv` gives both coordinates and their uncertainties at every plotted checkpoint, along with the corresponding cross-entropy. The per-seed files retain the individual losses, perplexities, and raw accuracies. The color bar gives the training update. The dashed reference marks a mean exponent of two. The test set contains 55,769 next-character targets.

| Figure under `figures/` | Observations and display |
| --- | --- |
| `shakespeare_sgdm_relative_test` | Original SGDM, dense test history from 20k through 100k. One star marks the lowest observed mean test perplexity. |
| `shakespeare_adamw_relative_test` | Native AdamW pilot, test perplexity versus relative-tail mean exponent over 500–20k and a 10k–20k detail. Bars show one SEM at the start of each panel, each 2.5k updates, and the marked minimum. |
| `shakespeare_modified_adamw_relative_test` | Modified AdamW pilot, same scales and sampling as the native pilot. |
| `shakespeare_validation_20k` | Original five-seed runs for each optimizer. Bands show one SEM at every trained checkpoint from 500 through 20k. Each seed contributes its own validation perplexity, exp(cross-entropy), before averaging. |
| `shakespeare_family_budgets` | Six matrix families, with their own relative weights, at 2k and 20k. Each point and bar summarize five within-seed family averages. |
| `shakespeare_layers_sgdm_20k` | All 18 original SGDM matrices at 20k, each with its five raw exponents, arithmetic mean and one SEM. The axis uses a logarithmic scale. |

The 100k history starts from five saved 20k SGDM endpoints, with each seed's existing weights, optimizer state, learning-rate schedule and minibatch stream. The original 20k comparisons use their measured validation histories. The short AdamW test plots use denser CPU replays, each paired with its own fits. Seven replays matched the two saved weight states exactly and reproduced all recorded validation metrics. Native AdamW seed 1342 and modified AdamW seeds 1343 and 1344 reproduced the same recipe with numerical differences. The `origin` column in `replay_seeds.csv` records that distinction. All three original optimizers used seeds 1340–1344. The short AdamW runs are pilots.

## Check the numerical results

Test cross-entropy and perplexity reach their lowest observed means at 33,000 updates. The neighboring checkpoints give mean perplexities of 5.412 at 32.5k and 5.406 at 33.5k. Individual seeds reach their minima between 25k and 33k. Error bars describe variation across seeds at a fixed checkpoint. Searching the test trajectory makes the marked minimum descriptive.

| SGDM update | Relative mean exponent ± SEM | Test nats/character ± SEM | Test perplexity per character ± SEM |
| ---: | ---: | ---: | ---: |
| 20,000 | 1.8630 ± 0.0170 | 1.6941 ± 0.0035 | 5.442 ± 0.019 |
| 32,500 | 1.9687 ± 0.0322 | 1.6886 ± 0.0053 | 5.412 ± 0.029 |
| 33,000 | 1.9672 ± 0.0360 | 1.6863 ± 0.0056 | 5.400 ± 0.030 |
| 33,500 | 1.9680 ± 0.0282 | 1.6875 ± 0.0035 | 5.406 ± 0.019 |
| 100,000 | 2.2311 ± 0.0308 | 1.7587 ± 0.0049 | 5.805 ± 0.029 |

Later training worsens held-out prediction on both scales. From 33k to 100k, mean test loss rises by 0.07248 nats per character (paired 95% t interval 0.04992–0.09504). Mean perplexity rises by 0.406 (0.280–0.532). Mean sampled training loss falls from 1.3339 to 1.1952 over the same interval. Perplexity expresses each seed's log loss as an effective number of character choices.

The relative tail fraction changes the mean exponent at 33k. The former square-root-count rule gives 2.3866, the full-count rule gives 1.9855, and the relative-fraction rule gives 1.9672.

Both AdamW pilot trajectories reach their lowest five-seed mean test perplexities at 16,000 updates. The native pilot gives 5.006 ± 0.015 at a mean exponent of 2.406 ± 0.063. The modified pilot gives 5.093 ± 0.032 at 2.445 ± 0.104. Each uncertainty is one standard error across the five seeds.

## Repeat the original training

The runs used a 4-block, 4-head character GPT, width 128, context 64, and 804,096 unique parameters. Each update used 12 sequences. The runs used one CPU numerical thread, float32 tensors, gradient clipping at 1.0, zero dropout, and contiguous 90/5/5 training/validation/test text. SGDM used momentum 0.9, peak learning rate 0.1 and zero decay. Its schedule warmed up for 100 updates and reached a floor of 0.01 at 17k. The continuation held that floor through 100k. The original driver records software versions, input digests, checkpoints, and run identities. Its five execution records show 49–92 minutes per seed for the 80k-update continuation, including measurements.

Use the frozen training source and prepared input archive from the same repository. The SGDM continuation's README specifies its CPU dependencies and input extraction. After checkout and setup, run the following command **inside the SGDM continuation experiment directory**. The fresh output directory starts the run at the archived 20k parent. Repeat with seeds 1341–1344 for the other four runs.

```sh
python continue_run.py --seed 1340 --target 100000 --output ./local-rerun/seed_1340
```

- [Original SGDM pretraining histories and 20k checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/23ba932c01d63653985c28ef9df5ef3804ee4297/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay)
- [Full SGDM continuation, archived measurements and CPU instructions](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k)
- [Original native AdamW pilot](https://github.com/CalculatedContent/rg_optimizers/tree/163980048ab7381e02b97a8620b25ddefa52b613/short_test_adamw_graft/experiments/2026-11-24_adamw_replay)
- [Original modified AdamW pilot and frozen input package](https://github.com/CalculatedContent/rg_optimizers/tree/e0440e5a42dc6ba7f19d2d170f1a0d7551a16410/short_test_adamw_graft/experiments/2026-11-24_five_seeds)
