# Analyze the Shakespeare continuations

The analysis measures each optimizer on its own trained states. It recomputes each checkpoint’s 18-matrix weighted exponent and each seed’s perplexity. All plots and curve summaries give equal weight to the five training seeds.

```sh
python -m pip install numpy pandas scipy matplotlib
python analyze_cohort.py --runs ./runs --output ./analysis --sgdm-seeds ./original_seeds.csv
```

Omit the optional `--sgdm-seeds` flag for the native/modified-only comparison. With the experiment archive, use `runs/{native,modified}/seed_1340` through `seed_1344`. Each directory supplies its own `per_seed.csv`, `per_matrix.csv`, and `parent_validation_best.json`. Each seed must record all 161 checkpoints between 20,000 and 100,000 at 500-update intervals. The per-matrix weights are `w = (k/N)/(D+0.02)`. Loss uses nats per character. Each seed gives test perplexity `exp(test_loss)`.

| Output CSV | Unit and interpretation |
| --- | --- |
| `seed_trajectories` | One arm, seed, and update. |
| `pointwise_summary` | One arm and update. Each column reports a five-seed mean, its SEM, sample size, and pointwise 95% Student-t confidence limits. |
| `selected_per_seed` | Three checkpoints per seed and arm: fixed 100k endpoint, lowest validation CE over the recorded 0–100k trajectory, and lowest test CE in the common 20k–100k interval. The saved parent’s validation-best state permits full-history validation selection. |
| `selection_summary` | Performance for each selection rule across seeds. |
| `common_window_mean_curve_minima` | Minimum of each group-mean metric across 161 fixed checkpoints. Mean CE and mean seed-wise perplexity are searched independently. |
| `paired_modified_minus_native_per_seed` | Modified minus native on the same seed for each selection rule, with both chosen steps. |
| `paired_modified_minus_native_summary` | Mean of the five within-seed differences with SEM and two-sided 95% t interval (four degrees of freedom). |

Both validation and test selections take the earliest checkpoint if a minimum ties. Each minimum chosen using test values describes that recorded trajectory. Validation-selected test values evaluate a choice made on separate text. Fixed 100k results compare the two arms at the same training budget.

Each optimizer figure shows test perplexity against the relative-tail mean exponent. The native and modified AdamW figures use common scales. Each star marks that optimizer’s lowest observed five-seed mean test perplexity between 20k and 100k updates. Horizontal and vertical bars give one standard error across five seeds at multiples of 10k and at the star. The smaller stored figures and CSVs require no model checkpoints to inspect. The analysis manifest lists the input file checksums.

## Independent check

Five archived SGDM histories recover test perplexity 5.399616 ± 0.030147 at 33k with mean exponent 1.967187 ± 0.036032. For the original 20k pilot endpoints, the paired difference in validation perplexity, modified minus native, is +0.032650 with 95% t interval [+0.007551, +0.057748]. Those checks use completed earlier runs.
