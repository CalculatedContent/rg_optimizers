# Open-Sci 130M trained on C4

[Collection run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52224750812) · [Input inventory](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52224536050) · [Saved results](https://github.com/CalculatedContent/rg_optimizers/tree/158d36adcc1d3405d3ca61ff51411ba2be4db1bd/experiments/ww_standard/results/52224750812-1) · [Hugging Face archive](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/aa08f517cd5528948753338a3b62b15dc22173d5/ww_standard/opensci_c4_130m/52224750812-1/collection)

This study follows one [Open-Sci 130M C4 model](https://huggingface.co/open-sci/open-sci-ref-v0.01-0.13b-c4-300B-4096-warmup25000-lr0.006-2). The publisher tagged 36 weight saves every 2,000 steps through step 72,000. The unnumbered release on main has distinct weights. It has no verified training step. We evaluated all 37 and used steps 4,000 through 72,000 for the figures and correlations. Step 2,000 is the first available checkpoint.

## Results

| Sample | Test PPL | MLE K | MLE Q | MLE native | Slope-MP K | Slope-MP Q | Slope-MP native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 72.18 | 2.64 | 2.53 | 5.01 | 2.44 | 2.20 | 3.97 |
| 72,000 | 46.14 | 3.05 | 2.41 | 5.26 | 2.41 | 2.03 | 4.20 |
| Unnumbered release | 45.87 | 3.04 | 2.40 | 5.21 | 2.41 | 2.04 | 4.28 |

These α means weight each valid fit by the effective rank of its Gram matrix. Slope-MP query α decreased at each of the six intervals from 60,000 to 72,000. It also decreased when restricted to the same 21 blocks with valid query fits at all 35 plotted steps. Across all plotted steps, Spearman correlations of query α with test perplexity were +0.20 for MLE and +0.35 for Slope-MP. The corresponding all-matrix correlations were −0.91 and −0.77. On the 84 native matrices with successful Slope-MP fits at every plotted step the latter correlation was −0.63. These are descriptive associations within one trajectory.

## What the flags mean

All 37 independent weight sets passed the same WikiText-2 test with 64 disjoint windows of 256 targets. The step-72,000 test score also reproduced the [CPU benchmark](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52222850233). The earlier 16 × 1,024 validation probe is separate.

The standard summary marks a checkpoint as failed if even one fit or diagnostic is flagged. All 37 have such flags. Every checkpoint returned 155 native matrices, comprising 22 blocks with seven projections each and one tied embedding and output head. All 5,735 MLE fits succeeded. Slope-MP yielded 5,330 valid α values. Its 405 fit failures include 375 instances of nonconvergence and 30 with too few selected tail modes. Another 18 valid Slope-MP α estimates have unavailable ERG gaps. Only one query fit is missing, in block 17 at step 68,000. All key fits succeeded. No checkpoint or failed record was removed from the data.

## Reproduce the analysis

WeightWatcher 0.9.5 at 1bdc370e446a772f0c77f62ea8905817bab9ccc9 used the fast full CPU spectrum, multi-estimator mode, ERG diagnostics and trap counts. The collector verified weight hashes, tokenizer bytes, target hashes and distinct tensor states. GitHub Actions ran the single model in ten groups of checkpoints. The run archived the combined files to Hugging Face and verified the manifest, summary, metrics, means and scores by downloading them at the saved revision.

Use Python 3.12 with pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0, matplotlib 3.10.8 and pyarrow 25.0.1. Place the collection files in a directory named source beside verify.py, charts.py, pins.json and benchmark.json. The downloadable study bundle already includes the necessary inputs. Run the following commands.

```sh
python verify.py
python charts.py
```

The verification script checks the required files against the source manifest, recomputes test loss and PPL from the 64 window NLL values, checks the 11,470 matrix and estimator records and reproduces the archived means. It writes three CSVs with the prefix OpenSci_130M.

* matrices.csv retains the original diagnostics and the per-checkpoint test loss and PPL. Each native matrix has two estimator rows. Count shared trap measurements once.
* means.csv lists arithmetic and direct Gram effective-rank-weighted α, valid and expected counts, unweighted across-layer quartiles and sample standard deviations. The fixed_weighted column uses only matrix identities with valid fits at every plotted checkpoint. The fixed_n column gives the contributing count at each step.
* trends.csv reports Spearman ρ against test PPL across the 35 plotted checkpoints. Positive values indicate that lower α tends to accompany lower PPL. No fitted averaging weights or smoothing were used.

The charts display α directly. The shaded bands show the middle half of available block values at a given step. They describe layer variation. The unnumbered release is listed separately throughout the data.

