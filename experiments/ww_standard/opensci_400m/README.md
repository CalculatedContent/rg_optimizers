# Open-Sci v0.01 • 400M across eight datasets

The [frozen plan](plan.json) lists 274 numbered checkpoints plus eight final releases. The [inventory](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52241196222) and [history audit](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52241349481) found 14 tags without weights. These are marked unavailable in the plan. The releases are at publisher step 73,243. The C4 and DCLM variants follow the 130M comparison at a peak learning rate of 0.006, with 0.004 for the other six.

| Training data | Numbered | Final release | Missing weights by step |
| --- | ---: | ---: | --- |
| C4 | 36 | 1 | — |
| Pile | 36 | 1 | — |
| SlimPajama | 36 | 1 | — |
| FineWeb-Edu | 33 | 1 | 28k, 52k, 56k |
| DCLM | 27 | 1 | 28k, 32k, 36k, 40k, 44k, 46k, 48k, 56k, 60k |
| Nemotron-CC-HQ | 36 | 1 | — |
| HPLT 2.0 | 34 | 1 | 42k, 70k |
| CommonCorpus | 36 | 1 | — |

The collector uses the pinned local model adapter and checks the weight and tokenizer hashes. Each checkpoint must pass a WikiText-2 test on the same 64 × 256 targets as the 130M experiment before the spectral analysis. WeightWatcher 0.9.5 runs both MLE and Slope-MP with the fast CPU solver, both ERG gaps, correlation traps, and a full 155-matrix inventory. The token and output weights are tied and counted once. Both estimator rows are kept even if a fit fails. No gaps are filled with other checkpoints.

The audit and plot job will replace this overview with verified result links. The [130M workup](../opensci_seven/README.md) is separate.
