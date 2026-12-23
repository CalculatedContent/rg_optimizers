# WeightWatcher checkpoint ladders

Snapshot of the initial analysis from [run 51387379404](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51387379404). These files contain measurements and model revision IDs. No model weights are included.

| Family | Published size labels (millions) | Checkpoints | Intermediate coverage |
|---|---|---:|---|
| AI2 DataDecide FineWeb-Pro | 10, 20, 60, 90, 150 | 17 | 12 additional steps for 10M |
| EleutherAI Pythia | 14, 31, 70, 160, 410 | 29 | 24 additional steps for 14M |

- WW_Ladder_Checkpoints.csv lists source repositories, revisions, weight hashes, evaluation probes, fit counts and code versions. Use uid to join tables and is_main to select final checkpoints.
- WW_Ladder_Endpoints.csv and the plot summarize ten final checkpoints. Mean K and Q alphas here give each block equal weight. WikiText-2 test perplexity uses 16,384 targets per checkpoint. Raw trap counts exclude derived projections.
- KQ_scaling.csv pools keys and queries by estimator. Each valid fit receives weight num_pl_spikes / N. The weighted mean divides the sum of weighted alphas by the sum of weights. Minima, maxima and counts below two use valid fits.
- datadecide/ and pythia/ contain losslessly compressed CSV tables by model size. Read with pandas.read_csv or xzcat. The 5,908 rows cover 2,954 matrix pairs. Each pair has MLE and Slope-MP records. Check fit_ok before using alpha. Pair coverage includes failed fits.

![Endpoint comparison](WW_Ladder_Endpoints.png)
