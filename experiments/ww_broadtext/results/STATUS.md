# Direct α versus sampled test perplexity

50 planned checkpoints. 50 verified test scores. 48 complete K + Q and 21 complete block measurements.

Spearman ρ uses direct Gram effective-rank-weighted mean α within each run. Only complete paired fits for the indicated group enter each statistic. A dash means fewer than five complete checkpoints or no rank variation.

| Run | Planned | Test | K + Q | All | K + Q MLE ρ | K + Q Slope-MP ρ | All MLE ρ | All Slope-MP ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jhu-clsp/ettin-decoder-17m | 10 | 10 | 10 | 0 | -0.042 | -0.212 | — | — |
| EleutherAI/pythia-14m-seed1 | 10 | 10 | 10 | 7 | +0.188 | -0.661 | -0.357 | -0.750 |
| jhu-clsp/ettin-decoder-32m | 10 | 10 | 8 | 0 | -0.333 | +0.000 | — | — |
| EleutherAI/pythia-31m-seed1 | 10 | 10 | 10 | 6 | +0.564 | +0.709 | -0.086 | +0.086 |
| EleutherAI/pythia-70m-seed1 | 10 | 10 | 10 | 8 | -0.745 | -0.127 | +0.738 | +0.833 |

[Checkpoint means and coverage](means.csv) · [All correlations](correlations.csv) · [Pinned plan](plan.json)

Each test uses 64 × 256 targets. Scores depend on tokenizer. Initialization excluded. Partial means are retained for inspection only.

![K and Q](overview.png)

## Exceptions

- EleutherAI/pythia-14m-seed1 step 14000 — 12/12 K + Q and 32/36 block pairs valid
- EleutherAI/pythia-14m-seed1 step 29000 — 12/12 K + Q and 34/36 block pairs valid
- EleutherAI/pythia-14m-seed1 step 43000 — 12/12 K + Q and 35/36 block pairs valid
- EleutherAI/pythia-31m-seed1 step 71000 — 12/12 K + Q and 35/36 block pairs valid
- EleutherAI/pythia-31m-seed1 step 100000 — 12/12 K + Q and 35/36 block pairs valid
- EleutherAI/pythia-31m-seed1 step 114000 — 12/12 K + Q and 34/36 block pairs valid
- EleutherAI/pythia-31m-seed1 step 129000 — 12/12 K + Q and 35/36 block pairs valid
- EleutherAI/pythia-70m-seed1 step 71000 — 12/12 K + Q and 35/36 block pairs valid
- EleutherAI/pythia-70m-seed1 step 143000 — 12/12 K + Q and 35/36 block pairs valid
- jhu-clsp/ettin-decoder-17m step 59953 — 14/14 K + Q and 48/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 119903 — 14/14 K + Q and 48/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 179856 — 14/14 K + Q and 48/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 239811 — 14/14 K + Q and 48/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 299760 — 14/14 K + Q and 47/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 359713 — 14/14 K + Q and 47/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 419670 — 14/14 K + Q and 47/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 479622 — 14/14 K + Q and 48/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 539575 — 14/14 K + Q and 47/49 block pairs valid
- jhu-clsp/ettin-decoder-17m step 599525 — 14/14 K + Q and 47/49 block pairs valid
- jhu-clsp/ettin-decoder-32m step 59953 — 20/20 K + Q and 66/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 119903 — 20/20 K + Q and 64/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 179856 — 20/20 K + Q and 67/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 239811 — 19/20 K + Q and 63/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 299760 — 20/20 K + Q and 66/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 359713 — 19/20 K + Q and 65/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 419670 — 20/20 K + Q and 69/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 479622 — 20/20 K + Q and 64/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 539575 — 20/20 K + Q and 66/70 block pairs valid
- jhu-clsp/ettin-decoder-32m step 599525 — 20/20 K + Q and 67/70 block pairs valid
