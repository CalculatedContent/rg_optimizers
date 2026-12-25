# Direct α versus sampled test perplexity

22 planned checkpoints. 22 verified test scores. 5 complete K + Q and 0 complete block measurements.

Spearman ρ uses direct Gram effective-rank-weighted mean α within each run. Only complete paired fits for the indicated group enter each statistic. A dash means fewer than five complete checkpoints or no rank variation.

| Run | Planned | Test | K + Q | All | K + Q MLE ρ | K + Q Slope-MP ρ | All MLE ρ | All Slope-MP ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints | 7 | 7 | 4 | 0 | — | — | — | — |
| HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints | 15 | 15 | 1 | 0 | — | — | — | — |

## Context check

Both predictions score the same final 64 targets per window. Positive gain in nats per target means the extra 128 tokens improved predictions.

- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints gained from longer context at 7/7 checkpoints. Last verified step 1920000 had gain +0.24518 nats per target.
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints gained from longer context at 15/15 checkpoints. Last verified step 2560000 had gain +0.26130 nats per target.

[Checkpoint means and coverage](means.csv) · [All correlations](correlations.csv) · [Pinned plan](plan.json)

Each test uses 64 × 256 targets. Scores depend on tokenizer. Earliest positive checkpoint excluded for each size. Partial means are retained for inspection only.

![K and Q](overview.png)

## Exceptions

- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints step 480000 — 60/60 K + Q and 186/210 block pairs valid
- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints step 720000 — 60/60 K + Q and 186/210 block pairs valid
- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints step 960000 — 59/60 K + Q and 180/210 block pairs valid
- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints step 1200000 — 60/60 K + Q and 180/210 block pairs valid
- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints step 1440000 — 59/60 K + Q and 182/210 block pairs valid
- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints step 1680000 — 59/60 K + Q and 179/210 block pairs valid
- HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints step 1920000 — 60/60 K + Q and 186/210 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 320000 — 62/64 K + Q and 204/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 480000 — 64/64 K + Q and 203/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 640000 — 62/64 K + Q and 197/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 800000 — 61/64 K + Q and 199/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 960000 — 62/64 K + Q and 199/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 1120000 — 60/64 K + Q and 199/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 1280000 — 63/64 K + Q and 194/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 1440000 — 62/64 K + Q and 205/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 1600000 — 60/64 K + Q and 191/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 1760000 — 63/64 K + Q and 205/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 1920000 — 63/64 K + Q and 195/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 2080000 — 62/64 K + Q and 181/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 2240000 — 61/64 K + Q and 188/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 2400000 — 59/64 K + Q and 193/224 block pairs valid
- HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints step 2560000 — 63/64 K + Q and 183/224 block pairs valid
