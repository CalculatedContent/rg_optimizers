# December NanoGPT run results

Each campaign saves its measurements under `/mnt/disks/rg-data/gpt2small/stock_gpt2_sgdm_december_20261204/campaigns/<campaign-id>/`. Its status identifies the active stage and run, and its final report links each result to its configuration, seed, token count, evaluation window and diagnostic coverage. Campaigns started with `--publish` also copy measurements to the [December results branch](https://github.com/CalculatedContent/rg_optimizers/tree/sgdm-december-20261204-results/baseline/experiments/stock_gpt2_sgdm_december_20261204/results).

Use the finalist’s endpoint on the official validation window for the AdamW comparison. The screen and refinement scores use the tuning window. Per-run native WeightWatcher rows and CSV summaries accompany the measurements. The mounted disk also holds the resumable PyTorch checkpoints. [Run protocol](../README.md)
