# Open-Sci v0.01 1.7B evaluations

[Publisher inventory](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52496620325) · [Pinned plan](plan.json) · [Workflow](../../../.github/workflows/ww-opensci-1p7b.yml)

Eight 300B-token, 4096-context training runs. Each includes 36 numbered saves (2k–72k) plus the release at 72,661. C4 uses the 25k warmup. Each 3,428,804,400-byte safetensors file has a distinct SHA-256. The local adapter checks 24 blocks, width 2048, MLP width 8192 and 1,714,377,728 parameters. No model repository code runs.

Each checkpoint must pass the pinned tokenizer, weight, config and 64 × 256 WikiText-2 target checks before WeightWatcher 0.9.5. MLE and Slope-MP use a shared spectrum for 169 unique matrices, counting tied token weights once. Fit and diagnostic gaps remain visible. The report includes tail-weighted shifted harmonic and Gram effective-rank-weighted means, per-dataset plots and fixed-matrix correlations for numbered checkpoints at 60k through 72k.

Only the dedicated experiment branch and exact launch message can start measurements. Standard public Ubuntu runners use the existing serial group. The C4 release is measured once before the remaining 103 shards. There are at most 16 concurrent workers. No Actions caches, artifacts or model uploads are used.

Each successful checkpoint is archived and read back at a pinned revision under [the ladder dataset](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/main/ww_standard/opensci_1p7b) in a directory named by the workflow run ID. Resume failed jobs on that run ID to reuse successful returns. The final job requires all 296 audited records, writes a verified collection ZIP, and adds results and huggingface.json to this branch only.
