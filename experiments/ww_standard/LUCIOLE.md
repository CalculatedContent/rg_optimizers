# Luciole-1B-Base every tenth pretraining checkpoint

This is a separate training trajectory, outside the 6,639-entry ladder manifest. The [source list](luciole_sources.csv) samples the chronological list in the [public LINAGORA archive](https://dl.labs.linagora.com/files/models/OpenLLM-France/Luciole-1B-Base/). The [model card](https://huggingface.co/OpenLLM-France/Luciole-1B-Base) documents training phases and learning rates.

| Phase | Released steps | Selected steps | Training context |
|---|---:|---:|---:|
| Initial training | 80 | 8 | 4,096 |
| Continued training | 36 | 4 | 4,096 |
| Annealing | 12 | 1 | 4,096 |
| Context extension | 4 | 0 | 32K or 131K |

Drop the near-initialization snapshot at step 1. Take entries 1, 11, 21, …, 121 of the remaining 127 pretraining snapshots, starting at step 1,000. Do not reset the stride between phases or add a final endpoint. The last selected checkpoint is phase 3 step 60,000. With only one point in phase 3, this sample cannot estimate a trend within that phase.

## Reproducible inputs

The [listing check](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51889099490) read training_steps and training_tokens from each selected config. The [digest check](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51889219441) computes SHA256s from publisher files without model execution. The validator reads that exact successful job log and requires the expected ordered set, 13 distinct digests and a single shared tokenizer. The two empty digest fields and the sha column in the source list are filled before planning. The resulting luciole_stride10.csv is saved as luciole-pinned-inputs and included in the collection archive. Plan field main identifies the model card. Field sha is a 40-character prefix of the weight digest for the standard table. Full 64-character weights_pin, config_pin and tokenizer_pin values are required before loading. Only JSON and safetensors data are accepted. Record the training step from each config, the cumulative token count and the publisher folder name.

Run via the standard serial workflow with plan luciole_stride10. The first step per checkpoint is a real sampled WikiText-2 test perplexity on 64 disjoint 256-target windows. Check loss from raw per-window NLL and labels. Keep the optional validation split separate. The model uses its native 4,096 position configuration, 50% rotary head dimension and ReLU-squared feed-forward blocks. The scorer evaluates the full vocabulary in chunks of 64 positions.

## Saved comparisons

Each successful preflight requests MLE and Slope-MP on 24 × 6 native block matrices plus one tied vocabulary matrix. That is 145 distinct weights and 290 estimator rows per checkpoint. Count failed fits separately. The report checks identity, both estimators, inventory, test NLLs and target digests. See luciole_alpha_ppl.csv for test PPL and both arithmetic and Gram effective-rank-weighted means per estimator. The latter is sum(rank × α) / sum(rank) on successful fits with valid rank. The table also contains fit counts, expected counts and diagnostic flags. Plot luciole_alpha_ppl.svg uses direct α, connects points in training order and marks incomplete means with hollow circles. The collection archive includes the individual record.json and metrics.parquet files and checksums.
