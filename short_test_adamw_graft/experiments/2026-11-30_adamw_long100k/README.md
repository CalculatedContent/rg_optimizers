# Shakespeare AdamW continuations through 100,000 updates

This experiment extends the original five native AdamW and five modified AdamW runs. Seeds 1340–1344 resume directly from their 20,000-update checkpoints. Each state includes the model, Adam moment tensors, minibatch generator and all recorded RNG streams. The two arms retain the pilot learning-rate floors. Both use native AdamW base rate 0.0001 and zero decay. Modified AdamW applies its frozen multiplier of 400, giving the graft a 0.04 reference rate. The three pilot trajectories that differed on numerical replay use their original saved states here.

The primary comparison pairs seed-matched test perplexities at the fixed 100,000-update endpoint. Each seed contributes `exp(test cross-entropy in nats per character)`. The secondary comparison uses the checkpoint selected by validation loss, including the stored best validation checkpoint from the first 20,000 updates. The test-selected minima are retrospective summaries. None of these evaluations changes the optimizer, LR schedule, data order, or stopping step.

Starting at update 20,000, all ten runs record train, validation and test measurements every 500 updates. At each evaluation the 18 unique matrices supply fitted exponent, tail count, spectral size, and KS distance. The model-level average uses `(k/N)/(D+0.02)` within a seed. Seed-level summaries preserve paired comparisons and uncertainty across seeds. The five prior SGDM runs used the same Shakespeare split, architecture, evaluation cadence, and observable definitions.

The independent [parent checks](ten_parent_rechecks.csv) verify one real resumed update and compare measured held-out losses with the archive for every original checkpoint. Each branch of the optimizer comparison has a separate perplexity figure. The [analysis notes](ANALYSIS.md) give the paired estimates and selection rules.

## Run one seed

Use Python 3.12.14 and the CPU packages pinned in the sibling `2026-11-24_five_seeds/requirements.txt`. From this repository's root directory, run

```sh
EXPERIMENTS=short_test_adamw_graft/experiments
EXP=$EXPERIMENTS/2026-11-30_adamw_long100k
SRC=$EXPERIMENTS/2026-11-24_five_seeds
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python -m pip install -r "$SRC/requirements.txt"
python -m zipfile -e "$SRC/experiment_inputs.zip" "$SRC"
python "$EXP/fetch_parent.py" --arm native --seed 1340 --output parent.zip
python "$EXP/continue_adam.py" --arm native --seed 1340 --experiments-root "$EXPERIMENTS" --parent parent.zip --output observations --target 100000 --until-step 100000
```

Run `--arm modified` for the modified optimizer, including when fetching the parent. The driver checks the SHA-pinned 20k parent, checks optimizer and RNG restoration, and resumes from a completed progress checkpoint in its output directory. Use `--until-step 20500` for a short measurement run. `verified_downloads.json` and `verified_states.json` give the original URLs, hashes and identities for all ten seeds.

The GitHub Actions workflow trains ten parallel CPU shards. Each shard writes recovery artifacts at 40k, 60k and 80k and a final artifact at 100k. The archive job verifies that each seed covers the complete 500-step grid and all 18 layers before publishing the per-seed measurements and final checkpoints on this branch. A retry of a failed training job picks up its latest completed artifact from the same run.

- [Prior SGDM 100k continuation](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k)
- [Native AdamW pilot](https://github.com/CalculatedContent/rg_optimizers/tree/163980048ab7381e02b97a8620b25ddefa52b613/short_test_adamw_graft/experiments/2026-11-24_adamw_replay)
- [Modified AdamW pilot](https://github.com/CalculatedContent/rg_optimizers/tree/e0440e5a42dc6ba7f19d2d170f1a0d7551a16410/short_test_adamw_graft/experiments/2026-11-24_five_seeds)
