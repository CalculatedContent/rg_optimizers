# Performance at the source checkpoint

Run `python performance.py` in this directory to rebuild `performance.csv` and `performance_coverage.csv` from the compact `performance_sources.csv` extract and the two parent manifests. A checkpoint contributes one performance observation even when many matrices share it. Group by `checkpoint` before analysing model performance. Checkpoints at different steps of one training run share history. The five Muon schedules share seed 1340.

Of 205 checkpoint records, 173 have a performance measurement, covering 1,292 of 1,768 matrices. All 48 language-model checkpoints have validation perplexity. We recovered test perplexity for 42, full training perplexity for 20 and sampled training perplexity for 44. Shakespeare predicts characters and Modern-29M predicts tokens. Compare within dataset. The Modern-29M checkpoint at 42,542 was selected on test perplexity, so its test score is descriptive.

`train_ppl` only contains full-split measurements. `sampled_train_ppl` uses the archived sampled training score, exponentiated mean sampled loss for Muon observations, or the Modern-29M minibatch score. Accuracy is a fraction. NLL is mean negative log likelihood in nats where an original loss field was retained. Blanks indicate no aligned metric. There was no spectral intervention in these measurements.

## Source key

| Code | Input and join |
|---|---|
| atlas | K/Q manifest validation PPL by optimizer, seed and step. |
| shakespeare | Paper archive `analysis/Shakespeare-per-seed.csv`, AdamW and SGDM by optimizer, seed and step. |
| short | Shakespeare GPT Section v12 source `data/raw/{native,sgdm}/runs/seed_*/{adamw,sgdm}/seed_*/result.json`. The 20k replays supply history accuracy and full-split endpoint or selected measurements. |
| sgdm | `shakespeare_training_plots/data/sgdm_training_endpoint_measurements.csv`, two full training evaluations at 2k/20k, using source checkpoints from CalculatedContent/rg_optimizers at `23ba932c01d63653985c28ef9df5ef3804ee4297`. |
| modern | Paper archive `analysis/data/history.csv`, seed 42, step 42,542, 43,452 or 45,500. Only 45,500 has a full training score. |
| control | Muon archive 16168360253, run 48003391297, observations at steps 13k and 20k. |
| arms | Muon replay aggregate `muon_arms.csv`, momentum99 at step 20k. |
| fashion | `experiments/adamw_modified/2026-11-16_fashion_mnist_mlp_experiment02_extension_retry01/results/trajectories.csv`, repository `CalculatedContent/rg_optimizers` at `46f8c4e50380a1c87e7f23280d6e14ff70cacefd`. Match all 120 runs by batch size, LR multiplier, optimizer, seed and epoch. The 11 epoch-21 points have validation only. Epoch 40 includes matching FC1/FC2 exponents. |
| 15… or 161… | SHA-256 verified language training archives in `../functional/sources.csv`. Read AdamW `per_seed.csv`, SGDM `result.json` or `history.json`, and Muon `observations/step_*.json`. Join by optimizer schedule, seed and exact step. Training evaluations cover 1,003,853 targets when a full-split score is recorded. |
| 14… | SHA-256 verified Fashion extension snapshots in `fashion_sources.json`, epochs 21 and 40. Run `classifiers.py` with `--history epoch_history.json`, then supply that path as `--epochs`. Match using `mlp.csv` and check validation against the original trajectories. |
| 164… | SETOL full-run training histories from [run 48641196478](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48641196478). For each archive, see the path and SHA-256 in `setol_run_peaks.csv`. |
| 171… | See `sources.json` and the per-checkpoint `source_key`. Only original full-model `diagnostics/baselines.jsonl` or `sweep/baselines.jsonl` records enter. Associate through matching spectra in `matches.csv`, or through exact optimizer, seed and step with independent PPL agreement for Shakespeare at 2k. Preserve checkpoint SHA-256. |

Source codes are cumulative. If measurements overlap, preserve the original published PPL, then supplement missing fields from the replays. The script checks numerical agreement and does not combine divergent measurements. `python performance.py --help` lists inputs for re-extracting the compact table.

## Matching limits

We assign full-model scores to every layer of the same checkpoint, including FC3. All 120 Fashion-MNIST extension spectra sets match the corresponding checkpoints. There are 87 at epochs 20/60 with train, validation and test scores, 22 at epoch 40 with train and validation, and 11 at epoch 21 with validation only. The six Fashion recovery snapshots log optimizer updates only. Those and the pretrained VGG and JEPA models have blank scores here.

SETOL matches the final replay weights on all three spectra for five checkpoints. Each of those five reached peak test accuracy at the last epoch, with an earlier tie in three cases. The other 20 runs had better test scores at earlier epochs, whose weights were absent from the replay archive. We leave those matrix scores blank. The separate `setol_run_peaks.csv` records the first epoch attaining each per-run maximum in the training log, alongside final scores. Across 25 runs, the average peak test accuracy was 98.1596% versus 98.1208% at the final epoch. Peak scores use the test set for selection and are descriptive. Validation and test maxima can occur at different epochs.
