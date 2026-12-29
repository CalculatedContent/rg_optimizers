# Pico all-layer replay

[Workflow](../../../.github/workflows/ww-pico-all.yml) · [Frozen score source](https://github.com/CalculatedContent/rg_optimizers/blob/02c7d2b57be8f8f0564f7600ba2a19aace931a27/data/weightwatcher_ladders/pico/checkpoints.csv) · [Hugging Face dataset](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders)

The previous K/Q study used WeightWatcher 0.9.4. This replay uses the [0.9.5 source revision](https://github.com/CalculatedContent/WeightWatcher/commit/1bdc370e446a772f0c77f62ea8905817bab9ccc9) for every matrix. It reuses the original checkpoint identities, SHA-256 digests and publisher Paloma perplexities. No tokenizer, inference or remote model code is needed. Paloma is measured at the step level. Keep the three alternate saves at step 50,000 for spectral coverage only.

| Size | Width | Files | Post-init primary | Last quarter |
|---|---:|---:|---:|---:|
| Tiny | 96 | 128 | 126 | 95k–126k |
| Small | 384 | 127 | 125 | 94k–125k |
| Medium | 768 | 127 | 125 | 94k–125k |

1. Check the pinned score manifest, valid perplexities, unique revision and weight digests and complete primary grid. Verify downloaded safetensors against the frozen hashes. Measure only verified weights.
2. Check all twelve blocks against the [native Pico decoder](https://huggingface.co/pico-lm/pico-decoder-medium/blob/main/pico_decoder.py). Keep K, Q, V and O separate. The SwiGLU gate is w_0, up is w_1 and down is w_2. Include the separate input embedding and vocabulary head. This gives 86 physical matrices per snapshot.
3. Run the shared fitter with MLE and Slope-MP, full Gram effective rank, ERG, deterministic randomized trap controls and vector diagnostics. Vector bulk and tail regions use the primary WWFit cutoff. Preserve paired rows, including failures and shared diagnostics. A complete inventory contains 65,704 estimator rows. Counts of shared traps refer to one measurement per matrix.
4. Calculate shifted harmonic means as 1 + Σw / Σ[w/(α−1)] for w = k/N, k the estimator's fitted tail count and N the larger matrix dimension. Compare arithmetic means weighted by Gram effective rank. Use successful finite α > 1 and valid positive weights. Include all physical matrices once in the whole-model mean.
5. Compute within-size Spearman correlations of these means with Paloma for the last 25% of steps, the final sixth and all primary steps after initialization. Require five or more paired points and nonconstant series. Report each size independently and the median of available coefficients. Repeat on the intersection of matrices with valid fits and both weights across both estimators and every returned step in the window. Coverage and failures stay visible.

## Execution and retention

A push on the dedicated experiment branch with the exact message `Run Pico all layers with saved Paloma` changing the workflow or `pico/launch.txt` starts collection. The first job measures Tiny at 126k, checks the estimator rows and verifies the archive by downloading it. It counts once. Then 44 disjoint batches process 381 remaining snapshots with at most 16 runners. A rerun within the same run ID verifies and skips completed batches. Source model weights are temporary.

Only Hugging Face receives the full data under `ww_standard/pico/RUN_ID/`. Each verified shard contains records, environment, provenance, checksums and native metrics in Parquet. The collection contains the combined metrics, source manifest, coverage records, checkpoint means, correlation tables, medians, links to the individual bundles and checksums. The report verifies the published collection by digest before staging only `RESULTS.md` on the experiment branch. No raw GitHub Actions artifacts are created. A partial return is marked as such. A successful fit count may be lower than the inventory even for a complete return.
