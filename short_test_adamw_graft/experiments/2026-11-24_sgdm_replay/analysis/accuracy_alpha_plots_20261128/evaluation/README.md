# Training accuracy from saved SGDM Shakespeare checkpoints

This analysis evaluates existing weights. It performs **zero training updates** and makes no changes to the original results, frozen training code, or optimizer settings.

The original five-seed GitHub replay recorded full validation accuracy every 500 updates, but recorded full training accuracy only at the final and selected checkpoints. Consequently, a continuous training-accuracy trajectory cannot be recovered from its JSON history. This supplement evaluates the saved 2,000-update weights and combines those measurements with the original 20,000-update training measurements. Both horizons contain seeds 1340–1344. The plotting source must preserve this two-horizon coverage and must not relabel validation accuracy as training accuracy.

## Reproduce without training

Use Python 3.12.14 and a CPU-only Torch environment:

```bash
python -m venv .venv-evaluation
.venv-evaluation/bin/python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-evaluation/bin/python -m pip install numpy==2.3.5
.venv-evaluation/bin/python evaluate_saved_training_accuracy.py --cache-dir ./checkpoint_cache --output-dir ./evaluation_results
```

The script downloads the five original checkpoint ZIP archives at commit `23ba932c01d63653985c28ef9df5ef3804ee4297` in `CalculatedContent/rg_optimizers`. It verifies each archive against its original Git blob SHA, validates ZIP contents, and extracts only `checkpoint_2000.pt` and `checkpoint_20000.pt`. It downloads the frozen evaluator, GPT implementation, and original input archive from the same pinned commit and checks their SHA256 hashes.

Each 2,000-update checkpoint receives full training and validation evaluation using the unchanged `common.full_eval` implementation. Evaluation includes all 1,003,853 training next-character targets and all 55,769 validation targets, including the final partial context. CPU float32 arithmetic and one intra/inter-operation numerical thread match the archived numerical recipe. The script also re-evaluates seed 1340 at 20,000 updates to compare its training metrics with the original record. The audit records actual differences; matching software versions alone do not establish identical numerical execution.

Checkpoint identity and embedded measurement history must match the archived JSON record. The script hashes the loaded weight tensors and verifies that evaluation does not change them. The reported model-average alpha uses the original matching-step fits, ordinary fitted alpha, weights `sqrt(num_pl_spikes)/(D+0.02)`, all 18 unique matrices, and the tied token/output matrix once. No new spectral fit is performed.

## Output files

- `training_accuracy_seed_values.json`: ten seed/horizon observations, original versus new evaluation provenance, checkpoint file/state hashes, training accuracy, CE, and character perplexity.
- `training_accuracy_summary.json`: equal-seed means, sample SDs, and 95% Student-t confidence intervals with four degrees of freedom.
- `runtime_consistency_checks.json`: all five 2,000-update validation comparisons and the 20,000-update seed-1340 training/validation comparison.
- `evaluation_audit.json`: immutable inputs, archive and source hashes, runtime, hardware, numerical threads, and full consistency checks.

An update samples 12 windows of 64 next-character targets with replacement. Equivalent epochs are therefore `updates * 768 / 1003853`, rather than literal complete passes: 2,000 updates equal 1.5301045 equivalent epochs; 20,000 equal 15.3010451.
