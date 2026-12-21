# ERGO full checkpoint test for WeightWatcher

This integration test checks matrix selection and the correlation trap diagnostic across every stored two-dimensional tensor and every individual routed projection in the pinned Amazon-FMR/Ergo-bf16 checkpoint. The [initial tests](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50723077724) cover block zero, the two vocabulary matrices, a previously positive control and numerical parity of the memory-bounded implementation.

The source inventory contains 65 shard headers checked against the checkpoint index. The plan expects 32,256 routed projections, 321 other weight matrices, and 63 expert normalization tables. The test treats normalization tables separately because a large mean can create an outlier in a shuffled table. The 639 vectors have no matrix spectrum. The report also retains 192 prior K/Q/V checks with the same WeightWatcher version and checkpoint, separately from the intact QKV tests.

## Correctness checks

- An immutable commit pins WeightWatcher version 0.9.3. Every shard header is rechecked before analysis. Each projection has its own seed. A missing, nonfinite or negative trap result fails verification.
- For experts we read a complete BF16 matrix using its original offset, preserve the packed projection layout with a single local expert, and verify the hash after loading. Source names and indices identify the result. Temporary layer IDs do not identify checkpoint layers.
- The native public analyze path runs with traps enabled. It selects the WW layer ID obtained from describe. It checks matrix dimensions, exact byte hashes, Frobenius energy, the native trap fields and whether the shuffled maximum crosses the corrected threshold. The full-shard test samples a fresh permutation independently of the known-positive regression control.
- For the two 262,144 by 8,192 matrices, large.py performs a global entry permutation before accumulating a float64 Gram matrix in bounded memory. It uses the original WeightWatcher MP fit on all 8,192 shuffled eigenvalues. A direct comparison with public analyze checks both dtypes and a positive control. Only these two rows use this method.
- Matrix counts use one permutation each. The [prior checks](../expert_audit/README.md) illustrate how repeat counts vary. No estimate is substituted for a missing count.
- The workflow collects per-matrix records and commits plots on a separate results branch only after validating the complete matrix inventory. Raw records include either the public API row or the full randomized spectrum for the two large vocabulary matrices.

Run `python check.py plan` to check the inventory. With the downloaded run artifacts in one directory tree, use `python aggregate.py inputs report` followed by `python make_plot.py report/matrices.csv report` to rebuild the output. The aggregator requires both the initial and all-layer run artifacts.
