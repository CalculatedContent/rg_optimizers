# Ettin final checkpoint pilot (WeightWatcher 0.9.5)

## Original pilot

[Run 52009310622](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52009310622) used [95bf227](https://github.com/CalculatedContent/rg_optimizers/commit/95bf227033128c803e0f1b8d0cb18d39504d2389). Its inputs, estimator calls and results stay associated with that revision.

Separate from the ongoing ladder queue. Six publisher-final causal decoder releases: 17M, 32M, 68M, 150M, 400M, 1B, one per size. Final released weights are used as the endpoint proxy, not claimed to be the minimum measured validation loss. Freeze main SHA and actual weight-file LFS SHA256 in the validation job, archive the resolved plan, and never download executable model code. Standard 64 x 256 WikiText-2 test targets before spectra; pinned dataset. No full training trajectory yet. One model at a time, small first.

WeightWatcher master commit 1bdc370e446a772f0c77f62ea8905817bab9ccc9 (0.9.5). Explicit MLE/WWFit and Slope-MP separate fits preserve each estimator's diagnostics and ERG metrics; Gram effective rank is computed directly. Native learned matrices include tied vocabulary weights once and auxiliary prediction-head dense weight. The packed MLP Wi is counted once in native averages; up and gate slices are included only in logical projection groups. Report arithmetic, harmonic and direct Gram-effective-rank-weighted arithmetic alphas for K, Q, K+Q, all projections and all native matrices with valid fit counts; retain raw failures.

## Future endpoint measurements

Follow the [shared multi-estimator protocol](README.md#multi-estimator-protocol). The same pinned 0.9.5 checkout now computes both estimates in one call per matrix. Keep the independent diagnostic rows, original perplexity gate, pinned input manifest, native inventory and one-model concurrency.

An ordinary push to `experiment/ww-ettin-endpoints-1226` runs offline tests only. Only an explicit push message of `Run WW ettin_endpoints` resolves and launches a fresh six-release pilot. Never use this full launch for repairs. Recover missing releases only from the archived pinned input plan.
