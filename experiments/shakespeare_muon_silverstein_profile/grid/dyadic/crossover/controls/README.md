# Paired synthetic controls

The 160 controls match the original [December replay](https://github.com/CalculatedContent/rg_optimizers/blob/2c2455b3178d09864c899ed93db724fd4b8d51bf/experiments/spectral_crossover/precision.py#L324-L331) bit for bit on this CPU. They remain separate from trained spectra.

Each of ten matrix shapes has eight seeds. A real Gaussian matrix scaled by 1/√n supplies the unsuppressed member. The other member retains the largest floor(3m/4) singular values via float64 SVD reconstruction. Both matrices then undergo the same thin SVD. Tiny numerical nulls are kept so the resolved-mode tests are reproducible. The SHA-256 digests in [controls.csv](controls.csv) are over ascending little-endian float64 squared singular values.

From the crossover directory, `from controls.replay import load` yields `load()[label]`. To regenerate in place use `OPENBLAS_NUM_THREADS=1 python -B controls/replay.py`. Different numerical libraries may yield last-bit discrepancies. The script records local and reference digests and checks stable rank, resolved count and entropy-based effective rank.
