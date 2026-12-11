# Sharp MP refits for Shakespeare

The original SGDM and native AdamW archives retain fewer weight states than validation records. This analysis recovers the historical SGDM ZIPs from version control, unpacks the original continuation artifacts and includes embedded validation-best states. It uses the original five seeds 1340–1344 and excludes the separate warmup and modified AdamW studies. The five architecture controls each supply initial, best and final weights from seed 1340.

Each checkpoint contributes 26 matrices. The parser splits packed QKV weights by row, verifies tied token and output embeddings, and counts the tied weights once. Both optimizers use the same frozen initialization for each seed. The analysis verifies the step-zero losses agree and uses the recovered SGDM initialization for both. It checks duplicate states by SHA-256 and caches the fit only for identical spectra and dimensions.

The fit uses the parent directory's grid.fit function with sharp, effective, free and survival_slope. It removes the largest eigenvalue from each fit and uses the reduced shape (M−1, N). The fitted aspect ratio and scale are free. No penalty targets an exponent of two. Diagnostics retain the raw optimizer output, convergence flag, 1.02–6.5 bound flags, and posterior count k. A fitted exponent with k = 0 gives no evidence for a power-law tail. The fixed ERG diagnostic compares the trace-log crossing against k using the original full-spectrum mean. The e_onset columns provide the separate e times onset convention for comparison. Missing crossings stay empty.

Run the workflow named Shakespeare Sharp MP at every archived state. It requests read-only repository access and uploads the raw spectra, per-matrix fits and PPL schedule. The archived Actions inputs have retention limits. After downloading the results, the refits can be reproduced offline with the two commands below from this directory and a results directory containing spectra.jsonl. Use Python 3.12, NumPy 2.3.5 and SciPy 1.17.0.

```bash
OPENBLAS_NUM_THREADS=1 WORKERS=4 python refit.py results
python check.py results
```

Only use the checkpoint reader with the frozen, trusted project archives. No model training is performed.
