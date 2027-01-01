# WeightWatcher joint MLP numerical regression

Standalone CI snapshot on a disposable branch. Do not merge this tree into main.
Checks the 0.9.6 Slope-MP CPU fit on Gaussian linear and centered quadratic SwiGLU output covariance, including the exchange term. Input weights are read directly as safetensors. See pending.csv for pinned upstream revisions and reference perplexities. No model code is executed. SmolLM2 files are checked against previous SHA-256 digests.

Each block must pass matrix symmetry, PSD, trace, Frobenius norm, rank and tail size checks. An excluded alpha fit remains in the diagnostic log. The eligibility filter requires convergence, no bound hit, finite alpha and tail KS, and at least two leading tail modes. Read MLP_RESULT lines by name and block, and MLP_COMPLETE for the final count. Retain a local copy before job logs expire. No Actions cache or artifacts. Run python regress.py -1 to test the first SmolLM2 checkpoint and indices 0 to 239 for the remaining cases.

Upstream numerical modules from CalculatedContent/WeightWatcher at 18e23e242c9652afe74dd45c2b4758090f506276, Copyright 2018 Calculation Consulting. See ww/LICENSE.txt.
