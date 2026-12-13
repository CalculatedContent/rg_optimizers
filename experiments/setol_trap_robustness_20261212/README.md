# SETOL: high-learning-rate correlation traps and cross-permutation robustness

External research experiment; does not modify WeightWatcher or its test suite.

## Protocol

Reproduce the learning-rate intervention in [SETOL §6.5 / Fig. 25](https://arxiv.org/html/2507.17912#S6.SS5), using the [original Keras MLP3 learning-rate notebook](https://github.com/CalculatedContent/WeightWatcher-examples/blob/098c7626261b0134ba1e2124744b92051fc0c4b4/WW_MLP3_LearningRates.ipynb). The published appendix describes summing minibatch cross entropy, but the executable notebook uses Keras SparseCategoricalCrossentropy with its default mean reduction. We follow the notebook, explicitly using mean CE. The notebook's displayed sweep stops at 0.1; the 0.16 and 0.32 arms are taken from the published figure, not from saved notebook outputs.

- MNIST (54,000 fit, 6,000 validation, official 10,000 test), float32 inputs in [0,1].
- 784 → 300 → 100 → 10, ReLU/ReLU/softmax, GlorotNormal, zero biases.
- Plain SGD, no momentum or weight decay, batch size 32, constant LR 0.16 (16×) versus 0.32 (32×).
- Seeds 1–5, matched initialization and deterministic Keras shuffling, verify initial SHA-256 per pair.
- Early stopping on online training loss, min_delta 0.0001, patience 3, restore callback-best weights. Cap 1000 epochs and 100 minutes per training job. Record divergence, early stopping and cap separately. No test-based selection.
- The paper and notebook originally used the same fixed initialization seed in each run; five independent paired seeds are our predeclared extension.

## Measurements

Screen FC1 at every epoch (including epoch 0) using a fixed entry permutation independent of training and the robustness analyzer, the existing MP fit and its TW-corrected threshold. Preserve both squared-singular-value spectra divided by N, both edges and trap count. A positive screen is a candidate, not proof that the trap direction is repeatable. A failed fit is an error, not a zero count.

Preserve complete checkpoint weights at initialization, first positive post-initialization screen (if present), callback-best and actual final finite epoch. First positive is not called de novo if initialization already contained a trap. Evaluate train/validation/test accuracy and loss on those saved weights.

At every retained checkpoint, transfer the exact dense kernels and biases to a read-only PyTorch mirror (no retraining or parameter changes) and call the actual public analyze_trap_robustness API from WeightWatcher PR #405, pinned to a3411db11b299f3a2ac16164e938da00b0d772e5. Analyze FC1/FC2/FC3 together, two permutations per layer, threshold 0.9; save the matched and unmatched trap table, Frobenius/left/right overlaps, subspaces and counts. The analyzer uses its own seed, distinct from the screen. Record standard WW MLE alpha separately. All peak coordinates are in PyTorch out-by-in weight orientation (transpose of Keras kernels).

## Evidence and interpretation

Report initialization, first candidate, best and final independently for every arm/seed. Plot original/randomized ESDs with MP/TW cutoff, trap trajectory, paired best-loss results. Reproducibility alone does not prove a harmful correlation structure. The key experiment is whether training at 0.32 actually generates a reproducible FC1 trap absent at initialization and/or the paired 0.16 control. If not, report non-replication rather than injecting an artificial trap or choosing a favorable seed. Compare accuracy and alpha as supporting measurements, not selection rules. Count changes across epochs are not a cross-epoch identity match.

GitHub Actions retains per-run checkpoint weights, raw spectral data, CSVs, plots, and aggregate paired results. The notebook uses 1000 as epoch cap; a wall-time-capped run is not equivalent to a converged run. No claim of successful reproduction before results are available.
