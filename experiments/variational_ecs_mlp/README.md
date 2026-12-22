# Variational restrictions of the frozen MNIST and Fashion-MNIST MLPs

This study tests whether the subspaces that preserve the classifications of two trained MLPs line up with their largest singular values. The original layers are never retrained.

## Inputs and provenance

We restored both augmented AdamW seeds 33001 and 33002 at the pre-existing epoch 120 endpoint. Each model is 784 → 256 → 256 → 10 with ReLU hidden layers. Each seed uses the same protocol, batch size 256 and learning-rate multiplier 1. Inputs are the original unaugmented images divided by 255, with the archived 55,000 / 5,000 optimization / validation partition and the 10,000 official test images. Checkpoint SHA-256 values, data sources and restoration checks accompany the data.

- [MNIST checkpoints](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43872338938)
- [Fashion-MNIST checkpoints](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43864280628)
- [Input replay](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50950578811)
- [Rank sweep](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50951011296)
- [WeightWatcher Slope-MP source](https://github.com/CalculatedContent/WeightWatcher/tree/9b3b8f601de0ce40333bd1981657b4a85717ad3c)

## Projectors and controls

Write the thin SVD as W = U Σ Vᵀ, with output units along rows. In each selected layer keep W V Q Qᵀ Vᵀ, preserving the original biases and nonlinearities. The columns of Q are orthonormal in a 256-dimensional right singular basis. This includes the full nonzero right spectrum and excludes the 528 null coordinates of the first layer. The final classification layer is frozen. At full rank the original predictions are recovered.

* **svd** retains the first r components.
* **entropy** retains the r original right singular vectors with lowest coordinate Shannon entropy, using the squared vector entries as probabilities.
* **activation** projects the pre-bias outputs onto the leading r eigenvectors of their uncentered second moment on the full training split. This is a left projection and uses all 55,000 training inputs.
* **rotate** optimizes an unrestricted rank-r projector in the thin right basis. The SVD start and an alternative assignment of directions to the Slope-MP tail and bulk are both tried. The alternative swaps about one eighth of the rank across the boundary where feasible.
* **block** has the same two starting allocations but orthogonalizes and rotates each sector separately. It permits bulk membership and forbids coherent rotation across the Slope-MP boundary. It tests two allocations, not all integer splits.
* **joint** optimizes two projectors together at equal r from the SVD start. **joint_svd** is the equal-rank SVD control. The joint result is not a calculation of independent many-body excitation amplitudes.

Each fit uses one of three reproducible samples of 8,192 images from the training split. The optimized objective is KL divergence to the frozen teacher at temperature 2. Each step uses 384 draws, tangent momentum of 0.87, a cosine-decayed step and QR retraction. The starting frame and every 16th step through step 96 compete on validation error, then validation cross-entropy. The best saved validation error is monotone by construction. This is a local optimization. The test set is evaluated at fixed candidates, never used in the objective, for stopping, or in rank selection. The plots average the three test errors within seed and give both independent model seeds equal weight. They do not ensemble predictions. The original saved checkpoints had already been evaluated on the official test sets.

The common ranks are 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192 and 256. Single-layer jobs also evaluate each seed's contiguous Slope-MP posterior cutoff and the trace-log ERG rank when available. At a specified rank the retained spectrum is not refitted. The optional validation summary uses the first common rank within 0.25 percentage points of the dense mean validation error. This is a descriptive tolerance chosen for this study.

## Interpreting the CSVs

For each seed and rank, D is the mean of the three fitted projectors in the original right singular basis. For every mode, p_i = D_ii is its mean occupation and lambda_raw = sigma_i² is its eigenvalue in WᵀW, with no normalization by layer width. Fractional p_i can arise from a single rotation. By contrast natural occupations are the eigenvalues of D. They measure agreement among fits and have no canonical pairing to the original singular values. Both sums equal r. Different seeds are combined after computing these quantities separately.

* ranks.csv records test and validation errors in percent after averaging calibration repetitions within each seed. means.csv combines equal ranks across seeds. replicates.csv preserves each fit.
* occupations.csv records p_mean, population standard deviation p_sd across three fits, coordinate entropy in nats, and the Slope-MP count. offblock_sq is the squared Frobenius norm of the tail-to-bulk block of D, repeated on each mode row. Use once per group. For joint rows the component column identifies the particular layer.
* natural.csv gives occupations of D sorted separately for each fit ensemble. Numerical roundoff at zero or one is retained.
* mixing.csv reports the fraction of occupation past the rank-r SVD prefix and past the Slope-MP tail. These are different boundaries.
* spectral.csv gives Slope-MP and ERG measurements in the uncompressed models. validation_ranks.csv lists the rank selected using the illustrative validation tolerance.

## Initialization check

The [eight additional jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50951567704) repeated every common single-layer rank using just the SVD start, with calibration, optimization, and validation unchanged. The unrestricted arm of this control makes no use of the Slope-MP boundary during optimization. At rank 16 in Fashion-MNIST FC2, the two modes immediately past the fitted cutoff have mean occupation 0.474 with two starts and 0.009 with the SVD start alone. A second initialization can create an apparent peak at that boundary. The error benefit of rotation in FC1 persists with either procedure.

Files prefixed control_ come from this separate sweep. In control_natural.csv, rayleigh is the natural direction's expectation of the original Gram operator. It is not generally one of the original eigenvalues, and for degenerate natural occupations the individual Rayleigh quotients depend on the eigensolver's choice of basis. initialization_check.csv compares the two protocols by seed and rank. first_two means mean occupation for modes k+1 and k+2, immediately after the fitted contiguous tail.

## Replay

Use the rank sweep and initialization control artifact folders under raw/, named as in the two linked Actions runs. Run python aggregate.py, python summarize_control.py, then python atlas.py for the PDF or python plot_ecs.py for PNG figures. With aggregate data already in combined/ the last step alone is sufficient. Plotting uses Python 3, NumPy, pandas, matplotlib, reportlab and pypdf. The two historical workflow specifications are preserved in restore.yml and rank_sweep.yml. The branch workflow chains restoration to both sweeps for fresh replays while the source artifacts remain available. The original input archives are on GitHub Actions and have limited retention.
