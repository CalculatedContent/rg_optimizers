# SETOL checkpoint replication and multiplicative spectral deformation

10 December 2026. This experiment tests the retained-subspace prediction from [SETOL §6.2 and Figure 17](https://arxiv.org/pdf/2507.17912#page=83) on MLP3 and Tiny Shakespeare.

## What reproduced

* At LR 0.32, five MNIST first hidden layers averaged 1.968 for the conventional WW slope and 2.055 for the fourth-order MSD slope. Mean WW and ERG ranks were 165.0 and 158.6 out of 300. One exact match occurred. Mean test accuracy after WW truncation of FC1 and FC2 was 97.750% versus 97.786% for the full model. Predictions changed on 40.6 out of 10,000 images on average.
* Tiny Shakespeare seed 1340, step 20,000, K2 had filtered slope 1.977 and ranks 59 and 59. Its single-layer truncation changed 112 decisions and cost 10 correct answers. In seeds 1341–1344, 31 of 96 projections had filtered slopes within 0.10 of 2. Their median absolute gap was 13 against 36 for the remainder. None had an exact match. In the 20 selected Q or K projections, joint WW truncation shifted mean accuracy by −0.0139 percentage points and changed 698.5 of 55,769 validation predictions per seed.
* A separate local simulation of 800 matrices with Pareto population density exponent 2 found lower mean absolute exponent error with the new slope across the two shapes. It had zero exact WW–ERG rank matches. The population tail index alone does not set the normalized cutoff. Small changes in aggregate errors do not ensure equality for individual examples.

## Pinned GitHub Actions runs

| Run | Inputs and outputs |
| --- | --- |
| [Training and pilot](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48641196478) | 30 new MNIST models, split indices, histories, pilot reconstruction |
| [Five SGDM runs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48641625757) | Recreated initial weights and extracted archived steps 2,000 and 20,000, with identity and loss checks |
| [Native WeightWatcher](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48643095488) | 180 final-layer fits and 180 paired PyTorch MNIST split checks |
| [Full independent evaluation](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48643960726) | SVD ranks and predictions in NumPy, including early checkpoints and consistency tests |

The first attempt at the last workflow stopped on the validation-byte checksum. The successful run checks the token range, losslessly stores uint16 IDs as uint8 to match the original corpus fingerprint, and checks the same hash. All native and independent final PL ranks, ERG ranks and signed gaps matched. All paired MNIST correct and changed counts matched. The GitHub and local NumPy results had identical saved integer arrays.

## Data and scope

- [Original SETOL training code](https://github.com/charlesmartin14/SETOL_experiments/tree/956b30540b013c34feafc2ffa7bf03859a2d394e/pytorch). Original trained MNIST tensors were not found in the inspected sources. The runs implement the all-layer learning-rate grid with explicit seeds and split reuse. They are fresh reproductions. Training uses a 784–300–100–10 ReLU network, Xavier-normal weights, zero biases, cross-entropy, SGD, zero momentum and weight decay, batch size 32, training-loss patience three with a 0.0001 improvement criterion. The last checkpoint is used. The historical seed handling and stochastic routines differ. The four MNIST IDX files are checksum-checked against known MD5s in replay.py.
- [Shakespeare source and checkpoints](https://github.com/CalculatedContent/rg_optimizers/tree/c98a8d5b6d5828da2b6c2fd2d98291dcc2997eb8/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay/runs). These are the original SGDM model weights at the two saved steps. All seeds see the same validation text. The near-two selection was set after the 1340 pilot, before examining the other final checkpoints. The minimum-20 sensitivity analysis followed inspection of two short fits. Early checkpoints use the same training trajectories.
- [WeightWatcher revision](https://github.com/CalculatedContent/WeightWatcher/tree/69881fe07cedd1c4f640096f69d3b594afb8a988/weightwatcher). The classical scan is unclipped on MNIST and uses clip_xmax on Shakespeare. Set ERG=True. The rank gap is ERG minus the WW retained count. The ERG rule crosses below zero in the cumulative log after dividing the squared singular values by their full mean. The fourth-order estimate does not use the selected WW lower cutoff or the gap. It is experimental. The 5% window uses the separate fitted analytic survival curve. No intervention retrains or rescales the weights.

## Reading the tables

- [MNIST layer summaries](mnist/layers.csv), [truncation averages](mnist/truncation.csv) and [individual spectra and ranks](mnist/results/spectra.csv).
- Shakespeare [final ranks](multiseed/ranks.csv), [gaps](multiseed/gaps.csv), [seed summaries](multiseed/summary.csv), [two short rank fits](multiseed/rerank.csv), [early results](early/metrics.csv) and [pilot metrics](shakespeare/metrics.csv).
- [Synthetic α = 2 study](alpha_two_summary.csv). Run alpha_two.py from this directory to recreate the trial table. This separate calculation uses the same local WW scan and MSD prototype.
- [Numerical cross-checks](layer_crosscheck.csv) and [functional checks](functional_crosscheck.csv). The rows compare the independent NumPy calculation to the native library. Changes in accuracy are percentage points and CE is measured in nats. The simulation and report generation were performed separately from the four Actions runs.

## Reproduce

Use Python 3.12 on Linux. In the download edition, extract both archives into the same directory, enter SETOL and run python restore_initial.py to reconstruct redundant initial files and verify hashes. The data under github/ and all calculated results are already included. Run python verify.py to check the tables against native outputs and stored predictions. The archive also contains the PDF, raw plots, uncompressed report source, the optional guard.py analysis, and the theory module.

For a branch checkout, work from this experiment directory. While the Actions artifacts are retained, the following commands recreate the inputs. Skip this block if using the two local archives.

```bash
REPO=CalculatedContent/rg_optimizers
gh run download 48641196478 --repo "$REPO" -p 'setol-*' -D github
gh run download 48641625757 --repo "$REPO" -n sgdm-five -D github/sgdm-five
gh run download 48643095488 --repo "$REPO" -n msd-native-verification -D github/msd-native-verification
cp github/sgdm-five/seed_1340/final.npz shakespeare/final.npz
python -m pip install -r shakespeare/requirements.txt
python - <<'PY'
import numpy as np
t=np.load('github/sgdm-five/seed_1340/validation.npy')
assert t.min()>=0 and t.max()<65
np.save('shakespeare/validation_ids.npy',t.astype(np.uint8))
PY
```

To recompute the core measurements from the exported tensors, use a working copy. The scripts overwrite the corresponding output tables.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -r shakespeare/requirements.txt
python mnist/compare.py --force
python summarize_mnist.py
python multiseed/multiseed.py
python multiseed/summarize.py
python multiseed/profiles.py
python multiseed/rerank.py
python early/early.py
python early/individual.py
python verify.py
python alpha_two.py
```

To repeat the training or native measurements in a clean environment, follow the workflow files in .github/workflows in the repository. The exported copies are checkpoints.yml, five.yml, native.yml and evaluation.yml. For fresh runs, use their new IDs when downloading artifacts. To reproduce the pilot in the ZIP, see shakespeare/README.md. Rebuild the report in the ZIP with python visuals.py and python report.py after restoring results. The PDF script expects DejaVu Sans on Linux. The report text gives the original run numbers and does not dynamically reinterpret changed experiments.
