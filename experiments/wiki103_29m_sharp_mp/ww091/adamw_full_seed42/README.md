# WikiText-103 Modern-29M · Full AttnRes · AdamW · seed 42

This run compares WWFit, Slope MP and Silverstein on the 42 transformer
projections and the tied embedding. The paper's historical MLE provides a
separate sensitivity check and the common bootstrap generator. The full study
uses the lowest validation perplexity among saved, trained checkpoints.
Every analysis runs on host CPUs. No retraining or manual file transfers are
required. Nothing pushes to GitHub automatically.

## Check out just this run

```bash
git clone --depth 1 --filter=blob:none --no-checkout \
    --branch feature/wiki103-29m-ww091-estimator-replay \
    https://github.com/CalculatedContent/rg_optimizers.git ~/rg29m
cd ~/rg29m
run=experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42
git sparse-checkout set --no-cone "/$run/"
git checkout
cd "$run"
```

## On the Linux machine with the checkpoint

```bash
bash ww29m.sh local
```

The default input directory is
`/mnt/disks/rg-data/wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50`.
If the run is elsewhere, pass its directory as the next argument. The launcher
reads `step-*.pt` with CPU PyTorch and `weights_only=True`. It uses
`metrics-*.json` and `spectral_records/step-*.json` where available.
Ties go to the earlier step. The test split never selects weights.

To keep a local run going after logout, run the following instead.

```bash
mkdir -p .work
nohup bash ww29m.sh local >.work/run.log 2>&1 </dev/null &
tail -f .work/run.log
```

## From Google Cloud Shell

Run these commands in this folder when the disk is attached to a ready TPU VM
or to the dedicated analysis VM.

```bash
bash ww29m.sh check
bash ww29m.sh start
bash ww29m.sh status
```

The client checks `wiki103-seed42-data` in project `tpu-builders-504820`,
zone `us-west4-a`. The host checks out this exact commit from GitHub and
runs in the background. The Cloud Shell session may close. Keep this checkout
at the same commit until collection finishes. When status says COMPLETE, run

```bash
bash ww29m.sh get
```

The client verifies the archive and file checksums, then places the files
in this checkout under `results/step-XXXXXXXX/`. No web uploads are involved.

If the disk is unattached, `bash ww29m.sh create-cpu` explicitly creates a
billable eight-vCPU Debian VM, attaches the data disk read-only and sets a
24-hour stop timer. Follow with `bash ww29m.sh start`. If the helper stops,
use `bash ww29m.sh resume-cpu` and then `start` to resume the analysis.
If the original TPU is STOPPED, `bash ww29m.sh resume-tpu` explicitly starts
that billable TPU. The script never stops or deletes a TPU. After collecting
and checking the results, `bash ww29m.sh stop-cpu` stops the helper, and
`bash ww29m.sh delete-cpu` removes the dedicated helper and its boot disk.
The boot disk incurs storage charges until deleted. Both actions preserve
the training disk.

## Results and reproducibility

The launcher sets up a private Python 3.11 or 3.12 environment and pins
[WeightWatcher 0.9.1](https://github.com/CalculatedContent/WeightWatcher/commit/bc8ce561b4952fbee1d4a0ac1bea52e3ad594645).
It caches completed batches of ten draws under `.work/cache/`. Repeating the
same command reuses matching batches. Only finished output folders appear
under `results/`. Repeated completions receive separate timestamped folders.
Run `sha256sum --check SHA256SUMS` inside one of those folders for verification.
`provenance.json` records the best recorded and best saved validation PPL and
step, checkpoint hash, and analysis settings. `rg_revision.txt` and
`versions.txt` record the code revision and environment. The outputs exclude
checkpoint tensors, raw vectors, optimizer states and tokens.

To run the CPU regression tests without loading training data, use

```bash
bash setup.sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .work/venv/bin/python -m unittest -v test_analysis
```

## Files and interpretation

- layers.csv gives every matrix and method, including failed and short fits.
  The 42 backbone matrices define the summary. The tied embedding and any
  additional matrices have their own rows. observed.csv precedes resampling.
  coverage.json records exclusions. parameter_inventory.csv includes norms.
- WWFit is the original WeightWatcher MLE at its default eigenvalue threshold.
  Slope_MP is sharp_mp. Silverstein estimates the population exponent. Thamm_MLE
  reproduces the historical likelihood cutoff search with its xmax-normalized
  CDF for the Appendix D sensitivity analysis and bootstrap generator.
- ks is the two-sided conditional Pareto KS distance after removing the smallest
  test value. loglog_rmse compares natural log survival at midranks to the
  fitted Pareto slope at the test cutoff (Eq. 23). native_D uses a different
  convention per method, including full-spectrum CDF KS for Silverstein.
  For Slope MP, k_test counts values above or at both the fitted MP edge and
  continuous tail onset. k_keep uses posterior membership. Silverstein uses the
  leading sample modes implied by its population mass. Tests require at least
  ten values for Slope MP and Silverstein. Short tails are flagged.
- The 360 draws per matrix use the same empirical bulk and historical fitted
  Pareto generator across eligible methods. Each method reselects and refits.
  With h exceedances and b failed refits, the lower and upper bounds are
  (1+h)/361 and (1+h+b)/361. A lower bound of at least .05 passes, an upper
  bound below .05 fails, and the remaining cases are unresolved. Only point
  identified p-values appear in p_value. bootstrap_plan.csv and refits.csv.gz
  record seeds, draw hashes, refits and failures. These are calibration checks
  under a shared reference distribution. The eigenvalues are dependent.
- energy_keep sums over the fitted set. relative_F_error describes the
  corresponding SVD reconstruction. erg_gap_old and erg_gap_new subtract
  k_keep from the arithmetic and geometric crossing ranks. Missing crossings
  stay empty. No truncation inference or new perplexity evaluation occurs.
- spectra.npz stores descending squared singular values. membership.json lists
  zero-based retained indices. modes.csv.gz contains both sides of every mode
  in the stored weight orientation. u is left and v is right. vectors.csv
  summarizes all, retained and discarded modes by side. entropy is normalized
  Shannon entropy of squared components. ww_entropy uses histogram bins.
  ww_participation is L2/L4. ww_localization is L1/L-infinity. pr is 1/IPR.
  max_mass is the largest squared component. Low/high flags use the 5th and
  95th percentiles of 4,096 Gaussian controls at each dimension. See
  null_thresholds.json. localized_any is descriptive.
- matched.csv and appendix.tex compare all three requested methods and repeat
  the grouping with the historical baseline. Compile with graphicx and put
  attention.pdf alongside the LaTeX main file. The figure combines the three
  methods for all key and query layers. If available, previous_measurements.csv
  preserves older clipped fits. archived_spectra.npz and archive_index.csv
  preserve available spectra at other steps without rerunning the bootstrap.
- See CalculatedContent/rg_optimizers at 9754a3358d2f6c0cd4bbf31977a0cf2e495777c5
  for the checkpoint reader conventions and e4f34b13b1956524013caae698463f947a61bcc4
  for experiments/estimator_paper_followup/real_thamm and the localization code.
