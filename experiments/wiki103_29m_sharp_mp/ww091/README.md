# Modern-29M: WeightWatcher 0.9.1 released-estimator replay

For the [Full AttnRes AdamW seed-42 paper run](adamw_full_seed42/), use
`adamw_full_seed42/ww29m.sh`. It includes the paired bootstrap and Appendix F
vector diagnostics and saves results under `adamw_full_seed42/results/`.
The commands below cover the original multi-checkpoint replay.

This supplements the original research-prototype audit one directory above.
It analyzes the existing 28,768,896-parameter Modern Full AttnRes AdamW model
on WikiText-103 (seed 42, six transformer blocks; 42 Q/K/V/O/SwiGLU matrices).
It can also replay the separately stored depth-attention AdamW run. No Muon,
retraining, checkpoint modification, or new cloud resources. WeightWatcher
is pinned to the verified 0.9.1 source commit
[bc8ce561b4952fbee1d4a0ac1bea52e3ad594645](https://github.com/CalculatedContent/WeightWatcher/commit/bc8ce561b4952fbee1d4a0ac1bea52e3ad594645).

## Existing machine

From Google Cloud Shell, locate the TPU VM currently attached to the existing
persistent disk **wiki103-seed42-data**, project **tpu-builders-504820**,
zone **us-west4-a**:

    gcloud compute tpus tpu-vm list --project=tpu-builders-504820 --zone=us-west4-a

SSH into the actual existing VM (do not create a new one). For example, if the
original host is still named wiki103-seed42-8:

    gcloud compute tpus tpu-vm ssh wiki103-seed42-8 --project=tpu-builders-504820 --zone=us-west4-a

On the VM, confirm the disk is mounted:

    mountpoint /mnt/disks/rg-data
    df -h /mnt/disks/rg-data

Create a fresh sparse checkout, without touching the training checkout:

    git clone --depth 1 --filter=blob:none --sparse --branch feature/wiki103-29m-ww091-estimator-replay https://github.com/CalculatedContent/rg_optimizers.git ~/rg-29m-ww091
    cd ~/rg-29m-ww091
    git sparse-checkout set experiments/wiki103_29m_sharp_mp
    cd experiments/wiki103_29m_sharp_mp/ww091

Once merged, use main instead of the feature branch. Run setup on the VM
with Python 3.11 or 3.12 (override PYTHON_BIN if needed). It creates an isolated
venv on the mounted disk and installs CPU PyTorch for checkpoint loading, the
pinned WW source, and optional JAX. Existing training and WW environments are
untouched. Setup and replay take the original training lock; they refuse to
interfere with active training. The setup logs resolved dependency versions.

    bash setup.sh /mnt/disks/rg-data tpu

TPU applies only to the two joint estimator residual/Jacobian kernels.
Host CPU still performs SVD and final SciPy optimization. Explicit TPU
availability is checked; no silent fallback. TPU compatibility of the chosen
JAX/libtpu runtime must be confirmed by setup on the VM. JAX_SPEC can override
the default 0.4.38 pin for a compatible host runtime. No additional TPU is
needed if running CPU-only:

    bash setup.sh /mnt/disks/rg-data cpu

## Analysis commands

First run validation-best saved checkpoint, then full chronological campaign.
Both commands reuse completed per-layer receipts.

    bash run.sh /mnt/disks/rg-data tpu --steps best
    bash run.sh /mnt/disks/rg-data tpu --steps all

The same commands with cpu run CPU-only. Use --variant both to include the
original and depth-attention runs, or --variant depth for depth only.
Use --steps 910,1820 for explicit saved/archive step IDs; --steps best
selects the actual saved checkpoint with minimum validation PPL, never test PPL.
Defaults: Full AttnRes, all discovered steps, complete untrimmed ESD, all
vectors and native traps. For the historical omitted-leading-eigenvalue
sensitivity check run with --omit-top 1 (separate default output folder).
The older automatically clipped WW results are retained as archived_*
fields, not relabeled as matched untrimmed estimates.

Default original path:
    /mnt/disks/rg-data/wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50

Default depth path:
    /mnt/disks/rg-data/wiki103-modern-depth-overnight/runs/adamw-modern-depth-b128-lr0.001-e50

If those paths differ on the actual disk, provide --full-run /actual/path or
--depth-run /actual/path. Only step-*.pt files and spectral_records/step-*.json
from the existing inventory contract are analyzed. Saved weights are loaded
with torch.load(..., weights_only=True, map_location="cpu"). No checkpoint
upload or serialization changes. The embedded metrics must agree with the
recorded metrics. Input SHA-256 and configuration are recorded. Per-layer
atomic receipts survive interruption; execution errors are explicit and cause
a nonzero exit. Scientific fit failures are retained (not converted to MLE).
A different config requires a new --out directory. An output folder must be
outside all source run directories. CSVs are regenerated for the requested
scope; use --steps all --variant both for the comprehensive report. Restart
with the same scope to resume. If a transient execution error has been fixed,
remove only its analysis receipt and its step complete.json or use a new
output directory; never remove an original checkpoint.

To run a faster spectra-only audit, supply --no-vectors --no-traps and a
separate --out folder. The default full study deliberately computes both.

## Scientific protocol

* Each checkpoint analyzes all 42 named backbone projections, the tied
  embedding, and every additional rank-two tensor in the saved state. Rank-one
  and other tensors appear in the parameter inventory but cannot have a
  matrix ESD fit. The original backbone average excludes embeddings and
  additional matrices; a separate all-matrices group is available.
* Compare native WW MLE (pl_package="ww"), Sharp MP survival-slope joint fit
  (pl_package="sharp_mp"), Silverstein generalized MP population fit
  (pl_package="silverstein") on exactly the same ascending squared singular
  values and actual rectangular matrix shape. Default no top omission.
  The optional single-mode omission restores that mode for retained ranks.
* For available weights, use WW paired vector SVD (accurate CPU solver).
  Validate normalized ESD against archived exact spectra where available.
  Archived complete ESDs can be refit when weights were pruned; no fabricated
  vectors, traps, embeddings, or missing spectra. Historical archive coverage
  is 42 projections, not the whole parameter state.
* Preserve all native fit diagnostics: alpha, xmin, D, sigma, counts, optimizer
  convergence, alpha bound, effective MP q, bulk mean, overlap, tail weight,
  posterior count, CDF/slope RMSE, Silverstein population fraction/onset/scale,
  full-ESD KS, empirical candidate cutoff, device and precision.
* Silverstein alpha is a **population covariance exponent**, not an empirical
  spectral-tail exponent. Its D is full-ESD KS, whereas MLE and Sharp MP D are
  conditional-tail KS. Averages and confidence weights are computed within
  each method, not used as directly comparable evidence across estimators.
* Use WW 0.9.1's own Frobenius and fitted-onset trace-log ERG functions; save
  both signed gaps, old/new retained ranks, Silverstein empirical-cutoff
  sensitivity and missing crossings. The Silverstein new gap is provisional.
  Candidate rank-matched truncation errors are sqrt(1-retained energy/total
  energy), not inference loss or proof of ECS membership.
* Save spectral norm proxies, trace, effective rank, stable rank, spectral
  entropy, resolved rank and retained energy. Save WW native MP/randomized
  trap diagnostics with native_ prefixes. Native diagnostics are separate
  from the common estimator spectra and may have their own WW conventions.
* For both left and right singular vectors, retain entropy, localization,
  participation, means/variances and high-entropy percentages over all modes,
  cutoff-defined bulk and cutoff-defined tail. Default high-entropy cutoff:
  the 95th percentile of WW entropy on 256 independent normalized Gaussian
  vectors of the same length (seed 42); configurable. This is a descriptive
  dimension-matched null threshold, not a calibrated significance test.
  Record U/V lengths because WW may transpose rectangular matrices. Cutoff
  grouping is not Sharp MP posterior membership or Silverstein population
  membership. Full paired mode data are archived in receipts.
* Store train, validation and test PPL/loss/accuracy if present in original
  checkpoint metadata; never infer missing metrics. Test PPL is monitoring-only.
  Report unweighted, tail-fraction-weighted and within-method native-KS
  confidence-weighted alpha, for backbone, all matrices, K/Q and each role.
  Missing fits and crossings are not zeros. Retain bound flags.
* This is a released-estimator diagnostic replay, not a bootstrap p-value
  study or a truncated-SVD inference experiment. Actual replayed model PPL
  after truncation is handled by the separate historical audit and would
  require a new explicitly specified intervention protocol.

## Outputs

Default /mnt/disks/rg-data/wiki103-29m-ww091-{backend}-omit{0,1}:

- config.json, coverage.json, best.json (validation-PPL/step pairs).
- layers.csv: every matrix × checkpoint × estimator, native metrics,
  explicit failures, archival provenance, recorded PPL, candidate rank
  and both ERG gaps.
- trajectory.csv: aggregate metrics by checkpoint, group and estimator,
  plus observed training/validation/test metrics and valid counts.
- parameter_inventory.csv: complete saved tensor inventory where weights exist.
- records/{full,depth}/step-*/: per-matrix receipts (ESD and paired-vector
  metrics), source hashes, and checkpoint completion manifest.
- Separate timestamped logs under /mnt/disks/rg-data/wiki103-29m-ww091-logs.

Generate plots after replay using the environment selected in setup:

    /mnt/disks/rg-data/wiki103-29m-ww091-envs/venv-tpu/bin/python report.py \
        /mnt/disks/rg-data/wiki103-29m-ww091-tpu-omit0

The setup includes actual WW CPU regression checks and, for TPU/GPU/JAX CPU,
real native Sharp MP and Silverstein fits checked against the CPU reference.
Native TPU qualification and the 29M replay cannot be established until the
real disk and hardware are accessible. No experiment results are asserted by this commit.
