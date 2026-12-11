# WikiText-103 29M: Sharp MP, ERG and truncated-SVD replay

## Purpose
Compare the original seed-42 AdamW Full AttnRes and Full AttnRes + Depth Attention models (both 28,768,896 parameters), not the gated/hybrid variant. No training, no new cloud resources, no modifications to original checkpoints or existing environments. This is a dedicated analysis folder on main; the existing training PR is not merged as a side effect.

## Run on the already provisioned TPU VM

From Cloud Shell, connect to the original VM using the existing project/zone/VM settings:
```bash
gcloud compute tpus tpu-vm ssh wiki103-seed42-8 --zone=us-west4-a --project=tpu-builders-504820
```

On the VM, with the original labeled data disk already mounted at /mnt/disks/rg-data, use a fresh sparse checkout so no training checkout is touched:
```bash
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/CalculatedContent/rg_optimizers.git ~/rg-29m-sharp-mp-audit
cd ~/rg-29m-sharp-mp-audit
git sparse-checkout set experiments/wiki103_29m_sharp_mp
bash experiments/wiki103_29m_sharp_mp/launch.sh /mnt/disks/rg-data all tpu
```
For spectral-only CPU work use `fit cpu`; to run the saved SVD stage use `svd tpu` (or `svd cpu`). The CPU path requires no accelerator but full-corpus inference can be slow. The script takes the original training lock, refuses to run if the disk is unmounted or a training campaign is active, and uses the existing pinned environments. It does not mount, allocate, resize or stop anything. Environment overrides: FULL_RUN, DEPTH_RUN, AUDIT_OUT, WW_PYTHON, TRAIN_PYTHON, FIT_WORKERS, EVAL_MICRO, SVD_CONDITIONS (default base,sharp,erg,r25,r50,e88). For separate stages additional audit.py flags may be supplied after the three positional launcher arguments. Use the same output folder for resume.

Default full run: /mnt/disks/rg-data/wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50
Default depth run: /mnt/disks/rg-data/wiki103-modern-depth-overnight/runs/adamw-modern-depth-b128-lr0.001-e50
Both are inferred from their original launchers; the actual filesystem must be checked on the VM. Explicitly override either if the actual run is elsewhere.

## Protocol
- Read all checkpoint metrics and original spectral_records; select the actual lowest recorded validation PPL among trained saved checkpoints separately for each model. Report the overall recorded minimum too, and flag if its weights were pruned. Never select on test PPL. A pruned checkpoint can be refitted only if its complete 42-matrix archived exact ESD is available; it cannot be subjected to an SVD intervention.
- Preserve original native WeightWatcher results, including original alpha, KS, fitted tail size, and ERG gap. Extract spectra anew using WeightWatcher.get_ESD with original WW commit ed0ea2a308ca052588c700d2a4b774934111c2b1 for every available weight state. Compare normalized ESDs with the original stored spectra; mismatch is a hard failure. If only archived spectra remain, mark that provenance explicitly. When original fit rows are missing but weights survive, rerun the original clip_xmax analysis; distinguish it from the archival measurements.
- Reuse grid.fit from Shakespeare commit 214f973dbe8a2e0b9d0c2cd7512dfccce3ef3d67, configuration sharp/effective/free/survival_slope, excluding the largest eigenvalue, no marginality target. Record all 42 original backbone projections: 6 blocks times Q,K,V,O,MLP gate/up/down. The historical whole-model average means these 42 matrices, not embeddings or rank-one norms. In addition report combined K/Q and each role. Use the same selected-tail KS as the Shakespeare plots, weight (k/M)/(D+0.02). Retain bounded fits with flags; report interior-only sensitivity and unresolved coverage. Empty tails receive no weight.
- ERG: cumulative sum of log(lambda/gauge), descending, positive eigenvalues only, first negative crossing after nonnegative; also record nearest absolute crossing. Compare fixed full-spectrum mean, e times onset (alpha=2 control), and onset times exp(1/(alpha-1)) (new alpha-dependent gauge). Report signed gaps relative to the posterior count and separately relative to the restored leading mode for actual top-rank SVD. Absence of a crossing is missing, not zero. The alpha-dependent residual is a consistency diagnostic, not an independent test of marginality.
- SVD: six K and six Q matrices, simultaneously, actual rectangular shapes (Q and K do not have equal shorter dimension). Baseline untouched; Sharp MP top k+1; new ERG rank; fixed 25% and 50% of each matrix rank; matched 88% per-matrix energy. If posterior-selected indices are non-contiguous, report this: top k+1 is rank-matched, not an exact posterior-mask intervention. No rescaling or retraining. Each condition starts from the original weights and uses the original decoder code and exact archived train/validation/test token streams, all internal next-token targets. Use the original evaluator with 1,024 context; record absolute and relative changes relative to freshly evaluated intact checkpoint. Check intact against archived PPL (default 0.5% relative tolerance for runtime/precision differences). An absent archived full-train reading is marked absent, never replaced by minibatch PPL. Run base first. Unresolved or empty tails, missing ERG crossings, or baseline mismatch fail rather than silently choosing ranks.
- Per-step atomic JSON contains ESDs, original and new raw fit results, ranks and provenance; checkpoint fingerprints permit restart. For SVD the selected weight file is SHA256-verified, and per-split progress is durable. A fresh output directory is required if changing scientific conventions. No statistics are invented for weights not present.

## Outputs
All outputs are under /mnt/disks/rg-data/wiki103-29m-sharp-mp-audit unless overridden: records/{full,depth}/step-*.json; layers.csv; trajectory.csv; best.json; plots/ (old/new alpha versus step and perplexity, K/Q per block, gap); svd_perplexity.csv; svd_ranks.csv; svd/ paired evaluation receipts. The plots use no interpolation at missing checkpoints and lines are guides between measured points. The fit stage and SVD stage can be restarted separately. The implementation is unvalidated on the actual TPU/data disk until execution there.
