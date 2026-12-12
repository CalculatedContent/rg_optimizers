# Data recovery update — 2026-12-10

This updates the readiness and execution-location entries of PROTOCOL.md; the scientific validation protocol is unchanged.

## Fashion-MNIST: original GitHub Actions archives located

All of the following runs completed successfully, and their archive artifacts are currently listed as unexpired. Use the original checkpoint bytes, matching architecture and data split; run an independent inference replay before admitting them into the estimator study.

- [Fixed epoch 20 clean restart](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43711325491): committed result summary reports 120/120 completed and verified models, 5 seeds 31001–31005 × 8 settings × 3 optimizer arms (SGDM, AdamW and magnitude-only graft). Architecture 784→256→256→10. Artifact IDs by seed: 14161782499, 14161682997, 14161339165, 14161905262, 14161518692. Each archive is approximately 233 MB.
- [Fixed epoch 20→60 verified continuation](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43793781330): same 120 trajectories, not 120 additional independent models. Artifact IDs by seed: 14195083851, 14195791443, 14196100644, 14195467307, 14195877188. Each archive is approximately 338 MB. Audit artifact 14196061260. Verify completeness and available checkpoint epochs from the actual archive contents.
- [Native AdamW 120-epoch paired augmentation diagnostic](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43864280628): two seeds 33001 and 33002, augmentation on/off; four trajectories, intended to retain every epoch 0–120. Seed artifact IDs 14226930099 and 14226668097. Backup [run 43878167416](https://github.com/CalculatedContent/rg_optimizers/actions/runs/43878167416), manifest artifact 14231845100. Verify archived checkpoint count and original validation/test predictions before selecting minima.

Prioritize the existing archives instead of retraining. Retain initial, minimum-validation-loss, fixed epoch20/60/120 and representative trajectory checkpoints. Select optima using validation only. All optimizer comparisons are paired; do not treat repeated epochs, matrices or settings as independent seeds. The small output matrix has only ten modes and may not support meaningful exponent fitting.

## Separate TPU repository

User requested a separate GitHub repository for TPU execution rather than a TPU subdirectory of rg_optimizers. Proposed name: CalculatedContent/power-law-fit-tpu (not created yet). The CPU research protocol and common estimator source remain in rg_optimizers; TPU project pins the exact estimator revision and the original Modern-29M model source revision, and pulls the experiment on the existing TPU VM.

Original model source: branch wikitext103-modern-attnres-20261207, known commit 0c33356fa22d15ef6b457db0140f71922690d80f; check actual on-disk source-sha. Checkpoint directory: /mnt/disks/rg-data/wiki103-modern-attnres/runs/adamw-modern-attnres-b128-lr0.001-e50/. Preserve the original token files, checkpoint metrics and hashes. Run full-spectrum fitting, CPU/native TPU SVD parity, baseline inference and individual/joint truncated-SVD interventions. Keep weights on the private persistent disk; transfer only authorized staged inputs/results. No new TPU allocation, training, disk modification or public upload without explicit need and authorization. No claim of live disk access or recovered checkpoint tensors yet.

The separate repository still requires creation through GitHub or an authenticated command-line session; the current connector supports modifying existing repositories, not creating new ones.

## Residual Shakespeare update

All five architecture replay jobs in [run 48680103982](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48680103982) completed successfully, exporting initialization, validation-selected and endpoint tensors with evaluation data. Artifact IDs: m3_qk 16471456516; m3_full 16470798599; realformer 16470703834; bounded_streams 16471808164; qk_projection_mix 16471621126.
