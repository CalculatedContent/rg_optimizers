# Restart of the December 10 paired sweep

The restart uses three specific GitHub Actions runs.

- [Main sweep](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48699110765) supplies the 91 synthetic, 36 SETOL and 80 architecture jobs. Its original 48 SGDM failures remain in the history.
- [Corpus repair](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48700412293) replaces all 48 SGDM jobs. It verifies the original Tiny Shakespeare SHA-256 and checks the full-rank replay before evaluation.
- [Independent replay](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48704154249) checks recorded validation losses at steps 0, 2,000 and 20,000 for seeds 1340 through 1344. It also exercises L2 Q full and truncated SVD at seed 1344, step 20,000. The truncation uses the reference MLE rank as an execution test.

The reconciliation workflow checks new artifacts as they arrive. One worker checks at four-minute intervals, in up to nine consecutive 305-minute windows. The remaining windows exit promptly once all source runs have ended. No refill starts while a source run is active. A failed independent replay or exhausted monitoring window stops the merge.

The inventory covers 390 SGDM matrices, 390 architecture matrices, 180 SETOL matrices and 3,192 synthetic matrices. Each original and each of the eight shuffled controls per real matrix has 109 estimator attempts under each of two top-mode conditions. The expected total is 2,579,376 rows. An unresolved fit remains visible. In particular the SETOL output matrix has nine modes after omission, below the reference MLE minimum. Shard 1 of each architecture has zero assigned IDs under the original hash.

The recovery plan admits each fully validated matrix once. A real retry replays the original shard's random draws as far as necessary, running inference only on missing IDs. A synthetic retry regenerates the seeded job and admits only the missing IDs. This preserves the original random stream. Each replacement gets one automatic attempt.

Use the comprehensive-merged-summary artifact to check coverage_check.json, summary_manifest.json, status_counts.csv and real_original_fits.csv.gz. Individual source run summaries have partial scope. The merged tables report descriptive summaries and preserve the original results, including ERG gaps and held-out intervention metrics. A successful replay alone says nothing about whether an exponent is exactly two or whether low-rank accuracy is preserved.
