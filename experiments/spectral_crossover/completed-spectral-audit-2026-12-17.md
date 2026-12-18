# Completed spectral replay — 2026-12-17

WeightWatcher 0.9.3 master a1672e7d831eb473f03b016faa554cee8cbd3a55 (PRs 410–412 merged). Replay 50200473872 completed successfully, all 37 shards. Aggregate CSVs: https://github.com/CalculatedContent/rg_optimizers/actions/runs/50200473872/artifacts/17184974868. Per-matrix plots are in the 37 precision shard artifacts.

| Cohort | Attempted | MLE | Slope MP | Silverstein | Matched eligible |
|---|---:|---:|---:|---:|---:|
| SETOL |90|90|60|60|60|
| FashionMNIST |720|720|480|480|480|
| AdamW |80|80|80|80|72|
| SGDM |80|80|80|80|74|
| Muon |80|80|79|59|45|
| Modern29M KQ |24|24|24|24|24|
| JEPA-1k |64|64|57|59|57|
| JEPA-22k |64|64|56|57|54|
| Gaussian-null |80|80|63|41|0|
| Rank-suppressed-null |80|80|64|0|0|
| Total |1362|1362|1043|940|866|

Matched eligibility: status=ok, tested_k>=10, not at_bound, finite rank_alpha for all three methods on a shard/case. Of matched Slope MP alpha<2, 200/358 square and 70/162 rectangular cases have rank_alpha>=2. Median PDF/independent CCDF crossover rank span across bandwidths, divided by full rank, is 68.4%/9.4% (866). JEPA 1K/22K median Slope MP alpha 1.211/1.208; rank-derived sample alpha 1.834/1.820. No Gaussian Slope MP fit tests more than two modes. Sixteen MLE alpha<2 in rank-suppressed controls are 10-mode cases with seven resolved modes and numerical-null cutoffs ~1e-32; report resolved-rank-filtered sensitivity separately. Silverstein resolves zero rank-suppressed controls. No ground truth for trained exponents; comparisons with population alpha are diagnostic, not accuracy claims.

All 6690 original trap calls failed caller bounds. Smoke 50203772346 then succeeded on 20 square/archived calls and failed on 10 rectangular calls. Thin-factor correction at 6f9a1ddc5dbb575e17eeff58128e72b68554c237, new smoke run 50211554674. No trap inference from spectra. Modern29M raw weights remain unavailable; other cohorts have actual-weight vector diagnostics. No retraining or production changes. Full trap-only replay and durable archive of completed results still pending.
