# Key and query spectra with WeightWatcher 0.9.3

[Start with the 92-page report](results/report/01-KQ-Atlas.pdf) · [Matrix index](results/report/index.csv) · [Measurements](results/report/measurements.csv) · [Seed statistics](results/report/seed_statistics.csv) · [Individual plots](results/report/plots)

The main report includes every block of seed 1340 AdamW, SGDM and Muon control, the two Modern-29M checkpoints and the endpoints in depth of both I-JEPA encoders. Five companion volumes complete the 392 distinct spectra, one matrix per page.

| Volume | Additional matrices | Pages |
|---|---|---:|
| [02-AdamW.pdf](results/report/02-AdamW.pdf) | Seeds 1341–1344, best and final |64|
| [03-SGDM.pdf](results/report/03-SGDM.pdf) | Seeds 1341–1344, best and final |64|
| [04-Muon.pdf](results/report/04-Muon.pdf) | hold005, hold010, hold020 and momentum99 |64|
| [05-I-JEPA-1K.pdf](results/report/05-I-JEPA-1K.pdf) | Encoder blocks 1–30 |60|
| [06-I-JEPA-22K.pdf](results/report/06-I-JEPA-22K.pdf) | Encoder blocks 1–30 |60|

## What the spectra show

The 240 square Shakespeare matrices have median low-spectrum density exponent β = 0.55. Fitting a Hill slope to the largest 80% gives median α = 1.34. Restricting exactly the same spectra to the largest 10% gives 2.93. Modern-29M's rectangular keys also show strong sensitivity. These observations support cutoff sensitivity but cannot isolate the causal effect of squareness.

Among 376 converged Slope-MP fits, MLE gives α below 2 in 44 of 86 cases with cutoff inside or at the estimated MP upper edge, versus 40 of 290 above the edge. The fitted edge and the MLE cutoff depend on the same spectrum. All comparisons are descriptive.

| Validation minimum | Matrices | Median MLE | Median Slope-MP | Median Silverstein |
|---|---:|---:|---:|---:|
| Shakespeare AdamW |40|2.788|1.921|1.960|
| Shakespeare SGDM |40|2.161|1.959|1.954|
| Shakespeare Muon |40|5.452|3.005 (39)|4.393 (39)|
| WikiText-103 AdamW |12|2.784|2.533|2.381|

On 285 matched successes, MLE wins 146 upper-decile log RMSE comparisons, Slope-MP 59 and Silverstein 80. This diagnostic compares implied Pareto slopes on one empirical window. It cannot validate a population model by itself. The exponent 2 never enters model selection.

## Inputs

- [Shakespeare recovery](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50147172663) uses the restricted tensor reader at `214f973dbe8a2e0b9d0c2cd7512dfccce3ef3d67`. The five AdamW and SGDM seeds 1340–1344 end at 100k and 200k. The five [Muon schedules](https://github.com/CalculatedContent/rg_optimizers/actions/runs/48003391297) use seed 1340. Missing final PPL means the exact step has no recorded validation loss. Each source ID is in the JSONL. Full weights are unnecessary for replay.
- [Modern-29M archive](https://github.com/CalculatedContent/rg_optimizers/tree/5467deb0166a9611c61da546b89362fea4a10b4d/experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42/results/step-00043452) supplies all six Full AttnRes blocks at the minimum validation PPL (43,452) and last step (45,500). Only the AdamW seed 42 run is represented. The archive index verifies sorted spectrum hashes. The workflow replaces the preliminary Modern subset in collect.py with these two complete states.
- [Frozen I-JEPA sources](https://github.com/CalculatedContent/rg_optimizers/tree/9e3a78f2df21251d6e21cf2a6bdeba5cda758c56/experiments/silverstein_stability) supply facebook/ijepa_vith14_1k and facebook/ijepa_vith14_22k. These are pretrained checkpoints. The step field uses 0 as a placeholder. No independent optimizer runs or perplexities are assumed.

## Replay and interpretation

[Fit run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50147531953) · [Report build](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50148550560) · [WeightWatcher source](https://github.com/CalculatedContent/WeightWatcher/tree/16d3856c55c8c35bfc62ef6f1a6ea1343b9ff519/weightwatcher)

Use Python 3.12 from this directory. Committed JSONL contains ascending squared singular values. The 12 CSV parts in results/fits retain failed attempts. To render and validate the complete archive offline after installing dependencies, run

```bash
python -m pip install -r requirements.txt reportlab==4.4.10 pymupdf==1.26.7
python report.py
python verify.py
```

The fitting workflow copies five unmodified WeightWatcher CPU modules into ww/ from the pinned revision. With these modules in place, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fit.py 0 1` writes a single local part-0.csv. Use an empty fits directory for a fresh single-part replay. Never mix it with earlier shards. Numerical convergence can vary across CPU and BLAS builds.

- MLE uses WWFit. Slope-MP uses fit_sharp_mp. Silverstein uses fit_silverstein defaults with no user overrides. All 285 successful initial α values match the corresponding Slope-MP estimate. Seven Silverstein fits and three Slope-MP fits hit parameter bounds. Failed fits remain missing.
- The new signed gap equals the trace-log crossing rank minus the retained count. The MLE column applies the same formula at xmin. Missing gaps indicate no valid crossing or count. Native D varies by method. Compare common_ks and common_rmse on identical upper-decile modes. RMSE uses log10 survival in dex.
- p uses 999 fixed-parameter conditional Pareto bootstrap draws. hill_refit_p estimates the exponent again at each draw while holding the cutoff fixed. Neither repeats cutoff selection or the full multi-start fit. Both assume independent exceedances, so treat them as diagnostics. Matrix pages report both.
- Seed whiskers show sample SD for identical optimizer, checkpoint role, block and projection across the available Shakespeare seeds. Never pool schedules as seeds. The report uses available-case bars and separate paired comparisons.
