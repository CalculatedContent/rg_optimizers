# Audit of the power-law estimator manuscript

The reference is the 32-page December 16 preprint *Improved Power-Law Estimators for Correlated Weight Matrices in Neural Networks*. The experiment map in [panels.csv](panels.csv) covers Figures 1–16 and Tables 1–30. The map specifies inputs and reductions. It does not certify that a job has finished or that the printed numbers have been reproduced. Each result needs its own run and coverage check.

The [checkpoint comparison](CHECKPOINTS.md) reports the completed 120-matrix Shakespeare analysis and checks how often close exponents agree about the number of modes.

## What changes in this replay

1. Locate the lower cutoff separately for every method and every simulated draw. Keep the fitted onset, the cutoff that defines the observed test tail and the rank used for reconstruction in separate columns. The fitted tail size can differ from the number of selected singular vectors.
2. Recompute the Slope MP initializer inside Silverstein. Preserve the initial exponent, selected start, bounded search diagnostics, final population onset and exponent. A failed fit remains a failed attempt. Preserve both matched comparisons and changes in coverage.
3. Reuse the frozen simulation designs, model weights and held-out protocols. Rerun the estimators with the CPU implementation of [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/tree/a1672e7d831eb473f03b016faa554cee8cbd3a55). Its five estimator modules have the same Git blob IDs as the previous [0.9.3 precision revision](https://github.com/CalculatedContent/WeightWatcher/tree/13301de90abbefe97aafc47989fe060d699aea3b). Those two revisions both use the 52-step float64 bisection. Their paired replay checks reproducibility. An estimate of the effect of upgrading from an earlier estimator requires separate, genuinely older baseline results.
4. Keep the original estimator protocols separate from the exploratory Joint AD, grid and optimizer experiments in the parent directory. None of those experiments modifies WeightWatcher here.

The [experiment checkout](https://github.com/CalculatedContent/rg_optimizers/tree/f8de7065693e1555d09daa45341dd3b29bdf6e87/experiments/estimator_paper_093) stays fixed. The workflows obtain the helpers from the PR revision. They check out pinned external data and estimator sources with credentials disabled, grant only read access to contents and Actions, and write outputs to run artifacts. Each sharded job allows at most four concurrent shards. Different jobs can overlap. No workflow pushes to a branch, merges code, publishes a package, or trains a new language model.

## Reference runs and scope

| Workflow suffix | Prior run | Measurement |
|---|---|---|
| sim | [50198206972](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198206972) | 5,820 simulations in 32 shards. The design includes 2,280 scaling, 720 ablation, 420 mechanism and 2,400 robustness spectra. Synthetic truth, held-out tests and onset recovery have separate columns. |
| stages | [50197687429](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50197687429) | All 12 Modern-29M keys and queries at step 43,452. Default, one start, center at 2.4 and fixed alpha provide 48 attempts. |
| modern | [50198272401](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198272401) | 43 direct validation spectra and 126 trajectory projections, including the 42 validation projections again. Counts refer to records, with one random seed. The replay verifies 26,880 archived vector records and recalculates null thresholds. |
| cases | [50198425380](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198425380) | Modern block 3 key and block 5 MLP output. Profiles compare fixed exponents, conditional tail KS, full CDF residuals, starting values and quadrature sensitivity. |
| real | [50198468435](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198468435) | 964 matrix attempts before method-specific filtering. There are 60 MNIST, 480 Fashion-MNIST, 260 AdamW and SGDM, 156 Muon and eight VGG matrices. Includes 12,060 exhaustive MNIST rank tests, Shakespeare rank sweeps, validation/test interventions, entropy and localization controls, plus 289 Muon snapshots with 30 views and three methods each. |
| boot | [50198813034](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198813034) | Refit all 884 observed spectra, then reproduce the first eight draws per spectrum. The full campaign above supplies the 360-draw experiment. Read the bootstrap limitations below. |
| checkpoints | [50198813034 primary artifact](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198813034) | Derive the 120 validation-selected K/Q comparisons from the 360 method attempts in the completed observation pool. A separate job reruns three empirical illustration examples for Figures 1 and 8. |

### Where the earlier real-weight reduction failed

[The summary job](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50198468435/job/154847411634) required the stand-alone Slope MP alpha to equal the raw Silverstein initializer on every successful triplet. WeightWatcher can first remove unresolved modes and change the dimensions used to initialize Silverstein. A direct comparison of those two quantities alone does not distinguish a numerical error from different fit inputs.

The replay reconstructs the exact spectrum from the per-mode records and checks its digest, fit rank and excluded count. On unchanged spectra it applies the same equality check. On reduced spectra it repeats Slope MP with the resolved shape. Both comparisons appear in `initializer_check.csv`. The reducer fails if the reconstructed initializer disagrees, keys duplicate or any required record is missing. This conditional explanation needs confirmation in the output. Pin changes and the diagnostic patch affect only the runner checkout.

### What the bootstrap can establish

The historical Thamm MLE locates the generating cutoff for the common null. Every successful observed method re-estimates its own cutoff on every paired draw. The primary design covers 837 spectra across six families and 47 Modern-29M spectra. VGG has 12 layers in the bootstrap and eight in the localization analysis. Eligibility differs between these panels.

- A full primary pass requires all 192 shards, each with three 120-draw waves. The intended total is 318,240 distinct draws shared across eligible methods. At this audit the original campaign was still active. Only the final validated `boot093-final` artifact can establish the complete pass counts. With h exceedances and b failed fits, report the interval [(1+h)/361, (1+h+b)/361] and leave a threshold-crossing decision unresolved.
- The primary replay here compares 2,699 new observed-method records to the frozen pool and validates 7,072 shared prefix draws. It verifies input digests, seeds, draw keys, active methods and identical sampled spectra between methods. This prefix produces no inferential p-values and cannot replace the 360-draw analysis.
- A separate VGG sensitivity run covers 12 layers, two trims and seven seeds at 360 draws each, for 60,480 shared draws. This historical comparison includes Thamm MLE and Slope MP only. The replay checks the completed 72-row sensitivity summary. Silverstein is part of the primary VGG analysis.

### Checkpoint windows, weights and uncertainty

For Shakespeare, the published validation choices use steps through 20,000 for SGDM and AdamW. The extended histories reach 200,000 and 100,000 respectively. Two AdamW and all five SGDM validation minima shift in these longer histories. The reducer keeps both sets of step numbers visible. AdamW seed 1342 has its test minimum at 21,500. It is absent from the four-seed retrospective comparison because the historical validation selection is 19,000. Muon uses five schedules at seed 1340. No across-seed confidence interval is assigned to those schedules. The Table 10 Muon perplexities are printed historical metadata.

The paired means use each method's fraction of eigenvalues in the tested tail divided by its KS distance plus 0.02. The primary replay uses the common conditional KS. A secondary column uses each method's native KS. Matched and strict ten-mode subsets are separate. The archived panel reuses published k and KS solely to reconstruct previous weighted means. The intersection rows support a within-matrix comparison. AdamW intervals average all four blocks within each complete seed before calculating the two-sided Student-t interval across those means.

`paper_matched.csv` and `paper_seeds.tex` are the source package's `analysis/shakespeare_matched.csv` and `tables/seeds.tex`. The five fields of `paper_ppl.csv` come from `analysis/Shakespeare-per-seed.csv`, restricted to the two optimizers. The illustration inputs and earlier 0.9.3 reference come from `analysis/illustrations` in the 0.9.3 draft. Prior results enter only after fitting. `summarize_shakespeare.py` accepts an independently regenerated observations file with either verified 0.9.3 revision.

## Reproduction and access

The commands, installation steps, exact SHA pins, per-shard arguments and artifact names are in `.github/workflows/paper-replay-*.yml`. Each YAML runs on a push that changes its own path on the experiment branch. Manual dispatch also requires the workflow to be available on the repository default branch. The historical workflows target a different branch and should not be silently reused for this checkout. The table below gives the main commands after staging the inputs as in each workflow. R denotes the corresponding subdirectory of `experiments/estimator_paper_093`.

| Panel | Main command |
|---|---|
| sim | `python "$R/run.py" --shard "$i" --shards 32 --workers 4 --out sim-out`, then `python "$R/summarize.py" --dir sim-out` |
| stages | `python experiments/estimator_paper_093/stages/replay.py` |
| cases | `python "$R/replay.py" "$INPUTS"`, then `python "$R/grid_check.py"` and `python "$R/plots.py" figures` |
| modern | `python "$R/rerun.py" "$INPUTS" results --extract`, repeat with `--workers 4` in place of `--extract`, then `python "$R/summary.py" "$INPUTS" results` |
| real | Run the 35 cohort-specific argument sets and five trajectory jobs in the workflow. Extract each artifact to a same-named directory, then `python "$R/summarize093.py" inputs results`. |
| boot | From the boot directory run `python prepare.py`, `python runner.py smoke`, `python runner.py observe --index "$i"` for 0–15 and `python runner.py pool` after assembling the observation shards. For the full campaign, run `python runner.py draw --index "$i" --wave "$w"` over 0–191 and 0–2, then `python runner.py collect` on all outputs. |
| checkpoints | `python summarize_shakespeare.py observed.csv results` from this folder, with the complete primary pool. `python illustrations.py results` uses the hash-checked simulation module on PYTHONPATH. |

[artifacts.csv](artifacts.csv) records all 32 historical training inputs used by the real-weight replay, including run IDs, artifact digests and expiration dates as returned by GitHub. Download requires Actions read access and active artifacts. The first listed expiry across the inputs falls in February 2027. The Modern input checkout is [828c3bb](https://github.com/CalculatedContent/rg_optimizers/tree/828c3bb5c0c876b88aced93019ec807213276300/experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42/results/step-00043452). The bootstrap input archive is [9e3a78f](https://github.com/CalculatedContent/rg_optimizers/tree/9e3a78f2df21251d6e21cf2a6bdeba5cda758c56/experiments/silverstein_stability/paper092). The earlier path names specify the source of the spectra. The solver pin is independent.

The comparison artifacts contain paired key counts, unmatched keys and numerical differences for common metrics, with relative tolerance 10⁻⁷ and absolute tolerance 10⁻⁹. Hash and status comparisons are exact. Inspect those tables even on successful workflows. Successful execution alone does not establish agreement. Training a new model, drawing the schematic illustrations and typesetting the paper are outside these workflows.

To rerun just the 120 Shakespeare fits directly, stage the pinned bootstrap source as in the boot workflow, run `python prepare.py`, then `python "$A/refit_checkpoints.py" observed.csv --workers 2` and `python "$A/summarize_shakespeare.py" observed.csv results` from that directory. Use an absolute path for A. The independent checkpoint workflow normally reuses the completed observation artifact because this fit stage is already part of the full CPU campaign.

## Verification snapshot

As of 2026-12-18 04:15 UTC the GitHub jobs endpoint for 50198813034 shows 37 of 192 primary bootstrap shards successful, 12 running and 143 queued. All observed shards, the observation pool, all VGG sensitivity shards and the VGG sensitivity reducer succeeded. No primary shard had failed. These are historical campaign statuses. The seven prepared workflow files require publication on the experiment branch before they can run. The local figure and checkpoint comparisons in this folder are independent of that publication step.
