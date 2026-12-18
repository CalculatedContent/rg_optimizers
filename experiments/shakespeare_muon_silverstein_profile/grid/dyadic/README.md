# WeightWatcher 0.9.3 cutoff and K/Q cross-analysis

This folder asks one primary question: **where does the correlated power-law tail begin?** The fitted exponent follows from the cutoff. Every analysis therefore preserves the population onset, observed test threshold, tested count, retained reconstruction rank and exponent as distinct outputs.

The study covers 2,302 trained matrix observations. The 1,768-matrix core joins the K/Q atlas, Shakespeare, Modern-29M, JEPA, Fashion-MNIST, SETOL and VGG panels. The [extension](extended/README.md) adds 534 Fashion-MNIST and SETOL classifier spectra. A common comparison requiring at least 20 resolved modes contains 1,973 matrices. The [K/Q atlas](review/README.md) gives one page to each of 524 key or query matrices. The [synthesis report](review/README.md) explains the protocol, controls, numerical failures and current conclusions.

## Main result

No single Silverstein initializer wins across the tested shapes and perturbations. The first 16 square seeds favored the 10/20/30% Joint AD start by 17.2 percentage points over full AD. The next 48 seeds favored full AD by 9.4 points. Across all 64 square seeds, full AD recovered 170/256 known onsets, four logarithmic windows 181/256 and 10/20/30% Joint AD 163/256. The paired differences from full AD were +4.3 points for four windows, with a 95% interval of -3.5 to +12.9, and -2.7 points for 10/20/30%, with an interval of -12.1 to +6.6.

The numerical optimizer remains part of the uncertainty. Among 7,162 trained matrix-start triplets accepted by TRF, dogbox and L-BFGS-B, 818 (11.4%) spanned at least one unit in alpha and 1,023 (14.3%) differed by at least a factor of two in population onset. Full AD was the most stable fixed start for extreme exponent and onset changes. Slope-MP produced the fewest rank changes above 10% of matrix dimension on the fully matched panel.

The result supports a candidate set and explicit unresolved flags. It does not support selecting a solution because its exponent approaches two. The reports retain the default, full-AD and four-window Silverstein fits beside native WWFit MLE and Slope-MP.

## What is tested

- [Known-onset controls](distorted/expanded/README.md) compare full AD, KS, Joint AD, logarithmic rank windows, eigenvalue bands and native estimators over square and rectangular shapes, bulk jitter and mild tail curvature.
- [Silverstein starts](starts/README.md) compare WeightWatcher default, Slope-MP, MLE, full AD, four logarithmic windows and six logarithmic windows under the same 0.9.3 refinement and acceptance rule.
- [Optimizer sensitivity](optimizers/full/README.md) holds the spectrum, start, objective and bounds fixed while changing TRF, dogbox and L-BFGS-B.
- [Rank diagnostics](rank/README.md) hold each fitted cutoff fixed and compare rank alpha, CCDF alpha, conditional KS, conditional AD, log-log RMSE, energy, reconstruction error and old and new ERG gaps.
- [Curvature](curvature/README.md) searches PDF, CDF and CCDF bends across bandwidths and search ranges.
- [Vector diagnostics](vectors/README.md) record entropy, participation and localization. The [entropy study](entropy/README.md) tests change points and rotation controls.
- [Randomization](randomize/README.md) compares shuffle distance with alpha and replays raw and mean-centered trap detection.
- [Functional interventions](functional/README.md) measure validation and test perplexity after one-matrix truncation.
- [Paper audit](paper_audit/README.md) maps the December 16 preprint to pinned 0.9.3 replays and keeps exploratory rules separate from the published protocols.

## Muon L1 K

Muon-control final block 1 K remains unresolved. Equal-data CDF fits from a common four-window start gave exponents from 1.173 to 2.244 and population onsets from 7.46 to 78.17 across three optimizers, while full KS changed by less than 0.00004. Full AD favored a two-atom population over the best Pareto grid candidate. The entropy change-point reference was 1.000 and did not corroborate a cutoff. On the full test split, one retained mode raised perplexity by 47.0%, 11 by 35.1%, 64 by 0.84% and 122 by about 0.003%. These observations do not identify one exponent.

## Verified workflows

- [Logarithmic Joint AD, run 50216426844](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50216426844)
- [Shakespeare rank interventions, run 50218775049](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50218775049)
- [Cutoff recovery and solver campaign, run 50219674382](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50219674382)
- [Dedicated SGDM 1344 recovery and diagnostics, run 50220744766](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50220744766)
- [Randomization and traps, run 50220808270](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50220808270)
- [Additional matrices, curvature and matched rank checks, run 50223895919](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223895919)

Run 50219674382 failed only in its ancillary SGDM 1344 vector job because `vectors/matches.csv` was absent from that job's checkout. The dedicated replacement in run 50220744766 succeeded. It verified 26 spectra, 6,402 vectors and zero maximum relative L2 reconstruction error. GitHub recorded artifact SHA-256 `703ae9c3bc5eab00c0f6f6ec90d103a5c25a5eb4a376bb8752b2fd142d3165e2`.

All requested paper replays have now concluded successfully: stages, validation/test checkpoints, cases, Modern-29M, native MLP, VGG, the 5,820-spectrum simulation, the 964-spectrum real-matrix replay and the eight-draw bootstrap prefix. The bootstrap prefix validates 7,072 shared draws; it is not the separate 360-draw inferential campaign. The exact final counts and downloaded artifact hashes are in the [final verification](FINAL_STATUS_2026-12-17.md).

## Integrity and limits

The research branch pins WeightWatcher 0.9.3 at `a1672e7d831eb473f03b016faa554cee8cbd3a55`. The five estimator modules have the same Git blob IDs as precision revision `13301de90abbefe97aafc47989fe060d699aea3b`. The study uses the CPU float64 path with 52 bisections. Accelerated local checks require bitwise agreement with the NumPy forward solver before use.

Real matrices have no known tail onset. Controls validate recovery only under their stated generative laws. AD values used for fitting are not independent p-values. Rank, curvature, ERG, vector and functional checks reuse parts of the same matrix and remain corroborating evidence. Checkpoints and layers within one training run are dependent. Five AdamW seeds support seed intervals; the Muon schedules share an initialization and do not.

No WeightWatcher source, release, package, default or manuscript is changed by this folder.
