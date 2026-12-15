# Power-law estimator follow-up

The four comparisons use CPU jobs and archived weights. No training, TPU allocation or Modern-29M analysis is part of this series.

## 1. Which departures from the bulk model matter?

The [synthetic workflow](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49441036485) produced 2,400 train/test pairs across six shapes, two generators and four conditions. Within each replicate, the conditions share random numbers. The table compares the two empirical estimators on exactly the same successful fits for the direct mixture. A row pools the tested shapes and exponents by replicate. Smaller values mean less absolute deviation from the generating exponent.

| Direct mixture | Pairs | Original WeightWatcher | Slope MP |
|---|---:|---:|---:|
| Baseline | 298 | 0.819 | 0.325 |
| Distorted bulk | 300 | 0.518 | 0.615 |
| Smooth crossover | 298 | 0.855 | 0.330 |
| Truncated tail | 296 | 2.202 | 1.008 |

Distorting the bulk reversed the ordering. The truncated row measures deviation from a finite-window shape parameter. The upper cutoff removes asymptotic power-law scaling. Population and sample exponents have different interpretations in the covariance experiment. Its [paired error measures](results/robustness_paired.csv) include independent held-out CDF and log-survival errors.

Of 9,600 attempts, 9,322 returned valid fits. Slope MP had five unresolved fits and five that failed to converge. Silverstein had 249 unresolved fits and rejected 19 spectra under its rank check, all square. The [coverage table](results/coverage.csv) retains these counts. Run `python summarize_robustness.py paired-synthetic-report.zip results` with the [combined archive](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49441036485/artifacts/16833309476). See the [generator definitions](robustness/).

## 2. Is the ERG agreement imposed by the fit?

The conditional Pareto score vanishes at its MLE. Neither joint estimator solves that equation. The [matched audit](results/erg_summary.csv) gives median absolute trace-log residuals per selected mode of 0.0358 for Slope MP and 0.1750 for Silverstein over 880 matrices. Only MLE vanishes to numerical precision. SETOL leaves the normalization open. The [derivation and limitations](erg/) distinguish the statistical choice from a future RG derivation.

## 3. How did the long Muon runs evolve?

The [five trajectories](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49441230376) reproduce all 12,272 archived aggregate means to a maximum absolute discrepancy below 3e-15. The five schedules share seed 1340. Best validation steps range from 13,000 to 48,000. In the final 20,000-step windows, the archived clipped, confidence-weighted K and Q means were 2.24 and 2.24 for hold020 and 3.65 and 2.95 for control. The [history table](results/muon_history.csv) uses raw and clipped historical fits. The [checkpoint refits](muon/) use the three newer comparison methods on the 289 saved snapshots.

## 4. Can the historical Thamm bootstrap be reproduced?

The [historical VGG19 replay](bootstrap/historical_vgg19.csv) recovered interpolated p-values of 0.001115, 0.000745 and 0.059000 for FC1, FC2 and FC3. It used 2,520 archived rerun distances per layer. A [separate paired analysis](bootstrap/) compares the conventional and Sharp MP statistics under the same resampling law. The [replication workflow](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49441469546) also refits the six missing conventional batches for VGG13 FC1 full and VGG19 FC2 trimmed. Its completed table is separate from the archived comparison.
