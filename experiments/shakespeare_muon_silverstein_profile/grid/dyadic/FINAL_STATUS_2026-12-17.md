# Final verification — December 17, 2026

## Outcome

The requested WeightWatcher 0.9.3 cutoff campaign is complete on [draft PR 202](https://github.com/CalculatedContent/rg_optimizers/pull/202). Every later cutoff, coverage, randomization, vector and paper-replay workflow completed successfully except the original ancillary SGDM-1344 job in run 50219674382. That failure was a missing checkout file, not an estimator failure. The dedicated replacement succeeded and the two SGDM-1344 artifacts were verified byte-for-byte.

This study did not change WeightWatcher, publish a package, merge a branch or choose a fit because its exponent approached two. It pins WeightWatcher 0.9.3 at `a1672e7d831eb473f03b016faa554cee8cbd3a55`, uses the CPU float64 path with 52 bisections and retains failed or unresolved fits.

## Verified coverage

| Panel | Verified coverage |
|---|---:|
| Frozen core | 1,768 trained matrix observations |
| Additional Fashion-MNIST and SETOL panel | 534 |
| Total trained observations | 2,302 |
| Common comparison with at least 20 resolved modes | 1,973 |
| K/Q atlas | 524 matrix pages |
| Spectral-crossover attempts | 1,362 |
| Spectral-crossover three-method matches | 866 |
| Complete ERG cases | 832 |
| Paper real-weight attempts per main estimator | 964 |
| Paper simulations per main estimator | 5,820 |
| SGDM-1344 replacement | 26 spectra and 6,402 vectors |

The 17-page synthesis and 524-page K/Q atlas are indexed in [review/README.md](review/README.md). Their complete-file SHA-256 values are `032e853a18f57ce348c7599c0d6dd1c26d4e460e4e5dd0d7033868084419cb26` and `dc6b9349f71a822144eae6e392841bd55aadcd89a94764d8cb12e6c962d2c74c`. GitHub stores the atlas in twelve reviewable parts and the synthesis as seventeen single-page files; [PART_SHA256SUMS.txt](review/PART_SHA256SUMS.txt) records their hashes.

## Cutoff result

No single Silverstein initializer dominates the tested shapes and perturbations.

- Full AD recovered 170 of 256 known square-control onsets: **66.4%**.
- Four logarithmic windows recovered 181 of 256: **70.7%**.
- The 10/20/30% Joint AD rule recovered 163 of 256: **63.7%**.
- Four windows improved on full AD by 4.3 percentage points, but its paired 95% interval was -3.5 to +12.9 points.
- The 10/20/30% rule differed from full AD by -2.7 points, with an interval of -12.1 to +6.6 points.

The first 16 square seeds favored the 10/20/30% rule by 17.2 points. The next 48 favored full AD by 9.4 points. The reversal is why the study recommends a candidate set, perturbation checks and an explicit unresolved state rather than one universal initializer.

The optimizer remains part of the uncertainty. Among 7,162 trained matrix/start triplets accepted by TRF, dogbox and L-BFGS-B, 818 (**11.4%**) spanned at least one alpha unit and 1,023 (**14.3%**) differed by at least a factor of two in population onset. Full AD was the most stable fixed start against extreme exponent and onset changes. Slope-MP produced the fewest rank changes larger than 10% of matrix dimension on the fully matched panel.

## WeightWatcher 0.9.3 replay

The completed 5,820-spectrum simulation produced these native success rates:

| Estimator | Successful | Attempted | Success |
|---|---:|---:|---:|
| WWFit | 5,820 | 5,820 | 100.0% |
| MLE KS10 | 5,820 | 5,820 | 100.0% |
| Slope-MP | 5,804 | 5,820 | 99.7% |
| Silverstein | 4,650 | 5,820 | 79.9% |

Silverstein recorded 1,144 no-valid-start cases, 19 boundary cases and seven numerical errors. These failures remain in the denominators. They show that Silverstein is not yet a universal replacement for the cutoff estimators.

The real-weight replay attempted 964 matrices per main estimator:

| Estimator | Successful | Attempted | Success |
|---|---:|---:|---:|
| MLE KS10 | 964 | 964 | 100.0% |
| Slope-MP | 928 | 964 | 96.3% |
| Silverstein | 884 | 964 | 91.7% |

The paired bootstrap prefix used eight shared draws per eligible spectrum. MLE completed 7,072 of 7,072 draws. Slope-MP completed 5,093 of 5,200 eligible draws (**97.9%**). Silverstein completed 5,244 of 5,432 (**96.5%**). Eligibility differs by method, so these percentages are coverage diagnostics, not a head-to-head p-value. The prefix does not replace the separate 360-draw inferential campaign.

## K/Q and functional checks

At Shakespeare step 20,000, the seed-pooled K/Q medians were:

| Optimizer | Estimator | K alpha | Q alpha |
|---|---|---:|---:|
| AdamW | Slope-MP | 1.906 | 1.996 |
| AdamW | Silverstein | 1.970 | 1.960 |
| SGDM | Slope-MP | 1.930 | 1.968 |
| SGDM | Silverstein | 1.878 | 1.842 |

These results are compatible with exponents near two in several well-trained K/Q panels, but alpha equals two was not imposed and does not identify a cutoff by itself.

Across the pooled 650 one-matrix interventions, Silverstein passed the study's functional threshold in 336 cases (**51.7%**), MLE in 269 (**41.4%**) and Slope-MP in 114 (**17.5%**). Silverstein retained 41.7% of the full-model mean rank and its pooled mean perplexity was 0.33% above the full-rank reference. MLE and Slope-MP were 5.71% and 7.18% above that reference. These averages mix model families and available held-out measurements. They show the rank/perplexity tradeoff; they do not establish a universal true tail.

Muon-control final block 1 K remains unresolved. Equal-data CDF fits from the common four-window start ranged from alpha 1.173 to 2.244 and from population onset 7.46 to 78.17 across the three optimizers, while full KS moved by less than 0.00004. Full AD preferred a two-atom population to the best Pareto candidate, and the entropy change point did not corroborate a unique cutoff.

## ERG, vectors and traps

The pinned [spectral-crossover audit](crossover/README.md) gives complete-case median absolute old-to-new ERG gaps of 50 to 1 for MLE, 50 to 2 for Slope-MP and 25.5 to 11 for Silverstein. On the paired 832-case panel, the new gap was smaller in 97.5% of MLE cases, 98.2% of Slope-MP cases and 72.6% of Silverstein cases.

Thirty-four matched JEPA observations have no Slope-MP geometric crossing: ten K and seven Q from JEPA-1k, and eight K and nine Q from JEPA-22k. Their traces remained positive through the last resolved mode. The missing crossing is an observed diagnostic outcome, not a fabricated rank.

Corrected randomization found no trap detections in 640 JEPA or 1,200 Shakespeare permutations. Fashion-MNIST and SETOL produced eight of 6,768 directed comparisons above squared overlap 0.5 on both sides, and none above 0.9. Zero detections do not prove that traps are absent. They show that the reported JEPA instabilities did not coincide with a stable permutation trap under this protocol.

The vector reports record entropy, participation, localization and retained/discarded energy where weights were available. The frozen JEPA panel lacks aligned raw vectors, so JEPA vector corroboration remains an open coverage gap.

## Artifact integrity

The following SHA-256 values were recomputed after downloading the exact GitHub artifacts:

| Artifact | Run | SHA-256 |
|---|---:|---|
| cutoff-diagnostics-sg1344.zip | [50220744766](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50220744766) | `703ae9c3bc5eab00c0f6f6ec90d103a5c25a5eb4a376bb8752b2fd142d3165e2` |
| real093-shakespeare-sgdm-1344.zip | [50223694256](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694256) | `b02f07350a4a8905ad2fe30d10c0509980fb60c84e7b951040a2a9eb5dcfdc63` |
| complete-simulation-093.zip | [50223694063](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694063) | `dddf69dfbefcf96bc7350225744714aaf07f601c65ac50830452feed7e941bb4` |
| comparison-sim.zip | [50223694063](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694063) | `a263f8865aad16d1592b0bb369567a87cd362b3433fd7e51e80deaaf6b0dff4c` |
| real-paper-093.zip | [50223694256](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694256) | `8a170ff6d8c680e856ea1b2b3ecebfb0338f247a835244aee984ce1ccb585358` |
| comparison-real.zip | [50223694256](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694256) | `e8053577b24fa5bb0dd61c234800d883279cac41c2430adbca01c8513df015d7` |
| comparison-boot.zip | [50223694047](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694047) | `f023bd6397dfa8723aeb3b762131fbbfe3eee0536b75515e786e5b2186498c64` |
| prefix-coverage.zip | [50223694047](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694047) | `664c8d751dcb01ad8cae5c4c07724655988181be74c83459de20d4d342c42137` |

The SGDM-1344 replacement recovered all 26 spectra and 6,402 vectors with zero maximum relative L2 reconstruction error. Its real-matrix artifact contains 78 three-method fits, 208 sweep fits and 261 rank-sweep rows.

## Workflow record

- [Logarithmic Joint AD — 50216426844](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50216426844)
- [Shakespeare rank interventions — 50218775049](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50218775049)
- [Original cutoff recovery — 50219674382](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50219674382)
- [Dedicated SGDM-1344 recovery — 50220744766](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50220744766)
- [Randomization and traps — 50220808270](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50220808270)
- [Additional matrices and crossover — 50223895919](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223895919)
- [Paper simulations — 50223694063](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694063)
- [Paper bootstrap prefix — 50223694047](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694047)
- [Paper real matrices — 50223694256](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50223694256)

Run 50219674382 remains red because its ancillary SGDM-1344 job checked out no `vectors/matches.csv`. Its other 21 matrix jobs and final comparison succeeded. The dedicated replacement and the later full real-matrix SGDM-1344 job both succeeded, so no result remains missing from that failure.

## Remaining limits

1. Real matrices do not provide a unique known tail start. Reconstruction, held-out performance, ERG, rank, curvature and vector metrics corroborate a cutoff but do not make it ground truth.
2. AD scores used for fitting are objective values, not independent distribution-free p-values.
3. Four logarithmic windows led the known-onset controls, but its interval against full AD includes zero.
4. Silverstein still has systematic no-valid-start and boundary failures, especially in the synthetic campaign.
5. The completed bootstrap replay validates an eight-draw prefix. It does not complete the 360-draw p-value campaign.
6. Raw vector metrics are unavailable for the frozen JEPA panel.
7. Checkpoints and layers within one run are dependent. The five Muon schedules share seed 1340.
8. The Muon L1 K exponent and onset remain unresolved.

The evidence supports reporting multiple candidate cutoffs, numerical sensitivity and an unresolved flag. It does not support forcing alpha to two or treating one estimator as universal.
