# Replaying the power-law estimator paper with WeightWatcher PR #413

18 December 2026 · [Merged revision](https://github.com/CalculatedContent/WeightWatcher/commit/8a82ea0e8c9e46c3f347499b74e16080ef19e474) · [Experiment branch](https://github.com/CalculatedContent/rg_optimizers/tree/experiment/paper-413-full-ad)

## What changed

The rerun fixes the published experiment design, trained weights and data splits. It refits each spectrum and repeats the rank interventions, uncertainty calculations and endpoint controls. The CPU solver is WeightWatcher 0.9.3 at `8a82ea0e8c9e46c3f347499b74e16080ef19e474`. The call explicitly sets `init="full_ad"` in `fit_silverstein`, corresponding to `silverstein_init="full_ad"` in the public interface. The default remains the Slope MP start. Specifying the package version alone does not select the new procedure.

| Panel | GitHub Actions run | Scope |
|---|---|---|
| Simulations | [50316265733](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50316265733) | 5,820 spectra, 2,400 additional holdouts, 25,440 fit records |
| Trained models | [50316265753](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50316265753) | 964 matrix records, 653 matched interventions, 15,087 rank trials including 12,060 on MNIST, 26,010 Muon trajectory fits |
| Shakespeare and examples | [50316774830](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50316774830) | 120 keys and queries across 15 checkpoints, three illustration spectra |
| Modern-29M | [50316774828](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50316774828) | 43 validation records including the embedding and 126 trajectory records |
| Initialization sensitivity | [50316774775](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50316774775) | Four controls on each of 12 Modern keys and queries |
| Exponent profiles | [50316774779](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50316774779) | Block 3 key and block 5 feed-forward output |
| Bootstrap | [50316835693](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50316835693) | 884 × 360 paired draws, plus the historical VGG endpoint sensitivity analysis |

The simulation and real-model workflows use the [frozen harness](https://github.com/CalculatedContent/rg_optimizers/tree/f8de7065693e1555d09daa45341dd3b29bdf6e87/experiments/estimator_paper_093). Earlier simulation and real archives use WeightWatcher `a1672e7d831eb473f03b016faa554cee8cbd3a55`. The earlier bootstrap and Modern archives use `13301de90abbefe97aafc47989fe060d699aea3b`. Both baselines have identical Git blobs for the five checked modules. Of those five modules, only WW_silverstein.py differs in the merge. See `weightwatcher_blobs.csv`.

## Results and interpretation

Two comparisons matter. The first asks what the continuous fit changes after the grid has already located a starting point. The second compares the complete previous and new procedures. The latter changes both the start and the search strategy.

### Raw grid versus its own refinement

The grid scores 12,375 Pareto candidates and 925 controls. The best Pareto candidate initializes one bounded soft-L1 fit to CDF residuals. Both estimates were rescored using the same dense CDF evaluation on the same spectrum. The raw count uses the full dimension. The refined count uses the modes above the solver's numerical floor.

| Paired measure | Cases | Grid | Refined |
|---|---:|---:|---:|
| Mean absolute relative onset error, clean covariance | 480 | 43.5% | 31.4% |
| Mean absolute exponent error, clean covariance | 480 | 0.216 | 0.229 |
| Mean absolute exponent error, direct mixtures with overlap in the scaling study | 794 | 0.530 | 0.813 |
| Mean full-spectrum KS, observed | 694 | 0.03533 | 0.03048 |
| Mean normalized AD, observed | 694 | 0.002776 | 0.004091 |
| Median normalized AD, observed | 694 | 0.000926 | 0.000794 |
| Mean full-spectrum KS, Modern | 131 | 0.02832 | 0.02200 |

Refinement improves onset recovery on average. It can worsen the exponent estimate. Direct mixtures generate the power law in the sample spectrum, whereas Silverstein places the power law in the population. On the observed panel, AD fell in 502 of 694 cases. A few large increases near the CDF endpoints raised the mean. Tail tests and exponent accuracy answer separate questions.

### Previous procedure versus full AD

| Silverstein coverage | Attempts | Previous | Full AD | Both |
|---|---:|---:|---:|---:|
| Synthetic | 5,820 | 4,650 | 4,523 | 4,474 |
| Trained matrices | 964 | 884 | 889 | 874 |
| Observed bootstrap inputs | 884 | 682 | 694 | 673 |
| Modern validation projections | 42 | 36 | 32 | 31 |
| Modern trajectory projections | 126 | 103 | 98 | 91 |

Panels overlap. The Modern bootstrap subset reuses 47 spectra, including the validation embedding. Each table uses its stated eligibility rule. Among the 763 shared overlap fits in the scaling study, final exponent MAE fell from 1.024 to 0.776. Coverage fell from 847 to 794 of 1,300. These are distinct from the 794 raw and refined pairs above.

On Modern-29M, the five lost validation fits all converged at the upper exponent rejection band near 6.5. One projection gained eligibility. All 12 keys and queries remained eligible. Three lost projections were already close to the bound. The block 0 gate and up projections moved to another solution with the new starting coordinates. Across validation and trajectories all 17 losses hit the upper bound. One start at the older center restored 13, and multistart around the new AD center restored four. These diagnostic replays do not replace the original fits. All Modern records come from one training run.

On the 648 interventions shared between procedures, Silverstein validation passes rose from 336 to 372. Mean retained rank rose from 95.56 to 105.95. Across all 653 current matched interventions, Silverstein passed 377 times, KS10 passed 269 times and Slope MP passed 114 times. The methods differed in retained rank, so these counts cannot establish superiority at a fixed rank.

### Paired bootstrap

The primary 837 matrices and 47 Modern inputs yield 318,240 draws and 819,000 method refits. Every method active for a given draw sees the same sampled spectrum. Each eligible Silverstein draw repeats grid selection and refinement. The reference test uses the conditional tail KS statistic. AD initializes the fit.

Silverstein yielded 694 observed tests. The other 190 inputs comprise 145 short outputs, 31 boundary cases and 14 without a valid solution. Of 249,840 Silverstein refits, 238,414 yielded statistics and 11,426 failed. With h exceedances and b failed refits, the probability lies between (1+h)/361 and (1+h+b)/361. At 0.05 there were 683 non-rejections, five rejections and six unresolved cases. The common three-method sample contains 615 primary matrices and the four-method Modern comparison contains 32. The separate 60,480-draw VGG endpoint check used the two historical sample estimators.

The bootstrap runners cache model CDFs by aspect ratio. A compiled float64 loop performs the 52 bisection steps. Each runner requires bitwise equality with the reference implementation on 15 cases before starting. The fitting objective, grid, eligibility checks and optimizer remain those of the pinned solver.

### Pairing and reproducibility

The two original campaigns match on 4,825 of 5,820 simulation hashes including any holdout, and on all 2,280 scaling and 720 ablation inputs. All 964 matrices use the matching weights from 290 checkpoints. After decomposition, 742 spectra agree byte for byte. In that subset each procedure accepts 691, with nine gains and nine losses. All 884 observed bootstrap inputs match. Across campaigns, the seeds match, but only 5,147 of the 7,072 checked draw hashes agree exactly. Within the new campaign every draw digest agrees across active methods.

An independent control runs both initializers on each array in the same worker, using the merged WeightWatcher implementation for both. For the 5,820 synthetic arrays, the earlier search accepted 4,653 and full AD accepted 4,524. The mean absolute exponent error fell from 0.603 to 0.536 on 4,416 shared cases with known truth. The control is separate from the official tables. On the 964 trained matrices, the same-array control accepted 883 with the earlier search and 889 with full AD. Full AD reproduced all 964 official statuses and all 889 accepted ranks. The largest absolute exponent difference from the official run was 0.0234 on Fashion-MNIST FC1, epoch 60, SGDM, seed 31005.

## Files and checks

Extract `WeightWatcher_PR413_Paper_Benchmark.zip` into an empty directory. The additional `WeightWatcher_PR413_Raw_Data.zip` extracts into the same directory and adds the original job archives. Both contain an identical raw artifact manifest. The benchmark package includes copies of the audit scripts in `scripts/`. The LaTeX source archive contains all inputs needed to regenerate the paper figures and tables offline.

| Directory or file | Contents |
|---|---|
| `sim/summary/`, `real/` | Current fit records, performance, rank sweeps and interventions |
| `checkpoints/`, `illustrations/`, `modern/`, `stages/`, `cases/` | Checkpoint fits, examples and controls |
| `obs/`, `boot/`, `sensitivity/` | Observed estimates, counts, bounded decisions and VGG controls |
| `pre*/`, `compare_*/` | Earlier reference results and paired comparisons |
| `grid/` | Dense grid and refinement scores, coverage, recovered starts and per-spectrum checks |
| `modern_diagnostics/` | Projection-level changes, starting points and objective values |
| `paired/`, `audit/` | Same-array controls, digests and summaries |
| `models/`, `refits/` | Original job ZIPs supplied by the raw package |
| `aggregate_artifacts.csv`, `raw_artifacts.csv` | 22 aggregate and 256 raw original artifact identifiers and hashes |
| `SHA256SUMS` | Hashes of the unpacked benchmark files before analysis |

Use Python 3.12 with NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. Run the following commands in a working copy from the extracted benchmark directory. Omit `--raw` for the benchmark alone. The audit scripts write tables to `audit/`.

```sh
python scripts/verify_archives.py . --raw
python scripts/audit.py . small sim paired real controls boot
python grid/verify413.py
```

The following two checks use the additional raw package. The second checks the per-draw spectrum identities, all eligible methods, failures, exceedances and summary decisions.

```sh
python scripts/audit.py . motion
python scripts/check_draws.py .
```

To check the original aggregate GitHub downloads separately, save them under the folder names in the manifest with a .zip extension and use `python scripts/verify_archives.py . --originals`. The benchmark package provides the unpacked numeric data. The aggregate digests identify the original ZIPs, and SHA256SUMS checks the delivered files.

## Rerun the calculations

The seven workflow files are `.github/workflows/paper-replay-{sim,real}.yml` and `.github/workflows/paper413-{bootstrap,cases,checkpoints,modern,stages}.yml`. The linked runs record the exact checkouts, original checkpoint locations, dependencies and sharding. They require access to the original inputs, some of which are GitHub Actions artifacts with finite retention periods. The analysis archives preserve the outputs and spectra used for the comparisons. They do not include every network weight or training dataset.

The optional CPU controls use Linux fork workers. The benchmark ZIP includes the prepared simulation scripts and the five pinned modules in `scripts/control/`. The empty package initializer limits imports to the required modules. Add powerlaw 1.5 to the Python dependencies for these optional controls. The second command below needs the raw model files and verifies all 964 spectra against their digests before solving.

```sh
python scripts/control/paired_init.py paired 3
PYTHONPATH="$PWD/scripts/control" python scripts/paired_real.py . 3
```

To regenerate the simulation scripts directly from the repository, install the pinned WeightWatcher revision. Start on this experiment branch. Set DATA to an absolute path for the extracted benchmark directory.

```sh
ROOT="$(git rev-parse --show-toplevel)"
A="$ROOT/experiments/shakespeare_muon_silverstein_profile/grid/dyadic/paper_audit"
R=experiments/estimator_paper_093/sim
git worktree add --detach ../paper413-control f8de7065693e1555d09daa45341dd3b29bdf6e87
cd ../paper413-control
python "$A/pin_replay.py"
cp "$R/run.py" "$R/default_run.py"
python "$A/full_ad_replay.py" sim
cp "$ROOT/experiments/paper413/paired_init.py" "$R/"
python "$R/paired_init.py" "$DATA/paired" 3
```

Use a working copy when rerunning the controls. The output names match the copies distributed in the package. The separate paper source contains the optional numerical replay of the dense scores in `analysis/grid413/` and the Modern sensitivity probes in `analysis/modern413/`.
