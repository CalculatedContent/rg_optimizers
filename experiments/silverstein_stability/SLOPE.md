# Initialization sensitivity in Slope MP and Silverstein

We kept every spectrum fixed and changed the initial exponent across 1.2, 1.5, 2, 2.4, 3, 4, 5 and 6. We used the [Silverstein comparison](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49915168785) and ran the matched Slope MP experiment locally on CPU. The solver files in that comparison have the same hashes as the WeightWatcher 0.9.2 release at 7c9df9b0df5e.

For Slope MP each initial exponent has two onset and mass configurations. We take the lower optimizer cost before checking convergence, following the release routine. Each retained solve must converge with at least two posterior-selected modes. The control at 2.3 verifies exact agreement with the native fit on each eligible input. The Silverstein comparison requires a finite cost, resolved CDF, convergence and at least two tail modes. Both methods retain solutions at parameter bounds.

| Trained matrices | Original joint | Refined CDF | Slope MP |
|---|---:|---:|---:|
| Complete sweeps out of 713 | 665 | 676 | 628 |
| Median exponent range on 610 shared matrices | 2.73134 | 0.00374 | 0.03005 |
| 95th percentile on those matrices | 5.23576 | 0.09581 | 0.68274 |
| Incomplete or range over 0.5 out of 713 | 557 | 49 | 138 |

The Slope MP median range is smaller than the refined CDF range on shared I-JEPA and VGG sweeps. The CDF median range is smaller on the shared Shakespeare, Modern-29M and pooled MLP sweeps. A small range describes numerical stability. It cannot establish accuracy, especially on the synthetic nulls.

## Reproduce

Start in this directory with the reference modules and full results prepared as in README.md. For the precomputed Silverstein results use the path to paired.csv from the merged Actions artifact in place of results/paired.csv.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python slope_stability.py --workers 3
python summarize_starts.py results/paired.csv
```

The first command resumes from complete cases in slope.csv. It produces 19,136 individual solves with 872 eligible inputs and 215 cases that also receive separate perturbations to mass, scale, onset and aspect ratio. The second writes start_ranges.csv and start_summary.csv. These files retain incomplete sweeps. The summary tabulates medians conditional on each method completing, while the comparison above uses the intersection of all three. The default 2.3 control is excluded throughout.

The [paper bootstrap](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49931409373) uses the refined CDF objective and all eight starts per refit. The Slope MP sensitivity experiment leaves the paper's original controls unchanged.
