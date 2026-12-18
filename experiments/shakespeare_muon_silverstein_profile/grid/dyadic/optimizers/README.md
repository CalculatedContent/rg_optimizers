# Does the optimizer move the Silverstein cutoff?

Hold the spectrum, initialization, residuals and constraints fixed. Change only the numerical optimizer. For each matrix and each starting vector, compare the three solvers before moving on to a different initialization. Five starts on one matrix are five dependent measurements of solver sensitivity.

![The three K1 fits overlap through most of the data and separate outside the observed range.](muon_k1.png)

In the original Muon K1 matrix, the four-window seed gives TRF α = 1.173, dogbox 2.244 and L-BFGS-B 1.896. Their full KS distances differ by less than 0.00004. Their population onsets range from 7.46 to 78.17. The estimated CDFs diverge most clearly beyond the largest observation. The data offer little information to adjudicate that extrapolation. The value near 2 is one admissible numerical solution.

Run `python dyadic/optimizers/plot_muon.py` after the pilot to regenerate the figure with Matplotlib. The script checks the displayed KS distances against an independent unaccelerated NumPy evaluation.

## Design

The pilot includes all eight original Muon-control final K/Q matrices, 24 additional matrices selected by family, stage and layer role, and all 32 positive controls with overlapping bulk and population tail. Within each of 24 prespecified strata in `solve.labels`, the lexicographically first identifier determines inclusion. The group covers Shakespeare AdamW, SGDM and Muon, Modern-29M, both I-JEPA versions, Fashion-MNIST, SETOL MNIST and VGG. Its purpose is to find failure modes. Estimate population frequencies only on a defined, complete panel.

Each solver receives the five [single starts](../starts/README.md) from Slope-MP, WWFit and the full-AD, six-window and four-window grids. The fit uses the same rank filter and WW 0.9.3 CDF refinement for each solver. Logarithmic windows enter through initialization only. The starting vector actually passed to SciPy contains α, population mass, log(scale/sample median) and log(onset ratio) after WW's inward clipping. These four values must be identical within a triplet. The audit also checks the center, dimension, rank, cost and exponent. A failed initialization appears as three unavailable rows.

For each resolved eigenvalue, WeightWatcher forms the residual

```math
r_i(p)=4\left[F_p(\lambda_i)-(i-1/2)/n\right].
```

All three methods minimize the same soft-L1 cost, with the same parameter bounds and a 40-atom Pareto approximation.

```math
L(p)=\sum_i \left[\sqrt{1+r_i(p)^2}-1\right].
```

- **TRF** uses the original SciPy trust-region reflective method. Its results can be checked against the independent starting-point run.
- **Dogbox** changes the trust-region shape and step construction in SciPy's least-squares routine.
- **L-BFGS-B** uses the same residual derivative and the gradient of the scalar cost. We multiply the objective and its gradient by one million for optimization to keep its relative stopping rule away from its unit floor, scale the gradient tolerance accordingly, then undo the multiplication in the reported cost. The minimizers are unchanged by a positive constant.

All methods use forward or backward two-point differences with relative step 0.003 and the same bounds. Relative objective tolerance is 0.0005. The least-squares routines allow 120 objective evaluations, and L-BFGS-B allows 120 iterations and 120 objective/gradient evaluations. The solvers use different stopping rules and may evaluate the residual different numbers of times. `n_resid` records residual evaluations inside the optimizer including the finite differences. A separate residual evaluation checks every successful solver's final reported cost. WW applies its own support, implied-rank and exponent-bound checks afterward. The script swaps the SciPy entry point only inside each worker and restores it after the fit.

## Interpreting the outputs

- `performance.csv` separates solver convergence, WW acceptance, rank below two and unresolved boundary solutions. It flags accepted exponents within 0.01 of a bound and fitted population fractions outside (0.05, 0.95). Errors and held-out scores use successful fits only. The two hit counts treat unsuccessful fits as misses. The all-method rows pool five dependent starts per matrix.
- `stability.csv` reports how often the solvers disagree about acceptance. Parameter spreads use triplets with either two or three accepted results, as indicated. `spreads.csv.gz` gives the underlying paired comparisons. If only one solver survives there is no measured spread.
- `matched.csv` evaluates controls on the subset where all three solvers returned a result from the same start. An independent matrix from the same design supplies the test CDF. A good test CDF cannot alone certify correct recovery of the population onset, exponent or rank.
- `muon.csv` includes all 120 Muon-control fits. A solver's raw iterate remains available after WW refuses it. Only accepted results receive an α, onset, rank and empirical cutoff. `raw_final_logonset` stores the log ratio, not an eigenvalue.
- `trf-*.csv.gz`, `dogbox-*.csv.gz` and `lbfgsb-*.csv.gz` contain detailed results. The reported KS and AD use WW's denser 130-node assessment on the retained spectrum. They differ from the optimized 40-atom residual cost.

## Reproduce

Use the [starting-point environment](../starts/README.md), original spectra and reduced-grid CSVs from the same revision. Commands run on Linux from `grid/`. The optional accelerator uses the parent bisection primitive. Omit both the compiler line and the `--fast` argument to use unmodified NumPy.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/dyadic:$PYTHONPATH"
g++ -O3 -march=native -ffp-contract=off -fPIC -shared dyadic/bisect.cpp -o dyadic/wwsteps.so
python dyadic/optimizers/solve.py --fast --workers 3 --subset pilot
python dyadic/optimizers/report_optimizers.py dyadic/optimizers/run-pilot-*.csv --subset pilot --folder dyadic/optimizers/pilot
```

The optional flag `--baseline dyadic/starts/out` checks every overlapping TRF result against the starting-point experiment under the same numerical environment. For a complete distributed run, replace `pilot` with `all` and pass `--shards 16 --shard i` to the solver command for i from 0 through 15. Supply all 16 result files to the reporting command together. The complete panel includes 1,768 trained spectra and 128 controls. Every ten-mode classifier is recorded as ineligible. The smaller `atlas` option includes 392 K/Q matrices and 128 controls.
