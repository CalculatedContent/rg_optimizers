# Coupled Cluster Compression for Neural Networks

This pilot tests whether a single loss derivative at the Slope-MP tail can improve
rank-matched SVD compression. It tests each layer separately before combining the
two selections. The solver uses a single-reference, one-body model. There are no
independent doubles and no fine-tuning.

[Seed 1 training](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50976647869) ·
[Compression, evaluation and plots](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50977000262)

## Seed 1 results

The two checkpoints each have 269,322 dense parameters. The combined models
use 60,730 on MNIST and 56,570 on Fashion-MNIST. The independent selections
save 77.45% and 79.00% of the parameters, respectively.

| Test error | MNIST (51, 9) | Fashion-MNIST (47, 9) |
|---|---:|---:|
| Dense | 2.11% | 10.73% |
| FC1 alone, SVD | 3.09% | 16.61% |
| FC1 alone, CCC | 2.82% | 12.64% |
| FC2 alone, SVD | 8.13% | 16.09% |
| FC2 alone, CCC | 4.54% | 13.72% |
| Both, SVD | 6.92% | 18.47% |
| Both, first order | 5.00% | 15.43% |
| Both, CCC selected independently | 5.02% | 15.45% |
| CCC with FC1 fixed before solving FC2 | 5.02% | 15.27% |
| CCC with FC2 fixed before solving FC1 | 4.74% | 15.02% |

The loss-derived rotations improve on SVD at all four fitted layer ranks.
The coupled solve makes two more test errors than the first-order control
on each combined model. This run gives no evidence of an additional accuracy
gain from the quadratic term. Neither compressed pair recovers dense accuracy.

The independent CCC error interactions are −0.23 percentage points on MNIST
(95% interval −0.57 to +0.10) and −0.18 on Fashion-MNIST (−0.73 to +0.38).
These results are compatible with additive changes in error. Recomputing FC1
after FC2 still cuts errors by 28 and 43 images, respectively. Additivity
alone does not establish independence of the optimal layers.

Both FC2 tail estimates use only nine modes. The Fashion-MNIST FC2 fit reaches
the upper alpha bound (6.5). Treat that value as a fit warning. With FC1
dense, increasing FC2 from rank 9 to 12 reduces CCC error from 4.54% to 3.16%
on MNIST and from 13.72% to 12.86% on Fashion-MNIST.

[MNIST data](results/mnist-1) · [Fashion-MNIST data](results/fashion-1) ·
[Additional paired contrasts](results/contrasts.csv)

## Protocol

* Train a new 784 → 256 → 256 → 10 ReLU MLP for each dataset, using input pixels
  divided by 255. Use seed 1, 25 epochs, momentum SGD (0.9), batches of 256
  and cosine learning rate starting at 0.04. Preserve every bias and FC3.
* Shuffle the 60,000 development images using split seed 413. Use 50,000 for
  training, 5,000 for cross-entropy derivatives and 5,000 for selection.
  The official 10,000 test images enter only after decisions are frozen.
* Fit Slope-MP on all 256 squared singular values of each trained weight matrix
  with the [WeightWatcher 0.9.4 candidate](https://github.com/CalculatedContent/WeightWatcher/tree/8fcfe6d1b358b790921ea4e2d8050686bf1963d6).
  Use the modes whose posterior tail probabilities are at least 0.5. Require
  a contiguous leading set here so that the singular-value gaps are positive.
  Record the onset, posterior count and fit warnings separately.
* The primary rank is the inferred tail count. An auxiliary sweep adds 4, 8,
  12, 16, 24, 32, 48, 64, 96, 128 and 192. The sweep is descriptive. It does
  not select a rank on the test set. Some points may exceed dense storage.
* For each rank, use the same 14 strengths for both gradient-based methods.
  Minimize validation mistakes, breaking ties with cross-entropy and then
  smaller strength. Zero is eligible. The unrotated reference is ordinary
  rank-k SVD. Weight and factor hashes are saved before evaluation.

## Singles equation

For a thin SVD $W = U \Sigma V^T$, let $A = U \Sigma$. Write the compressed
weight as $W(P) = A P V^T$ with $P=CC^T$ and $C^TC=I_k$. This restricts FC1
to the 256-dimensional row space, excluding 528 right-null directions. The
first $k$ singular coordinates are the reference $T$ and the rest are $B$.

Differentiate calibration cross-entropy at the truncation $P_0$, with all other
layers fixed. For $G=\partial L/\partial W(P_0)$ define

$$
H=\operatorname{sym}(A^T G V), \qquad
\left.\frac{\partial L}{\partial K_{BT}}\right|_{K=0}=2H_{BT}.
$$

We choose a diagonal field based on singular values and add only the
tail–bulk block observed by this derivative. Set $D=-\operatorname{diag}(s/s_1)$,
$B_\eta=\eta H_{BT}/\lVert H_{BT}\rVert_2$ (zero for a zero gradient), and

$$
F=\begin{pmatrix}D_T & B_\eta^T \\ B_\eta & D_B \end{pmatrix}.
$$

Take the lowest $k$ eigenvectors $C$ of this symmetric matrix with LAPACK
DSYEVD. The basis is orthonormal, so the overlap matrix is the identity.
The graph amplitudes $Z=C_B C_T^{-1}$ solve

$$
B_\eta + D_B Z - Z D_T - Z B_\eta^T Z = 0.
$$

The first-order control drops the quadratic term and orthonormalizes the
columns of $\begin{pmatrix} I \\ Z \end{pmatrix}$. Its denominators are $(s_i-s_a)/s_1$ for tail $i$ and
bulk $a$. This control isolates the effect of solving the coupled equation.
It is possible to represent either subspace by an exponential.

For $Z=L\tan(\Theta)R^T$, let the skew generator have lower block
$K_{BT}=L\Theta R^T$, upper block $-K_{BT}^T$ and zero diagonal blocks.
We verify numerically that $e^K P_0 e^{-K}=CC^T$. The fixed field is a
modeling assumption. A small Riccati residual establishes a solution of that
model only. We separately compute the residual gradient of the nonlinear
loss, $2\lVert (I-P)H(P)C\rVert_F$.

Occupation $n_j=\sum_i C_{ji}^2$ is the diagonal of this projector in the
original singular basis. Its entries lie in $[0,1]$ and sum to $k$.
The projector itself has only zero and unit eigenvalues. The deployed factors
are $(AC)$ and $(C^TV^T)$, so storing a rank-$k$ layer costs $k(m+n)$
scalars plus bias. All savings compare counts at equal precision.

## Testing independence

FC1-only and FC2-only solutions each start from the dense network. The
**both** row uses those exact two factor pairs without reselection. Two additional
order controls hold the first chosen pair fixed and recompute the second
gradient and strength in that context. This measures the value of conditioning
one layer on the other. The test-error interaction in percentage points is

$$
I=e_{12}-e_1-e_2+e_{\mathrm{dense}}.
$$

Positive values mean more errors than the additive prediction. The paired
95% intervals resample the same images for each model (20,000 resamples).
They describe image sampling for these checkpoints only. Multiple comparisons
are unadjusted. One seed cannot establish generality across training runs.

## Reproduce from the repository root

Use Python 3.11 and run the following in Bash. Training and evaluation use
the two workflows in `.github/workflows/ecs-singles*.yml`. The initial
compression run reuses the training artifacts. This local recipe also works
after the Actions artifacts expire.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
src=experiments/ecs_singles
mkdir -p "$src/wwpkg"
ref=8fcfe6d1b358b790921ea4e2d8050686bf1963d6
for module in WW_sharp_mp WW_fit_backends; do
  curl -fsSL "https://raw.githubusercontent.com/CalculatedContent/WeightWatcher/$ref/weightwatcher/$module.py" -o "$src/wwpkg/$module.py"
done
python "$src/check_singles.py"
for dataset in mnist fashion; do
  out="out/$dataset-1"
  python "$src/train.py" "$dataset" 1
  python "$src/freeze.py" "$out"
  python "$src/evaluate.py" "$out"
  python "$src/plot.py" "$out"
  python "$src/verification/audit.py" "$out"
done
```

The Actions artifacts include the original and factorized weights, the frozen
model manifest, validation trace, amplitudes, occupations, numerical diagnostics,
predictions, test scores, interaction estimates and the rendered plots.
