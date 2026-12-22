# Can reduced ranks retain the dense model's accuracy?

[GitHub Actions run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50981054948) ·
[Seed-1 checkpoints](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50976647869)

A pair passes the accuracy target if it stores fewer bytes than the original
network and makes no more classification errors on the 10,000 official test
images. We separately count predictions that differ, including changes from
one wrong class to another. A perfect agreement count on one finite dataset
does not certify that two networks compute the same function.

## Results on the official test split

These are the frozen FP32 results with FC1 and FC2 compressed together. Each
cell reports correct classifications out of 10,000, FC1/FC2 rank and storage
reduction, respectively. The dense baseline uses 1,077,288 bytes.

| Decision rule or control | MNIST | Fashion-MNIST |
|---|---|---|
| Dense | 9,789 | 8,927 |
| Smallest validation-qualified pair | 9,805 · 96/80 · 52.33% | 8,922 · 128/96 · 40.64% |
| Lowest validation error | 9,787 · 208/144 · 14.88% | 8,933 · 208/144 · 14.88% |
| Closest validation predictions | 9,789 · 255/254 · 0.15% | 8,927 · 255/254 · 0.15% |
| Original singles sweep | 9,765 · 176/120 · 24.88% | 8,871 · 192/124 · 20.49% |
| Updated method at Slope-MP ranks | 9,502 · 51/9 · 78.40% | 8,508 · 47/9 · 79.80% |

The primary choice meets the accuracy target on MNIST. It makes five extra
mistakes on Fashion-MNIST. The alternative that minimizes validation error
meets the target on Fashion-MNIST but makes two extra mistakes on MNIST.
Choosing a different winner for each dataset after inspecting these results
would be a retrospective comparison. The only shared rule matching both
baseline scores saves just 1,620 bytes and changes two Fashion-MNIST decisions,
one fix and one regression. There is no demonstration of substantial
compression with guaranteed accuracy retention.

All three cross-method decisions picked the activation-only projection. At
the smallest qualifying ranks the supervised variant selected step zero
in both layers on both datasets. The original singles sweep missed both
targets. The results do not establish a benefit from the coupled update.
For the updated method at the original tail ranks, FC2 alone scores 95.07%
and 85.47% respectively. That rank-nine bottleneck merits particular scrutiny.

[MNIST evaluation](mnist-1/heldout.csv) ·
[Fashion-MNIST evaluation](fashion-1/heldout.csv) ·
[MNIST selection](mnist-1/decision.json) ·
[Fashion-MNIST selection](fashion-1/decision.json)

## Protocol

Each training checkpoint is checked by digest. Reuse the original split of
50,000 training examples, 5,000 calibration examples and 5,000 validation
examples. Keep FC3 and all biases unchanged. Construct FC1 and FC2 candidates
independently, with the other layer dense. Only then evaluate the listed rank
pairs on validation data. Each pair combines the two fixed solutions. There
are no updates conditioned on the other compressed layer.

Three methods are included.

* **original** uses the original right-projector singles equation with one
  calibration gradient per rank. The sweep includes higher ranks and eight
  choices of strength, including zero.
* **moment** is an activation-based control. Project the output of the weight
  matrix onto the top eigenvectors of the uncentered second moment of its
  pre-bias outputs on the 50,000 training examples. There are no supervised
  updates. This method also includes higher ranks allowed by compact storage.
* **updated** starts from the same activation basis and performs supervised
  recalibration of the retained subspace. It uses up to 80 successive
  eigensolves per layer and rank on batches of 1,536 sampled with replacement
  from the combined training and calibration sets. These batches include
  random translations of up to two pixels for digits and one for clothing,
  plus horizontal flips for clothing. This uses extra supervision and data
  augmentation. The comparison cannot isolate the contribution of iteration
  from augmentation or the change of basis. A selection of step zero means
  the unmodified moment solution was used.

For the updated method write the projected weight as $PW$, with $P=QQ^T$.
Let $H$ be the symmetrized derivative of the supervised cross-entropy with
respect to $P$ and $B=(I-P)HQ$. Use the lowest $k$ eigenvectors of

$$
-P + r (BQ^T + QB^T)/\lVert B\rVert_F
$$

to define the next projector. The radius decays from 0.14 toward 0.015.
This solves a series of local singles problems. The algorithm leaves the
dense weights in place while learning rotations, and never optimizes
independent doubles. The selected rotations are folded into the exported weights.

## Selection and audit

For each layer and rank, minimize validation mistakes, then cross-entropy.
The primary choice, **smallest**, is the least storage among the listed pairs
that match or beat dense validation accuracy, with cross-entropy as tiebreaker.
The same rule is also applied within each method. If no pair qualifies, use the
fewest validation errors and flag the miss. **lowest_error** instead minimizes
validation mistakes, then cross-entropy and bytes. **agreement** chooses the
smallest moment solution with zero changed validation predictions, falling
back to the least changes over all pairs if needed. **updated_tail** checks
the updated method at the original Slope-MP ranks. Several labels may pick the
same network.

The design stage writes all choices before the evaluation step accesses the
official test split. FP32 is the deployment comparison. FP64 is a precision
check. This is a follow-up experiment on the same public benchmarks as the
original pilot, so the tests have been seen in aggregate. No test label
chooses a rank, step or model in this experiment. Results describe one seed.

## Compact representation

For a rank-$k$ layer with $m$ outputs and $n$ inputs, use pivoted QR to select
$k$ independent rows. Store these $k n$ entries and a matrix of $(m-k)k$
coefficients that reconstructs all remaining rows. Inference multiplies
only these two arrays and then restores the row ordering. This is an exact
refactorization of the selected low-rank matrix up to floating-point rounding.
The reported byte counts include 256 one-byte row indices per compressed
layer and all uncompressed parameters. They exclude container overhead.
They measure storage, without making a claim about latency.

## Run and verify

Use the original seed-1 training artifacts from the linked run in
`out/mnist-1` and `out/fashion-1`. From the repository root, run these commands
with Python 3.11, NumPy 2.3.5 and SciPy 1.17.0.

```bash
export PYTHONPATH=experiments/ecs_singles OPENBLAS_NUM_THREADS=1
src="$PYTHONPATH/retention"
python "$src/test.py"
for dir in out/mnist-1 out/fashion-1; do
  python "$src/design.py" "$dir"
  python "$src/examine.py" "$dir"
  python "$src/verification/check.py" "$dir"
done
```

The two Actions artifacts contain the FP32 deployments, the decision manifest,
all development scores, all frozen test results and predictions. To audit a
downloaded artifact run `verification/check.py` on its extracted directory.
Its `predict` function loads a single FP32 deployment such as
`smallest.npz` and takes a batch of 784 pixel values per image scaled to [0,1].
