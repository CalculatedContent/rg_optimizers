# Independent activation-weighted compression on Tiny Shakespeare

[Dense replay and calibration](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50983303947) ·
[Compression and held-out scores](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50983679990)

The question is whether hidden projections can be compressed one at a time
and then used together without losing next-character accuracy or increasing
perplexity. This extends the activation-only control from the image MLPs.
It uses no labels for the rotations, no fine-tuning and no loss-gradient or
connected doubles amplitudes.

## Observed results

SGDM met both criteria on this test split with 10.74% lower FP32 storage.
AdamW saved 9.50% and improved perplexity but lost seven correct predictions.
Both validation searches selected precisely the independent ranks. In each
case, an independent NumPy and SciPy replay of the dense and compressed
checkpoints reproduced the exact number correct and agreed with PyTorch
within 0.000001 perplexity. Paired intervals for both accuracy changes include
zero. Treat the changes as single-checkpoint observations.

Assigning all 24 matrices their individual Slope-MP counts degraded both
metrics substantially. The AdamW block 0 FC2 fit reached the upper alpha bound
of 6.5. Both validation choices kept block 0 FC2 at full rank. Reducing that
matrix alone to 96 cost 76 correct test predictions on each network.

### AdamW, step 24,000

| Plan | Matrices reduced | Bytes saved | Test accuracy | Perplexity | Change in correct predictions |
|---|---:|---:|---:|---:|---:|
| Dense | 0 | 0.00% | 53.2339% | 5.05503 | +0 |
| Independent ranks | 23 | 9.50% | 53.2213% | 5.04687 | -7 |
| Independent FC1 and FC2 | 7 | 4.74% | 53.2034% | 5.04144 | -17 |
| Independent attention | 16 | 4.77% | 53.2769% | 5.06100 | +24 |
| SVD at selected ranks | 23 | 9.50% | 53.0169% | 5.07331 | -121 |
| Slope-MP counts | 24 | 63.02% | 27.1136% | 17.01105 | -14,567 |
| All feed-forward at rank 96 | 8 | 13.10% | 52.9344% | 5.10996 | -167 |
| All matrices at rank 96 | 24 | 15.07% | 52.9093% | 5.11033 | -181 |

The validation choice was `independent`. The exported network made
1,062 different predictions on 55,769 targets. The numbers for
identical plans describe a single network.

[All test rows](results/adamw/test.csv) · [Paired changes](results/adamw/paired.csv) ·
[Individual validation sweep](results/adamw/validation_layers.csv) ·
[Joint ranks](results/adamw/validation_joint.csv) · [Frozen decisions](results/adamw/frozen.json)

### SGDM, step 20,000

| Plan | Matrices reduced | Bytes saved | Test accuracy | Perplexity | Change in correct predictions |
|---|---:|---:|---:|---:|---:|
| Dense | 0 | 0.00% | 51.4981% | 5.45537 | +0 |
| Independent ranks | 19 | 10.74% | 51.5161% | 5.45180 | +10 |
| Independent FC1 and FC2 | 6 | 7.87% | 51.5232% | 5.45077 | +14 |
| Independent attention | 13 | 2.87% | 51.4874% | 5.45642 | -6 |
| SVD at selected ranks | 19 | 10.74% | 51.4479% | 5.45095 | -28 |
| Slope-MP counts | 24 | 60.68% | 33.2281% | 13.64579 | -10,189 |
| All feed-forward at rank 96 | 8 | 13.10% | 51.3798% | 5.47268 | -66 |
| All matrices at rank 96 | 24 | 15.07% | 51.3637% | 5.47249 | -75 |

The validation choice was `independent`. The exported network made
372 different predictions on 55,769 targets. The numbers for
identical plans describe a single network.

[All test rows](results/sgdm/test.csv) · [Paired changes](results/sgdm/paired.csv) ·
[Individual validation sweep](results/sgdm/validation_layers.csv) ·
[Joint ranks](results/sgdm/validation_joint.csv) · [Frozen decisions](results/sgdm/frozen.json)

## Models and splits

Both original seed-1340 checkpoints have four transformer blocks, four heads,
width 128, context 64, a 65-character alphabet and 804,096 distinct parameters.
AdamW uses the validation-selected step 24,000 from the 100k native run. SGDM
uses its archived step 20,000 endpoint. Different schedules and checkpoint
policies mean these numbers do not compare optimizer quality.

The script replays the archived validation loss to within 1e-5 nats before
measuring any activations. It verifies the original model and corpus hashes.
It uses the original chronological 90/5/5 split, the original tokenizer and
nonoverlapping contexts of 64, including the short last context. Each of
validation and test has 55,769 scored targets. The same public benchmark was
used previously. This run freezes the decisions before scoring test tokens.

## Matrices and selection

1. Collect uncentered input second moments C from 1,024 disjoint contexts
   distributed across the training split. Each of the 24 projections sees
   the original dense model. The Q, K and V weights are split across projection
   types, leaving all four heads together in each matrix. The output of the
   attention heads feeds O. FC1 expands to 512 units. FC2 projects the GELU
   activations back to 128. Keep the tied output and token weights, positional
   embeddings and layer norms intact.
2. For each matrix W use the k leading eigenvectors U of W C Wᵀ and apply
   U Uᵀ W. This minimizes mean squared error in the linear output at rank k.
   For a fixed rank the operator never depends on any other compressed matrix.
   The SVD controls use the top left singular vectors of W at the same ranks.
3. Sweep ranks 32, 48, 64, 80, 96, 104, 112, 120, 124, 126 and 127, and the
   individual WeightWatcher Slope-MP posterior count. Exclude ranks without
   storage savings. The tail intervention uses the inferred count in the
   activation basis. It need not reproduce the original spectral subspace.
4. Find each matrix's smallest independently passing rank on validation.
   Require accuracy at least as high and NLL no larger than dense. Keep a
   matrix dense if no rank qualifies. Combine these choices exactly once for
   the independent result. Also evaluate its feed-forward and attention subsets.
5. Separately score common-rank plans for all matrices and for each family,
   the tail plans, and a greedy subset of independent choices. The greedy rule
   visits larger storage reductions first and keeps each addition only when
   that combination passes both validation criteria. The primary plan is the
   smallest qualifying candidate by bytes, breaking ties on loss then accuracy.
   If no plan qualifies, report a dense fallback explicitly. Joint validation
   selection can change ranks or membership but never refits a projection.
6. Save the decisions, then compare the selected plans, matched controls and
   rank-96 stress tests on the full test text. Every model uses FP32. A pass
   requires both metrics to match or beat dense using fewer bytes. The
   pointwise intervals resample paired 1,024-character chunks 2,000 times
   with a partial final chunk weighted by its length. They describe text
   variability on a single seed. There is no correction for multiple comparisons.

## Stored model and measurements

For a compressed m by n matrix, pivoted QR selects k independent rows.
Store those rows, the coefficients for the remaining rows and a row
permutation. This costs k(m+n−k) FP32 values and m indices. The indices
are uint8 for 128 outputs and uint16 for 512. The compact representation
changes storage but preserves the rank-k map up to FP32 roundoff. Report
model array bytes including indices, all unchanged weights and tied weights
counted once. These figures exclude archive headers and runtime allocations.
They do not imply faster inference.

The compression artifacts include the FP32 deployment arrays, frozen
decisions, validation trials and per-character test predictions and losses.
Blocks are numbered 0 through 3. In the single-matrix test rows, only_KEY
uses the independent rank or rank 96 for a matrix left dense. An additional
fixed96_KEY row supplies the common intervention if the independent rank
was different. Several plans can identify the same weights.

Occupations are the diagonal entries of the retained left projector in the
original left singular basis, ordered by decreasing squared singular value.
They sum to the chosen rank. Results include occupations at the Slope-MP
count, rank 96, primary ranks and independent ranks.

## Reproduce and audit

The exact dependencies, source commits and calibration archive IDs are in
`.github/workflows/shakespeare-moments.yml` and
`.github/workflows/shakespeare-activation.yml`. The calibration stage imports
the archived character model at
`c98a8d5b6d5828da2b6c2fd2d98291dcc2997eb8`. The AdamW tensor reader is from
`be86585de815bbb6c0fc2f38850581a716eda044`. The corpus helper is from
`a61c56540451979420e23ff866b03647444ad4e1`. Slope-MP uses the CPU source
from the WeightWatcher 0.9.4 candidate at
`8fcfe6d1b358b790921ea4e2d8050686bf1963d6`.

To independently test a locked deployment without PyTorch, extract an
optimizer's compression artifact into `output/`. With NumPy and SciPy installed,
run the following from the experiment directory.

```bash
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o input.txt
OPENBLAS_NUM_THREADS=1 python inference.py output/primary.npz input.txt test
python audit.py output
```

The independent implementation checks the input digest and replays the four
blocks from the stored arrays. Minor numerical differences between PyTorch
and SciPy can affect near-tied labels. To regenerate the occupation data,
extract the matching calibration artifact into `prepared/` and run
`python diagnostics.py prepared output`.
