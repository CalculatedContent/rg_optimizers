# What puts modified AdamW near two at 20k?

The clipped model average for modified AdamW is 1.9769 at its minimum mean test perplexity. Layers above two contribute +0.3881 relative to two; layers below two contribute −0.4113. SGDM at its 33k minimum has an almost identical negative contribution but a much smaller positive one. Normalization happens independently among the 18 matrices in each seed. The tables then average those five per-seed results.

| Optimizer / updates | Raw average | Clipped α, raw weights | Clipped average | Clipped contribution above two | Clipped contribution below two | Clipped weight above two |
|---|---:|---:|---:|---:|---:|---:|
| Modified AdamW, 20k | 2.5201 | 2.1378 | 1.9769 | +0.3881 | −0.4113 | 29.91% |
| Native AdamW, 20k | 2.5566 | 1.8772 | 1.7465 | +0.1597 | −0.4133 | 17.11% |
| SGDM, 33k | 1.9672 | 1.7004 | 1.6730 | +0.0843 | −0.4113 | 9.85% |
| SGDM, 20k | 1.8630 | 1.6486 | 1.6390 | +0.0514 | −0.4124 | 6.82% |

The five modified model averages are 2.0251, 1.9686, 2.0277, 1.9288, and 1.9340. An individual matrix can contribute on opposite sides of two in different seeds. The threshold table groups by each fit’s own exponent before averaging.

## Exact accounting

Write qᵢ for a matrix’s share of the total weight, with wᵢ=(kᵢ/Nᵢ)/(Dᵢ+0.02) and qᵢ=wᵢ/Σwⱼ. Each layer’s contribution to the deviation from two is qᵢ(αᵢ−2); adding those contributions to two returns the model average. The clipping rule retains the actual fitted k after removing up to six upper eigenvalues. The complete spectrum supplies N both before and after clipping.

For an initial fit and a final fit, the forward calculation first changes α at the original q. It then changes q with the final α in place. Matrix i contributes q₀(α₁−α₀) from the first step and (q₁−q₀)(α₁−2) from the second. A symmetric calculation averages both possible orders. Its exponent term is (q₁+q₀)(α₁−α₀)/2. Its weight term is (q₁−q₀)((α₁+α₀)/2−2). Each pair sums to the exact per-layer change, including the effect of renormalizing weights. Centering at two makes each layer’s signed contribution interpretable. The order and centering influence how a change is assigned to its components, but never change the total. These decompositions describe arithmetic changes in an estimate and do not establish a causal role in training.

For modified AdamW’s raw-to-clipped change of −0.5432, the forward calculation assigns −0.3823 to new exponents and −0.1609 to new weights. The symmetric calculation gives −0.7542 and +0.2110 because large changes in exponents occur together with large changes in weights. At 20k modified AdamW, the four MLP expansions account for −0.2438 of the total change, followed by attention outputs (−0.1122) and QKV matrices (−0.0977).

## Which matrix families retain the balance?

In the final modified average, the QKV family contributes +0.1589 relative to two. The token embedding contributes +0.0502, MLP expansions +0.0250, attention outputs −0.0160, the position embedding −0.0570, and MLP outputs −0.1843. Individual effects within a family can have opposite signs.

The leave-one-out table recomputes the average after omitting either one matrix or one entire family and renormalizing the remainder. Omitting all four QKV matrices yields 1.7991. Omitting all four MLP outputs yields 2.2567. Omitting a single matrix gives 1.9057 for the first attention output and 2.0804 for the last MLP output. These checks change the reported average; the trained model and its perplexity stay the same.

The final modified-minus-SGDM difference is +0.3039 at the respective minima, or +0.3378 at matched 20k. Modified-minus-native at 20k is +0.2304. These comparisons match each layer and seed identifier across optimizers. The symmetric terms for modified minus SGDM at their minima are +0.4476 from exponents and −0.1438 from weight shares.

## Reproduce

The portable input contains the 720 published raw/strict matrix fit records for these four checkpoints. Python needs pandas and NumPy for the tables and Matplotlib for plotting. Rebuild all tables and figures from this directory:

```sh
python attribute.py
python plot_attribution.py
```

layer_contributions.pdf contains a separate page per optimizer/checkpoint. The left panel shows qᵢ(αᵢ−2) after clipping and the right panel shows its change from the raw fit. Colors distinguish the five seeds; the diamond reports the arithmetic mean.

layer_attribution, family_attribution, and model_attribution report five-seed means and standard errors. The by_seed files preserve the exact paired terms. above_below gives each side’s normalized weights and signed contributions. leave_one_out reports the renormalized estimates and within-seed differences. To use the complete published layer_fits.csv instead of the bundled slice, pass its path via `--fits`.

[Original SGDM archive](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k) · [AdamW archive](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results) · [Strict-six fit method](https://github.com/CalculatedContent/rg_optimizers/tree/f0a39ae2fb4a593968e0d2a97561c155bf94d673/experiments/relative_tail_paper/shakespeare_clip_xmax6)
