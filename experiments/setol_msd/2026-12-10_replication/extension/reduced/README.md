# Native reduced-width Q/K verification

This audit checks whether variable-width head factors can implement the exploratory product-only comparison from attention_budget.py. It compares two compressed implementations. It does not measure their fidelity to the uncompressed model.

## What was checked

- For each of 16 heads in one checkpoint, write Qᵀ = A R and Kᵀ = C T using economy QR. Compute a 32 × 32 SVD of R Tᵀ, then multiply its left and right vectors by A and C. This produces the singular vectors of QᵀK without forming its 128 × 128 SVD. The script checks reconstruction of every full-rank product before compression.
- Retain the largest 256 singular values across all heads. Split their square roots equally between the two factors. A head assigned rank k stores two arrays of shape k × 128 and actually computes queries and keys with width k. Values retain width 32. Scores use the original multiplier 1/√32 in every head. Changing it to 1/√k would alter the attention distribution.
- Independently evaluate the reduced model in float32 with no padding. Compare all logits and top-1 decisions with the padded reference that directly factorizes each 128 × 128 score product. Cross-entropy uses float64 log-sum-exp on each model's float32 logits. Each run uses identical input tokens and resets positions every 64 characters.

## Measured findings

All 240 head ranks agreed with the reference, with individual ranks ranging from 2 to 32. The SGDM pilot at step 20,000, seed 1340, uses the full test split of 55,769 targets. Each other checkpoint uses its first 4,096 test targets. The 15 models therefore contribute 113,113 paired predictions on overlapping text. No top-1 predictions differed between implementations. The largest absolute logit difference was 5.73 × 10⁻⁵ or less and the largest absolute cross-entropy difference was below 4.43 × 10⁻⁸ nats per target. This is empirical numerical agreement within the checked inputs. Logits are not bit-identical.

Each original checkpoint contains 812,416 serialized scalars including a second copy of the tied 65 × 128 token embedding. That gives 804,096 unique model parameters. The original 8 dense Q/K matrices occupy 131,072 scalars. Native factors occupy 2 × 128 × 256 = 65,536 scalars. The reduced model has 738,560 unique parameters, 8.15% fewer overall. This accounting excludes metadata for head shapes, caches, and temporary workspace. Throughput was not measured.

## Reproduction

Run python -B verify_reduced.py in the reduced directory, keeping the parent extension package, original checkpoint folders and input text intact. NumPy, SciPy and pandas are required. The reference code reads sgdm/seed_* beneath extension/input or the original github/sgdm-five/seed_* folder. The code writes comparison.csv and uses single-threaded BLAS. In the CSV, ce_error is native minus padded, n counts targets, and the ranks column lists heads in block-major order.
