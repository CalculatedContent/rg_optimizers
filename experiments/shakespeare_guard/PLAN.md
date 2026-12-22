# Shakespeare Guard analysis plan

Written after launch, before inspection of training outcomes or spectra.

## Question

Does fine-tuning a character language model to detect threats create more low-α updates near the output than a matched neutral classification task? Does this signal coincide with worse generalization? The classifier reads synthetic, paired English sentences. It has no refusal policy, no free-form chat training and no Meta examples. The guard and neutral labels describe two attributes of the same sentences. This is a narrow test of an analogy to Llama Guard.

## Design

- Five paired starting points, AdamW seeds 1340 through 1344 at each run's minimum validation perplexity. The five runs share data, so variation across seeds captures training variation only.
- Same full-parameter AdamW settings in all arms. Batch size 16, 1,024 updates, fixed learning rate 0.0002, no weight decay, gradient clipping at 1. No heads or layers are added.
- Guard, neutral time of day, and randomly permuted labels use the same prompts, two output characters, and 65-way next-character training loss on the label alone. Random labels are independently shuffled within each split. Two additional controls continue next-character training on ordinary Shakespeare and on the matched synthetic passages. Language controls have more supervised positions per step.
- Training, validation, and test each use distinct combinations of action and time words. Split sizes are 512, 256, 256. These examples are correlated by construction. The action frame changes more than the time frame. Difficulty can differ.
- Evaluate at steps 0, 1, 4, 16, 64, 128, 256, 512, and 1,024. Retain all four blocks and six matrices per block (Q, K, V, O, FC1, FC2). Examine token and positional embeddings separately. The output head and token embedding are tied. At step 0 there is no update spectrum.

## Primary comparison

At step 1,024, compute the fraction of valid Slope-MP estimates below 2 in the update matrices (current weights minus initial weights), by block and seed. Compare the last block with the first, then subtract the same difference in the neutral task within each seed. Report the direction and size, with all five seed values. Never treat the individual matrices as independent experimental repetitions. Also show the two language controls and the shuffled labels. The update exponent is a fit on the difference matrix, not the difference in exponents.

## Secondary checks

Show continuous exponents, MLE sensitivity, sensitivity to fit boundaries and short tails, stability of the full weights, correlation traps and stable rank. Compare classification training loss with validation loss and unseen test accuracy. Select early stopping separately per seed by validation binary cross-entropy and compare with the final checkpoint. Never select using the test set. Record original text perplexity separately as a retention measure. A low exponent alone does not establish overfitting. Small or nearly low-rank updates can give unstable fits, especially at the first steps. A single trap permutation per block matrix is noisy. Treat joint trap patterns as descriptive.
