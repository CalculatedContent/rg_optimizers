# K/Q spectral flow during pretraining

Research program opened 2026-12-24 · Exploratory

## Working hypothesis

When attention blocks interact weakly across depth, the spectral exponents α of their key and query matrices tend to approach 2 as held-out loss falls. Stronger interactions may cause correlations to accumulate in some blocks and dissipate in others. In that regime, middle and late blocks may move in different directions even as the model improves.

A model can approach marginality collectively while individual layers remain away from 2. Track both the distance of the mean from 2 and the mean of the individual distances. Only the former allows opposite deviations to cancel. Neither statistic alone measures coupling.

## Initial evidence

The [68 run summaries](evidence/2026-12-24_cases.csv) preserve the three exact family names from the December 24 WW_cases.csv export, including auxiliary seeds. Counts use the original case labels. Each row represents a training trajectory, not an independent checkpoint.

| Family | Toward | Mixed | Opposite | Away |
| --- | ---: | ---: | ---: | ---: |
| Pico | 1 | 2 | 0 | 0 |
| Pythia | 1 | 4 | 0 | 0 |
| DataDecide | 0 | 56 | 3 | 1 |

- **Pico-11M** and **Pythia-410M** are the two positive examples. Each estimator used 125 and 144 checkpoints respectively. Pico-65M and Pico-181M both have high Slope-MP distance scores (0.986 and 0.962), yet both carry mixed labels. The evidence supports selecting individual runs for replication. It does not establish a family-wide rule.
- **DataDecide** provides a useful stress test. On C4-10M, the default seed has distance scores of +0.687 for MLE and −0.945 for Slope-MP. Both auxiliary seeds have mixed labels. The reported middle-versus-late block split remains a lead. The summary lacks block-level measurements, and the controls have yet to isolate a coupling mechanism.
- **Estimator sensitivity** also appears in the separate [final-checkpoint comparison](../../data/weightwatcher_ladders/2026-12-23/plots/alpha_vs_perplexity.csv). At DataDecide FineWeb-Pro 10M step 15117, the same 16 valid K and Q fits give pooled α of 1.896 with Slope-MP and 2.436 with WWFit MLE. A value below 2 alone cannot diagnose overfitting. Benign compression remains a possible explanation.

To audit the counts, group the CSV by family and case and count rows. The export preserves the original scores and labels but omits the classifier thresholds and raw spectra. The protocol below defines prospective tests. It does not reconstruct the historical classifier.

## Prospective replication protocol

1. Match runs on architecture, corpus, optimizer, schedule and token budget. Vary one factor at a time across seeds. Pin checkpoint revisions and evaluate the same held-out tokens with a fixed tokenizer, context and stride within each comparison.
2. Extract K and Q according to the architecture's actual head layout. Save one row per run, checkpoint, block, projection and estimator. Include matrix shape, α, fitted cutoff, tail count k, larger dimension N, fit quality and failure reason. Keep failed fits and report coverage. Save validation loss and perplexity once per checkpoint.
3. Fit WWFit MLE and Slope-MP side by side. For K, Q and pooled K+Q, use weights k/N normalized over valid fits. Compare with equal weights and Gram effective rank exp(−Σ p log p), where p is the normalized squared singular value distribution. Count original matrices once for the whole-model comparison.
4. For each estimator, compare |mean α − 2| and mean |α − 2| against loss within runs. Report Spearman correlations over the full trajectory, the final half and successive changes. Positive distance–loss correlation means smaller distance accompanies lower loss. Compare middle and final thirds by block depth separately from late training. Use contiguous checkpoint windows for uncertainty and replicate across seeds.
5. Test coupling independently. On fixed inputs, perturb one block's attention output by a fixed relative norm and measure downstream changes in attention outputs by depth. Compare against matched random perturbations. Test compression separately by truncating K or Q at matched retained ranks and measuring the change in held-out loss.
6. Freeze analysis choices before testing held-out families. The hypothesis predicts stronger distance–loss agreement under weaker measured coupling and larger depth differences under stronger coupling. If matched runs show neither effect, or estimator choice alone explains the split, revise the coupling hypothesis. Test capacity, tokens per parameter and schedule as competing explanations.

## Organizing campaigns

Copy [the run template](templates/run.json) to `campaigns/<campaign_id>/runs/<run_id>/attempt-<n>.json`. Give each training seed and configuration a stable run ID. Record retries separately. Keep the protocol and control assignments in the campaign directory. Store large spectra, checkpoints and measurement tables in durable artifact storage and record each URI, checksum and row count in the manifest. Generate campaign indexes from manifests to avoid concurrent edits to a shared ledger.
