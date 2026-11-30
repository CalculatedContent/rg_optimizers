# Which reported MLP numbers depend on layer averaging?

This audit applies both averaging rules to the same 3,510 fitted layers. The original v9 rule uses the square root of the retained count, k, divided by D + 0.02. The update uses the retained fraction k/N divided by the same quantity. N is the recorded full spectrum size for that layer (256, 256 and 10 for FC1, FC2 and FC3). The calculation normalizes the three weights inside each individual checkpoint. The matched central means then average complete checkpoints across the seeds shared by all three optimizers, with the same weight for each seed. This audit does not refit any individual layer.

The source fractions change some of the inferences. In the five central digit runs, one modified checkpoint comes closer to two relative to its paired native AdamW checkpoint, and all five gain accuracy. Among the 40 stable digit pairs, 27 increase the model exponent, 14 approach two, and 10 both approach two and gain accuracy. The former rule gave 39, 23 and 16 for those last three counts. Small FC3 has 26.4% of the normalized weight under native AdamW and 24.6% under modified AdamW at the central digit setting. The original weights gave 5.0% and 4.4%, respectively.

The six test-accuracy markers identify the same checkpoints as before. The exact Fashion modified-AdamW tie compares 2.13695 at epoch 20 with 2.32658 at epoch 60. Both checkpoints score 90.26%. The three validation winners also stay fixed. Their exponents are now 2.337 (digits), 1.967 (original Fashion) and 2.349 (continued Fashion).

The two Muon figures display per-layer exponents. The original 500-epoch notebook saves the layer exponents without their tail counts or KS distances. Its v9 summary explicitly uses equal layer weights and a standard deviation across three layers. The original arithmetic means of 2.402 ± 0.339 and 2.124 ± 0.170 reproduce from the saved rows. The 30-epoch Muon plot summarizes independent seeds for each layer. The hidden-layer ERG table also uses each layer directly. Of 254 layers above two, 246 have positive gaps, and of 282 below two, 133 have negative gaps. Changing the model-level average preserves these counts.

To reproduce, set the first argument to the folder containing the paper's archived layers.csv.gz and metrics.csv.gz and the second to the 500-epoch notebook's saved summary rows. In a checkout or companion archive with the published input directories, for example:

```sh
python audit_v9_numbers.py --mlp-data /path/to/mlp/data --muon-rows /path/to/muon/inputs/published_mnist_muon_rows.csv --output /tmp/v9_number_check
```

The output CSVs contain both the v9 and replacement values. The script independently checks the published old paired counts and the new counts, the two central close-to-two counts and all 536 hidden-layer gap observations. The central layer table preserves the equal-weight FC1–3 information separately from the model-level estimator.
