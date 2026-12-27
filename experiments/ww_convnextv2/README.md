# ConvNeXt V2 weight spectra

The experiment uses the official Atto and Tiny 224px ImageNet-1K fine-tuned releases. Freeze model and dataset revisions and check all input digests. Score a fixed, stratified sample of 100 validation images per Imagenette class, using the original 1,000-way output and each model's processor. This is a subset benchmark. Only hashes, predictions, scores and spectral diagnostics are saved.

The pointwise expansion and contraction matrices are the primary analysis. The classifier is separate. Each convolution has two views. Pooled uses WeightWatcher spatial slices. Unfolded arranges each output channel's filter as one row. A depthwise convolution has one input channel per group and a 7 by 7 kernel. Its pooled slices have rank at most one each and its unfolded matrix has at most 49 nonzero singular values. Neither view should be combined with the pointwise averages. All channelwise scales and biases appear in the inventory. Failed fits are retained, never averaged, and a trap shared by estimators is counted once.

Reproduce with the pinned workflow and the experiment files. Use saved pins.json and targets.csv for the exact releases and images. Model weights and images are excluded from the archive.
