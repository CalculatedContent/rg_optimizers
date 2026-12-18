# Workflow artifact verification

GitHub reported the following SHA-256 digests for the principal non-expired archives on 18 December 2026. The linked workflow logs record the matrix and row counts. Component-level hashes for downloaded solver shards also appear in [the optimizer archive manifest](optimizers/full/archive.csv).

| Run | Artifact | Bytes | SHA-256 |
|---:|---|---:|---|
| 50216426844 | joint-ad-panel | 685,094 | `81bfc1c029cc06f9e84d16ad612e23e45ad23480468d254570e56ab1b931534f` |
| 50216426844 | joint-ad-both | 319,167 | `bf1c0df28f3fea8bfb28df33adf4967266db459b8c70a5222f8021adcd9502de` |
| 50218775049 | shakespeare-rank-benchmark | 6,303,419 | `edf8f585d4f54e338c3d656ea98be427ef4534af774432f5fc081967f317f240` |
| 50219674382 | paired-starts-and-solvers | 6,632,653 | `248de4e5bc177dd09d02c443b005a5ef42c448932f3a925a605ade10cec7ed33` |
| 50219674382 | study-distorted | 1,382,068 | `c4fa8ca57ff4bcea3aebaf0c00a7a18a2a79a9b4d2eb87133fad32795fdc6685` |
| 50219674382 | study-tail | 2,825,339 | `fd5e72c1f130e35061b4dfd99da5e800a69481d111b2cd91128f610cfaa85405` |
| 50219674382 | study-logbands | 1,497,953 | `41b12875ab53d710806cdf5075e37a63523232dedbfbd7f7cf6ca717d130f968` |
| 50220744766 | cutoff-diagnostics-sg1344 | 167,140 | `703ae9c3bc5eab00c0f6f6ec90d103a5c25a5eb4a376bb8752b2fd142d3165e2` |
| 50220744766 | cutoff-diagnostics-vectors | 945,974 | `651122f2eaa0885d11929f0e31fa448e8639595239e352e5cb4b8240c4925de5` |
| 50220744766 | cutoff-diagnostics-rank | 4,274,425 | `ca9d80c49e7c5fef98595cadbd938e1245d29d60bad9b12e6742ca1865cb4930` |
| 50220808270 | randomized-shakespeare | 311,976 | `dc1e4cceec3fd67b9f7c86884b64224d23d25c36e44f3cb4b38110857bfef183` |
| 50223895919 | cutoff-extra-extended | 1,294,905 | `4626efee8881e4a371f6926c9507cc1ce6164b4960c3985cceeee6559a8a051f` |
| 50223895919 | cutoff-extra-curvature | 1,281,325 | `a01c1ad91dd2ff90c162d6919bb43b677ad725d4c887be1c56caa7afd19a75d5` |
| 50223895919 | cutoff-extra-matched | 4,999,076 | `87a01c7d902984a7c11ebf6a313e723d59d975c0a4483260a5477906c5ef22ac` |
| 50223694298 | shakespeare-checkpoints | 197,842 | `2986ba2d9ed2c05dc0d61a9ad6c3b3b9792ee39ca633efd4e04f37f01acec680` |
| 50223694128 | modern-093-results-1 | 645,781 | `20dd12973752cfc83ac61ddadf5e6beafab90950dad568e391ccf78535ceb2c8` |

All artifacts listed above were non-expired when checked. Runs 50216426844, 50218775049, 50220744766, 50220808270 and 50223895919 concluded successfully. Run 50219674382 had one failed ancillary SGDM job. Its 21 scientific jobs and comparison job succeeded, and the dedicated replacement in run 50220744766 closed the missing-vector gap.

## Coverage checks

- Core trained spectra: 1,768, each with a unique canonical label.
- Added classifier spectra: 534.
- Combined trained observations: 2,302.
- Matrices with at least 20 resolved modes: 1,973.
- K/Q matrices: 524, with 524 pages in the companion atlas.
- Solver campaign: 28,440 solver records and 11,376 start records reconciled to the aggregate.
- Randomization snapshot: 2,103 matrices. Five entry permutations were stored for each available matrix.
- SGDM 1344 replacement: 26 spectra and 6,402 vectors with maximum relative L2 reconstruction error zero.
- Shakespeare checkpoint replay: 120 K/Q matrices, with all three estimators providing usable tests on 108.

Pending long paper simulations and bootstrap shards are tracked by their own workflows. They do not enter the completed counts above.
