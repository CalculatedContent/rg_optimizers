# GoLLeM v5 archived WeightWatcher measurements

[Source models](https://huggingface.co/SlayerLab/gollem-v5-ckpts/tree/963440ce6ab4ada7e95da4c1faa28ebb00c082d4) · [Original workflow](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51533667054) · [Measurement code](https://github.com/CalculatedContent/rg_optimizers/tree/56c4d2f792314d6dd6807a0c704776a989e155af/experiments/ww_ladder) · [WeightWatcher 0.9.4](https://github.com/CalculatedContent/WeightWatcher/tree/8fcfe6d1b358b790921ea4e2d8050686bf1963d6)

## Scope

The workflow measured 167 unique checkpoint files in 34 source folders. Nineteen folders have multiple saves, including nine with at least five. The 64M and 128M final runs each have 38 checkpoints from step 20,000 through 760,000. Other folders include probes, resumed runs, variants and single snapshots. Folder names identify the source group and do not establish independent replication. The earlier five 16M pilot files are included once.

**No held-out perplexity was measured by this workflow.** The K/Q table leaves that field empty. Align future evaluations by source revision, checkpoint path and SHA-256. Avoid using step or a score from another experiment as a substitute.

## Files

- `gollem_checkpoints.csv` gives source hashes, paths, steps, dimensions, artifact IDs and digests of the observed spectra. All 167 source file hashes and all 167 stored-spectra digests are distinct.
- `gollem_projection_fits.csv.gz` contains 39,414 estimator rows. There are 12,423 stored matrices and 7,284 derived views of fused QKV matrices. Each has separate MLE and Slope-MP records. Keep `view == "stored"` to use each native weight once. If analyzing the split attention matrices, exclude the corresponding fused weights to avoid double counting. Position, embedding and output matrices may also appear in the stored set. Non-block matrices use block −1.
- `gollem_kq.csv.gz` contains 9,712 K/Q estimator rows, with 4,856 valid MLE fits and 4,837 valid Slope-MP fits. The workflow takes equal contiguous row slices of QKV in Q, K, V order. All fused matrices satisfy the 3d × d shape check. The UID is the source checkpoint SHA-256. The seed label is a placeholder for the default analysis grouping, not a recovered training seed.
- `native/` contains seven gzip CSV shards with every native per-matrix metrics field and the checkpoint index. Concatenate in `native_manifest.csv` order. Check byte sizes and SHA-256 values using that manifest. These are scalar measurements. The source workflow archives also contain per-mode vectors, diagnostics and spectral arrays.
- Effective rank uses exp(H) with H the entropy of the positive eigenvalues of the observed Gram matrix normalized by their sum. Keep `fit_ok` or `valid` when selecting estimates. Invalid fit rows remain available for auditing.
- `source.json` is the exact upstream work list. Indices 247 through 413 are GoLLeM. Indices 0 through 246 are separate gated NSTS files with metadata only. `sources.json` records the 107 downloaded GoLLeM archives, all verified by size and SHA-256 before ingestion.

## Reading the archive

```python
from pathlib import Path
import hashlib
import pandas as pd

manifest = pd.read_csv("native_manifest.csv")
tables = []
for part in manifest.itertuples():
    assert hashlib.sha256(Path(part.path).read_bytes()).hexdigest() == part.sha256
    tables.append(pd.read_csv(part.path, float_precision="round_trip"))
metrics = pd.concat(tables, ignore_index=True)
assert len(metrics) == 39414
checkpoints = pd.read_csv("gollem_checkpoints.csv")
joined = metrics.merge(checkpoints, on=["index", "run", "step"], validate="many_to_one")
```

To reconstruct from original workflow ZIPs while artifacts are retained, use Python 3.10+, NumPy and pandas. Run `python ingest.py --fetch` with GitHub CLI read access, or place the ZIPs under `raw/<first-index>.zip` locally and run `python ingest.py`. Then run `python compact.py` and `python shard.py`. The saved tables above can be read directly after artifact expiration.
