"""Run the merged CPU estimator. Save both grid and final fit even on a rejected solve."""
from functools import lru_cache

import numpy as np
from weightwatcher import WW_silverstein as ss

# Keep repeated shapes in memory between checkpoints. The cached function
# still builds each CDF with the unmodified float64 solver in PR 413.
ss._ad_bank = lru_cache(maxsize=16)(ss._ad_bank.__wrapped__)


def fit_ad(x, shape):
    try:
        row = ss.fit_silverstein(x, shape, backend="cpu", init="full_ad")
    except ss.NoValidStarts as exc:
        record(exc.diagnostics, x, shape)
        raise
    record(row, x, shape)
    assert row['objective'] == 'cdf' and row['n_valid_starts'] == 1
    return row


def record(row, x, shape):
    assert row["init_source"] == "full_ad" and row["n_starts"] == 1
    assert row["grid_candidates"] == 13300
    assert row["grid_null_model"] in ("mp", "two_atom")
    assert np.isfinite([row["grid_ad"], row["grid_null_ad"]]).all()
    a, f, r = (row[k + "_center"] for k in ("alpha", "fraction", "onset_ratio"))
    assert row["init_raw"] == a
    # Recheck all 25 scale scores for this shape. Also recovers the true
    # pre-clipping scale when the optimizer clips the grid winner.
    y = np.sort(np.asarray(x, dtype=np.float64))
    bank = ss._ad_bank(len(y) / max(shape))
    _, _, _, _, median, z, cdf = next(e for e in bank if e[1:4] == (a, f, r))
    scales = np.median(y) / median * ss._AD_SCALES
    u = np.interp(y / scales[:, None], z, cdf, left=0., right=1.)
    scores = ss._full_ad(u)
    idx = int(np.argmin(scores))
    assert np.isclose(scores[idx], row['grid_ad'], rtol=1e-10, atol=1e-13)
    assert row['init_clipped'] or np.isclose(scales[idx], row['scale_center'], rtol=1e-12, atol=0)
    row.update(grid_scale=float(scales[idx]), grid_onset=float(scales[idx] * r),
               grid_k=round(len(y)*f), grid_preferred=row['grid_ad'] < row['grid_null_ad'])
