"""Merge complete one-matrix interventions and check both R12 controls."""
from pathlib import Path
import csv
import json
import math

import numpy as np


N = 228
WINDOWS = 64
TOKENS = 256
ORDER = [-1, -2, *range(N)]
# R12 FP32 references. Allow small differences across CPU implementations,
# including close logits that change the winning token.
CONTROL = {-1: (7328, 2.8744317023083568), -2: (1842, 7.194125341833569)}
MAX_CORRECT_DIFF = 8
MAX_NLL_DIFF = 0.0005


def check(test, message):
    if not test:
        raise ValueError(message)


def read_parts():
    truth = None
    data = {}
    for path in sorted(Path("parts").glob("part_*.npz")):
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z["windows"], np.arange(WINDOWS)), f"{path}: window IDs")
            ids, y, p, loss = (z[k] for k in ("arm", "truth", "pred", "nll"))
            check(ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids), f"{path}: IDs")
            check(y.shape == (WINDOWS, TOKENS), f"{path}: labels shape")
            check(p.shape == loss.shape == (len(ids), *y.shape), f"{path}: score shapes")
            for a in (y, p):
                check(a.dtype.kind in "iu" and a.min() >= 0 and a.max() < 248320,
                      f"{path}: invalid token")
            check(loss.dtype.kind == "f" and np.isfinite(loss).all() and loss.min() >= -1e-4,
                  f"{path}: invalid losses")
            if truth is None:
                truth = y
            check(np.array_equal(y, truth), f"{path}: different labels")
            for j, key in enumerate(ids.tolist()):
                check(key in ORDER and key not in data, f"{path}: bad or duplicate ID {key}")
                data[key] = p[j], loss[j]
    missing = set(ORDER) - data.keys()
    check(not missing, f"Missing arms {sorted(missing)}")
    pred, nll = (np.stack([data[key][col] for key in ORDER]) for col in (0, 1))
    return truth, pred, nll


def main():
    with open("Qwen35_2B_old_ERG_ranks.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == N == len({(r["block"], r["matrix"]) for r in rows}), "rank rows")
    check({int(r["block"]) for r in rows} == set(range(24)), "blocks")
    truth, pred, nll = read_parts()
    correct = (pred == truth).sum(axis=(1, 2))
    by_window = nll.mean(axis=2, dtype=np.float64)
    mean = by_window.mean(axis=1)
    for j in (0, 1):
        c0, l0 = CONTROL[ORDER[j]]
        check(abs(int(correct[j])-c0) <= MAX_CORRECT_DIFF and abs(mean[j]-l0) <= MAX_NLL_DIFF,
              f"Control {ORDER[j]} mismatch: {correct[j]} correct, mean NLL {mean[j]}")
    delta = by_window[2:] - by_window[0]
    winners = np.argsort(-delta.mean(axis=1), kind="stable")
    joint = by_window[1] - by_window[0]
    summed = delta.sum(axis=0)

    def metrics(j):
        return dict(correct=int(correct[j]), accuracy_pct=100*int(correct[j])/truth.size,
                    nll=float(mean[j]), ppl=math.exp(mean[j]))

    ranked = []
    for rank, m in enumerate(winners.tolist(), 1):
        r = rows[m]
        j = m+2
        ranked.append(dict(
            rank=rank, matrix_id=m, block=int(r["block"]), matrix=r["matrix"],
            original_rank=int(r["M"]), erg_rank=int(r["k"]), targets=truth.size,
            **metrics(j), delta_nll=float(delta[m].mean()),
            ppl_ratio=math.exp(delta[m].mean()),
            delta_accuracy_pp=100*(int(correct[j])-int(correct[0]))/truth.size,
            prediction_changes=int((pred[j] != pred[0]).sum()),
            windows_higher_loss=int((delta[m] > 0).sum())))

    # Use the same window resamples for each comparison, preserving pairing.
    boot = np.random.default_rng(1340).integers(0, WINDOWS, (10000, WINDOWS))

    def paired(v):
        ci = np.quantile(v[boot].mean(axis=1), [0.025, 0.975])
        return dict(delta_nll=float(v.mean()), ci95_delta_nll=ci.tolist(),
                    ci95_ppl_ratio=np.exp(ci).tolist(), windows_positive=int((v > 0).sum()))

    a, b = delta[winners[:2]]
    summary = dict(
        matrices=N, blocks=24, windows=WINDOWS, targets=truth.size,
        dense=metrics(0), joint=metrics(1), top10=ranked[:10],
        largest_accuracy_loss=min(ranked, key=lambda r:r["delta_accuracy_pp"]),
        joint_delta_nll=float(joint.mean()), sum_individual_delta_nll=float(summed.mean()),
        nonadditive_delta_nll=float((joint-summed).mean()),
        windows_joint_above_sum=int((joint > summed).sum()),
        intervals="Descriptive paired bootstrap of 64 windows, 10000 draws, seed 1340. "
                  "The same sample ranked the matrices. No selection adjustment.",
        first_minus_dense=paired(a), second_minus_dense=paired(b),
        first_minus_second=paired(a-b))
    text = json.dumps(summary, indent=2, allow_nan=False)
    out = Path("complete")
    out.mkdir(exist_ok=True)
    with (out/"ranked.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ranked[0]))
        writer.writeheader()
        writer.writerows(ranked)
    np.savez_compressed(out/"scores.npz", arm=ORDER, truth=truth,
                        windows=np.arange(WINDOWS), pred=pred, nll=nll)
    (out/"summary.json").write_text(text+"\n")
    print(json.dumps(summary, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
