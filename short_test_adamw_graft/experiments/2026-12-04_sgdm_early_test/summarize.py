"""Join seed-matched SGDM alpha and test perplexity within each run."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

EXP = Path(__file__).resolve().parent
ORIGINAL = EXP.parent / "2026-11-28_sgdm_100k" / "analysis"
SEEDS = list(range(1340, 1345))
T95 = 2.7764451051977987
EARLY = "early_replay"
LATE = "original_continuation"


def read_csv(path):
    with path.open(newline="") as src:
        yield from csv.DictReader(src)


def write_csv(path, rows):
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def early_measurements():
    rows, audits = [], []
    for seed in SEEDS:
        folder = EXP / "runs" / f"seed_{seed}"
        audit = json.loads((folder / "audit.json").read_text())
        records = list(read_csv(folder / "metrics.csv"))
        assert int(audit["seed"]) == seed
        assert isinstance(audit["exact_archive_replay"], bool)
        assert [int(r["step"]) for r in records] == list(range(0, 20001, 500))
        for r in records:
            assert int(r["seed"]) == seed and int(r["test_targets"]) == 55769
            assert math.isclose(math.log(float(r["test_ppl"])), float(r["test_loss"]))
            rows.append(dict(window=EARLY, seed=seed, step=int(r["step"]),
                             alpha=float(r["alpha_k_over_M"]), test_ppl=float(r["test_ppl"])))
        audits.append(audit)
    return rows, audits


def original_measurements():
    layers = defaultdict(dict)
    for r in read_csv(ORIGINAL / "per_matrix.csv"):
        key = (int(r["seed"]), int(r["step"]))
        if key[1] < 20000:
            continue
        assert r["matrix"] not in layers[key] and r["fit_status"] == "success"
        w = float(r["fit_num_pl_spikes"]) / float(r["fit_M"])
        assert 0 < w <= 1
        layers[key][r["matrix"]] = (w, w * float(r["fit_alpha"]))
    rows = []
    for r in read_csv(ORIGINAL / "per_seed.csv"):
        seed, step = int(r["seed"]), int(r["step"])
        if step < 20000:
            continue
        layer = layers[(seed, step)]
        assert len(layer) == 18 and int(r["test_evaluated_targets"]) == 55769
        weights, products = zip(*layer.values())
        rows.append(dict(window=LATE, seed=seed, step=step,
                         alpha=math.fsum(products) / math.fsum(weights),
                         test_ppl=float(r["test_perplexity"])))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["window"], r["step"]].append(r)
    expected = {(EARLY, s) for s in range(0, 20001, 500)} | {(LATE, s) for s in range(20000, 100001, 500)}
    assert set(groups) == expected
    result = []
    for (window, step), group in sorted(groups.items()):
        assert sorted(r["seed"] for r in group) == SEEDS
        record = dict(window=window, step=step, n_seeds=len(group))
        for key in ("alpha", "test_ppl"):
            values = [r[key] for r in group]
            assert all(math.isfinite(x) and x > 0 for x in values)
            record[key] = mean(values)
            record[key + "_ci95_half"] = T95 * stdev(values) / math.sqrt(len(values))
        result.append(record)
    return result


def plot(summary, audits, dest):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.2))
    fig.subplots_adjust(left=.075, right=.978, bottom=.235, top=.725, wspace=.265)
    ink = "#183448"
    fig.text(.075, .925, "Shakespeare · SGDM", fontsize=21, weight="semibold", color=ink)
    fig.text(.075, .853, "Test perplexity versus the k/M-weighted mean layer exponent",
             fontsize=12, color="#455c69")
    cmap = plt.get_cmap("viridis")
    for ax, window, title in zip(axes, (EARLY, LATE), ("500–20,000 updates · replay", "20,000–100,000 updates · archive")):
        data = [r for r in summary if r["window"] == window and r["step"]]
        steps = [r["step"] for r in data]
        points = [(r["alpha"], r["test_ppl"]) for r in data]
        norm = Normalize(min(steps), max(steps))
        colors = [cmap(norm(s)) for s in steps]
        ax.add_collection(LineCollection(list(zip(points[:-1], points[1:])),
                                        colors=colors[:-1], linewidths=1.1, alpha=.82))
        ax.scatter(*zip(*points), c=colors, s=15, zorder=3, linewidths=.2, edgecolors="white")
        best = min(data, key=lambda r: r["test_ppl"])
        stride = 4 if window == EARLY else 20
        for i, r in enumerate(data):
            if i % stride and i != len(data)-1 and r is not best:
                continue
            ax.errorbar(r["alpha"], r["test_ppl"], xerr=r["alpha_ci95_half"],
                        yerr=r["test_ppl_ci95_half"], fmt="none", capsize=2,
                        color=colors[i], alpha=.65, linewidth=.9)
        ax.scatter(best["alpha"], best["test_ppl"], marker="D", s=43, color=ink,
                   edgecolors="white", linewidths=.7, zorder=4)
        ax.annotate(f'{best["step"]/1000:g}k', (best["alpha"], best["test_ppl"]),
                    xytext=(5, 8), textcoords="offset points", fontsize=9, color=ink)
        ax.axvline(2, linestyle="--", color="#8b989d", linewidth=.8)
        ax.grid(axis="y", alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, loc="left", fontsize=12, color=ink, pad=8)
        ax.set_xlabel("Weighted mean layer α")
        ax.set_ylabel("Test perplexity")
        ax.margins(x=.09, y=.12)
    exact = sum(a["exact_archive_replay"] for a in audits)
    fig.text(.075, .114, "Each point averages five seeds. Bars show pointwise 95% t intervals. Diamonds mark each window’s minimum.",
             fontsize=9, color="#455c69")
    fig.text(.075, .064, f"Purple to yellow follows training time within each panel. {exact}/5 early replays met the archived-state checks.",
             fontsize=9, color="#455c69")
    fig.savefig(dest, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    out = EXP / "analysis"
    out.mkdir(exist_ok=True)
    early, audits = early_measurements()
    rows = early + original_measurements()
    summary = summarize(rows)
    write_csv(out / "sgdm_per_seed.csv", rows)
    write_csv(out / "sgdm_alpha_vs_test_perplexity.csv", summary)
    outcome = {"exact_archive_replay_seeds": [a["seed"] for a in audits if a["exact_archive_replay"]],
               "measured_points_per_seed": {"early_including_step_zero": 41, "late_including_20k": 161},
               "minima": {w: min((r for r in summary if r["window"] == w), key=lambda r: r["test_ppl"])
                          for w in (EARLY, LATE)}}
    (out / "summary.json").write_text(json.dumps(outcome, indent=2) + "\n")
    plot(summary, audits, out / "sgdm_alpha_vs_test_perplexity.png")


if __name__ == "__main__":
    main()
