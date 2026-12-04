"""Summarize original five-seed SGDM checkpoint data and the resumed training."""
import csv
import json
import math
import statistics
from pathlib import Path

SEEDS = set(range(1340, 1345))
METRICS = ("test_perplexity", "validation_perplexity", "alpha_k_over_M")
T_95_DF4 = 2.7764451051977987
START, BOUNDARY, CADENCE = 20000, 100000, 500
ARCHIVE = Path(__file__).with_name("original_20k_100k.csv")


def load(paths, start, end):
    data = {}
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (int(row["seed"]), int(row["step"]))
                if key in data:
                    raise ValueError(f"Duplicate seed/step {key}")
                values = tuple(float(row[name]) for name in METRICS)
                if not all(math.isfinite(v) and v > 0 for v in values) or min(values[:2]) < 1:
                    raise ValueError(f"Invalid perplexity or alpha at {key}")
                if path != ARCHIVE:
                    if any(int(row[f"{name}_evaluated_targets"]) != 55769 for name in ("test", "validation")):
                        raise ValueError(f"Unexpected held-out prediction count at {key}")
                data[key] = values
    expected = {(seed, step) for seed in SEEDS for step in range(start, end + 1, CADENCE)}
    if set(data) != expected:
        raise ValueError(f"Incomplete seed grid between {start} and {end}")
    return data


def apply_interval(row, name, observations):
    row[name] = statistics.mean(observations)
    row[f"{name}_ci95_half"] = T_95_DF4 * statistics.stdev(observations) / math.sqrt(len(SEEDS))


def make_plot(rows, dest):
    """SVG rendered directly from the mean and pointwise seed interval."""
    x_left, x_right, y_top, y_bottom = 80, 900, 83, 353
    metric = "test_perplexity"
    data_min = min(r[metric] - r[f"{metric}_ci95_half"] for r in rows)
    data_max = max(r[metric] + r[f"{metric}_ci95_half"] for r in rows)
    rough = (data_max - data_min) / 5
    unit = 10 ** math.floor(math.log10(max(rough, 1e-6)))
    interval = next(m * unit for m in (1, 2, 2.5, 5, 10) if m * unit >= rough)
    low, high = math.floor(data_min / interval), math.ceil(data_max / interval)
    x = lambda step: x_left + (x_right-x_left) * (step-START) / (rows[-1]["step"]-START)
    y = lambda value: y_bottom - (y_bottom-y_top) * (value/interval-low) / (high-low)
    def curve(sign):
        return [(x(r["step"]), y(r[metric] + sign*r[f"{metric}_ci95_half"])) for r in rows]
    def points(coords):
        return " ".join(f"{a:.2f},{b:.2f}" for a,b in coords)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="454" viewBox="0 0 960 454">',
           '<title>Shakespeare SGDM test perplexity by training update</title>',
           '<desc>Mean and pointwise 95 percent Student t intervals across five seeds.</desc>',
           '<rect width="960" height="454" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#253c4a">',
           '<text x="80" y="32" font-size="25" font-weight="600">Shakespeare SGDM test perplexity</text>',
           '<text x="80" y="59" font-size="15">Five original seeds, continued from their 100,000-update checkpoints</text>']
    for tick in range(low, high + 1):
        yp = y(tick * interval)
        svg.extend([f'<line x1="{x_left}" x2="{x_right}" y1="{yp:.2f}" y2="{yp:.2f}" stroke="#dee5e8"/>',
                    f'<text x="{x_left-10}" y="{yp+5:.2f}" text-anchor="end" font-size="13">{tick*interval:g}</text>'])
    svg.extend([f'<polygon points="{points(curve(1) + curve(-1)[::-1])}" fill="#c4e3e2"/>',
                f'<polyline points="{points(curve(0))}" fill="none" stroke="#166c70" stroke-width="2.5" stroke-linejoin="round"/>',
                f'<line x1="{x(BOUNDARY):.2f}" x2="{x(BOUNDARY):.2f}" y1="{y_top}" y2="{y_bottom}" stroke="#677a80" stroke-dasharray="5 4"/>'])
    for tick in sorted({*range(START,rows[-1]["step"]+1,20000), rows[-1]["step"]}):
        svg.append(f'<text x="{x(tick):.2f}" y="{y_bottom+21}" text-anchor="middle" font-size="13">{tick/1000:g}k</text>')
    svg.extend(['<text x="490" y="404" text-anchor="middle" font-size="15">Training updates</text>',
                '<text transform="translate(24 218) rotate(-90)" text-anchor="middle" font-size="15">Test perplexity</text>',
                '<text x="80" y="438" font-size="13">Shading shows pointwise 95% t intervals across seeds. The dashed line marks the restart.</text>',
                '</g></svg>'])
    dest.write_text("\n".join(svg) + "\n")


def build(dest, target):
    data = load([ARCHIVE], START, BOUNDARY)
    continuation = load([dest / f"seed_{s}" / "metrics.csv" for s in sorted(SEEDS)], BOUNDARY, target)
    for seed in SEEDS:
        key = seed, BOUNDARY
        # The resumed run carries the historical record for its starting point.
        if not all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10) for a,b in zip(data[key], continuation[key])):
            raise ValueError(f"Boundary mismatch in seed {seed}")
        del continuation[key]
    data.update(continuation)
    rows = []
    for step in range(START, target+1, CADENCE):
        row = {"step": step, "n_seeds":len(SEEDS)}
        for i, name in enumerate(METRICS):
            apply_interval(row, name, [data[s,step][i] for s in sorted(SEEDS)])
        rows.append(row)
    old = [r for r in rows if r["step"] <= BOUNDARY]
    new = [r for r in rows if r["step"] > BOUNDARY]
    endpoint = rows[-1]
    method = "Arithmetic mean over five seeds at each step; pointwise two-sided 95% Student t interval, df=4, half-width=t(0.975,4)*sample_SD/sqrt(5)."
    delta = {}
    for i,name in enumerate(METRICS):
        apply_interval(delta, name, [data[s,target][i]-data[s,BOUNDARY][i] for s in sorted(SEEDS)])
    summary = {"seeds":sorted(SEEDS), "first_step":START, "last_step":target, "count_steps":len(rows),
               "interval_method":method, "early_archive_commit":"c9c527a272440658eda89c83e15ac9747f9bbc24",
               "minimum_test":min(rows,key=lambda r:r["test_perplexity"]),
               "minimum_test_through_100k":min(old,key=lambda r:r["test_perplexity"]),
               "minimum_test_after_100k":min(new,key=lambda r:r["test_perplexity"]),
               "minimum_validation":min(rows,key=lambda r:r["validation_perplexity"]),
               "checkpoint_100k":old[-1], "endpoint":endpoint, "paired_endpoint_minus_100k":delta}
    out = dest / "analysis"
    out.mkdir(exist_ok=True)
    with (out / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    make_plot(rows, out / "sgdm_test_perplexity.svg")
