"""Screen one training run for repeated raw layer exponents above six."""
import argparse
import csv
import gzip
import math
from pathlib import Path


def choose_column(fields, names, required=True):
    """Prefer explicit raw-fit names when a table has more than one estimate."""
    for name in names:
        if name in fields:
            return name
    if required:
        raise ValueError(f"missing column (expected one of {', '.join(names)})")


def read_run(path, seed=None, arm=None, start=None, end=None):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    panels = {}
    run_identity = None
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError("duplicate column names")
        step_col = choose_column(fields, ["step"])
        layer_col = choose_column(fields, ["layer", "matrix", "name"])
        alpha_col = choose_column(fields, ["raw_alpha", "fit_alpha", "alpha"])
        arm_col = choose_column(fields, ["arm", "optimizer"], required=arm is not None)
        seed_col = choose_column(fields, ["seed"], required=seed is not None)
        identity_cols = [c for c in ("arm", "optimizer", "seed", "run_id", "run") if c in fields]

        for row in reader:
            if seed is not None and row[seed_col].strip() != seed:
                continue
            if arm is not None and row[arm_col].strip() != arm:
                continue
            step = int(row[step_col])
            if (start is not None and step < start) or (end is not None and step > end):
                continue
            identity = {key: row[key].strip() for key in identity_cols}
            if not all(identity.values()):
                raise ValueError(f"row {reader.line_num} has a blank run identifier")
            if run_identity is None:
                run_identity = identity
            if identity != run_identity:
                raise ValueError("more than one run in the window; select --seed/--arm or supply one run")
            layer = row[layer_col].strip()
            alpha = float(row[alpha_col])
            if not layer or not math.isfinite(alpha):
                raise ValueError(f"row {reader.line_num} needs a matrix name and finite raw alpha")
            panel = panels.setdefault(step, {})
            if layer in panel:
                raise ValueError(f"duplicate matrix {layer!r} at step {step}")
            panel[layer] = alpha
    return panels, run_identity


def count_steps(panels, start=None, end=None, stride=None):
    steps = sorted(panels)
    if len(steps) < 2:
        raise ValueError("the selected run needs at least two distinct checkpoints")
    if stride is not None:
        if (start is not None and steps[0] != start) or (end is not None and steps[-1] != end):
            raise ValueError("a specified window endpoint is missing from the requested grid")
        for left, right in zip(steps, steps[1:]):
            if right - left != stride:
                raise ValueError(f"expected step {left + stride} after {left}, observed {right}")
    names = panels[steps[0]].keys()
    counts = {}
    for step in steps:
        panel = panels[step]
        if panel.keys() != names:
            missing = sorted(names - panel.keys())
            extra = sorted(panel.keys() - names)
            raise ValueError(f"matrix panel changed at step {step}: missing={missing}, extra={extra}")
        counts[step] = sum(alpha > 6 for alpha in panel.values())
    return counts, len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="long-format CSV or CSV.gz containing raw layer fits")
    parser.add_argument("--seed", help="exact seed value")
    parser.add_argument("--arm", help="exact arm or optimizer value")
    parser.add_argument("--start", type=int, help="first included training step")
    parser.add_argument("--end", type=int, help="last included training step")
    parser.add_argument("--stride", type=int, help="require this spacing and any specified endpoints")
    parser.add_argument("--output", type=Path, help="write one CSV row per observed checkpoint")
    args = parser.parse_args()
    if args.start is not None and args.end is not None and args.start > args.end:
        parser.error("--start must not exceed --end")
    if args.stride is not None and args.stride <= 0:
        parser.error("--stride must be positive")
    if args.output and args.output.resolve() == args.table.resolve():
        parser.error("choose a separate output file")
    try:
        panels, identity = read_run(args.table, args.seed, args.arm, args.start, args.end)
        counts, n_layers = count_steps(panels, args.start, args.end, args.stride)
        if args.output:
            with args.output.open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target, lineterminator="\n")
                writer.writerow(["step", "n_matrices", "n_raw_alpha_gt6", "at_least_two"])
                for step, n_high in counts.items():
                    writer.writerow([step, n_layers, n_high, int(n_high >= 2)])
    except (OSError, csv.Error, ValueError, AttributeError, TypeError) as exc:
        parser.exit(2, f"Cannot screen run: {exc}\n")
    total = len(counts)
    qualifying = sum(n_high >= 2 for n_high in counts.values())
    decision = "inspect_for_clipping" if 2 * qualifying > total else "keep_raw_by_default"
    if identity:
        print(", ".join(f"{key}={value}" for key, value in identity.items()))
    print(f"{n_layers} matrices per checkpoint, steps {min(counts)} to {max(counts)}.")
    print(f"At least two matrices with raw alpha > 6: {qualifying}/{total} checkpoints ({qualifying / total:.1%}).")
    print(decision)


if __name__ == "__main__":
    main()
