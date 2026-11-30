"""Compare a clipped layer estimate with untreated nearby fits from the same run."""
import argparse
import math
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, help="CSV or CSV.gz of raw layer fits")
    parser.add_argument("--arm")
    parser.add_argument("--seed")
    parser.add_argument("--layer", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--candidate-alpha", type=float, required=True)
    parser.add_argument("--candidate-k", type=int, required=True, help="Clipped fitted tail count")
    parser.add_argument("--window", type=int, default=2000, help="Updates to look back (default: 2000)")
    parser.add_argument("--look-ahead", action="store_true", help="Retrospectively include the same span after the target")
    args = parser.parse_args()
    if args.window <= 0 or args.candidate_k <= 0 or not math.isfinite(args.candidate_alpha):
        parser.error("a positive window, a positive tail count and a finite exponent are required")
    raw = pd.read_csv(args.history)
    for canonical, aliases in {"arm":["optimizer"], "layer":["matrix"], "alpha":["raw_alpha","fit_alpha"],
                               "k":["raw_k","fit_num_pl_spikes"]}.items():
        if canonical not in raw:
            for col in aliases:
                if col in raw:
                    raw = raw.rename(columns={col:canonical})
                    break
    for col, value in (("arm", args.arm), ("seed", args.seed)):
        if value is not None:
            if col not in raw:
                parser.error(f"missing {col} column")
            raw = raw.loc[raw[col].astype(str).eq(value)]
    if not {"layer","step","alpha","k"}.issubset(raw):
        parser.error("expected one raw alpha and fitted tail count per layer and step")
    for col in ("arm","seed","run","run_id"):
        if col in raw and raw[col].nunique(dropna=False) != 1:
            parser.error("select exactly one training run")
    layer = raw.loc[raw.layer.eq(args.layer), ["step","alpha","k"]].sort_values("step")
    if layer.step.duplicated().any() or not layer.step.eq(args.step).any():
        parser.error("expected a unique target fit and one observation per checkpoint")
    upper = args.step + args.window if args.look_ahead else args.step
    nearby = layer.loc[layer.step.between(args.step-args.window, upper) & layer.step.ne(args.step)].copy()
    if nearby.empty:
        parser.error("no other checkpoints in the requested window")
    nearby["agrees"] = ((nearby.alpha-args.candidate_alpha).abs().le(0.25)
                        & nearby.k.between(args.candidate_k/1.25, args.candidate_k*1.25))
    print(nearby.to_string(index=False))
    for name, mask in (("Earlier",nearby.step.lt(args.step)),("Later",nearby.step.gt(args.step))):
        if mask.any():
            print(f"{name} raw checkpoints matching the candidate: {nearby.loc[mask,'agrees'].sum()}/{mask.sum()}")


if __name__ == "__main__":
    main()
