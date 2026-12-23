"""Measure the 26 weight matrices of each saved 64-position Shakespeare LM.

W is the model at t. cum uses the original seed's step 0 as base_model.
one uses the state immediately before optimizer step t, even across log gaps.
"""
from functools import partial
import logging
from pathlib import Path
import sys

import numpy as np
import torch
import spectra as sp
import delta_guard as delta


def update_mle(model, reference):
    # As in intent_train.py, retain positive eigenvalues of tiny updates.
    watcher = sp.ww.WeightWatcher(model=model, base_model=reference, log_level=logging.ERROR)
    watcher.fit_powerlaw = partial(watcher.fit_powerlaw, thresh=0.0)
    table = watcher.analyze(model=model, base_model=reference, pl_package="ww",
                            traps=False, svd_method="accurate", min_evals=8,
                            plot=False, savefig=False)
    assert len(table) == len(model) and set(table["name"]) == {k[:-7] for k in model}
    return table.set_index("name").to_dict(orient="index")


def measure(seed, step, kind, state, base=None):
    current = sp.matrices(state)
    ref = sp.matrices(base) if base is not None else None
    assert len(current) == 26
    values, model, reference = {}, {}, {}
    for key, w in current.items():
        a = w if ref is None else w - ref[key]
        assert np.isfinite(a).all()
        values[key] = a
        if np.any(a):
            name = f"L{key[0]}_{key[1]}.weight"
            model[name] = w
            if ref is not None:
                reference[name] = ref[key]

    slope, mle = {}, {}
    trap_seed = 100000 + seed
    if model:
        np.random.seed(trap_seed)
        with sp._cached_kde(True):
            slope = (sp._analyze(model, "sharp_mp", True) if ref is None
                     else delta.analyze_update(model, reference, "sharp_mp", True))
        mle = (sp._analyze(model, "ww", False) if ref is None else update_mle(model, reference))

    for (block, role), a in values.items():
        name = f"L{block}_{role}"
        s, m = slope.get(name, {}), mle.get(name, {})
        ok_s, ok_m = sp._valid(s), sp._valid(m)
        count = s.get("num_traps")
        trap_ok = count is not None and np.isfinite(count) and count >= 0
        missing = "failed" if np.any(a) else "zero_matrix"
        yield dict(seed=seed, step=step, kind=kind, block=block, role=role,
                   alpha_slope=s["alpha"] if ok_s else "",
                   alpha_mle=m["alpha"] if ok_m else "",
                   traps=int(count) if trap_ok else "",
                   slope_status="success" if ok_s else missing,
                   mle_status="success" if ok_m else missing,
                   trap_status="success" if trap_ok else missing,
                   k_slope=s.get("num_pl_spikes", "") if ok_s else "",
                   k_mle=m.get("num_pl_spikes", "") if ok_m else "",
                   D_slope=s.get("D", ""), D_mle=m.get("D", ""),
                   xmin_slope=s.get("xmin", ""), xmin_mle=m.get("xmin", ""),
                   bound=s.get("sharp_mp_alpha_at_bound", ""),
                   converged=s.get("sharp_mp_converged", ""),
                   slope_warning=s.get("warning", ""), mle_warning=m.get("warning", ""),
                   rows=a.shape[0], columns=a.shape[1], frobenius=float(np.linalg.norm(a)),
                   reference_step={"W": "", "cum": 0, "one": step - 1}[kind],
                   trap_seed=trap_seed, ww_version=sp.ww.__version__, ww_commit=sp.WW_COMMIT)


def main(folder, index, shards):
    trace = torch.load(folder / "trace.pt", map_location="cpu", weights_only=True)
    seed, states, before = int(trace["seed"]), trace["states"], trace["before"]
    assert min(states) == 0 and set(before) == set(states) - {0}
    assert sp.ww.__version__ == "0.9.4"
    rows = []
    for step, current in sorted(states.items())[index::shards]:
        group = list(measure(seed, step, "W", current))
        if step:
            cumulative = list(measure(seed, step, "cum", current, states[0]))
            group.extend(cumulative)
            if step == 1:
                assert all(torch.equal(t, before[step][k]) for k, t in states[0].items())
                group.extend(dict(row, kind="one") for row in cumulative)
            else:
                group.extend(measure(seed, step, "one", current, before[step]))
        expected = 78 if step else 26
        assert len(group) == len({(r["kind"], r["block"], r["role"]) for r in group}) == expected
        rows.extend(group)
        delta.save(folder / f"spectra_{index}.csv", rows)
        print("WW", seed, step, "rows", len(group), "missing", {
            key: sum(r[key] == "" for r in group) for key in ("alpha_slope", "alpha_mle", "traps")
        }, flush=True)


if __name__ == "__main__":
    import csv
    from subprocess import Popen
    folder = Path(sys.argv[1])
    if len(sys.argv) > 2:
        main(folder, int(sys.argv[2]), int(sys.argv[3]))
    else:
        shards = 4
        jobs = [Popen([sys.executable, __file__, str(folder),str(i),str(shards)]) for i in range(shards)]
        status = [job.wait() for job in jobs]
        assert not any(status), status
        rows = []
        for i in range(shards):
            with (folder / f"spectra_{i}.csv").open() as f:
                rows.extend(csv.DictReader(f))
        with (folder / "history.csv").open() as f:
            expected = {r["step"] for r in csv.DictReader(f)}
        assert {r["step"] for r in rows} == expected
        assert len(rows) == 26+78*(len(expected)-1)
        delta.save(folder / "spectra.csv", sorted(rows, key=lambda r:int(r["step"])))
