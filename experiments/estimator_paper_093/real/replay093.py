"""Replay frozen weight experiments, preserving all estimator attempts.

Underlying loaders, sweeps, validation criteria, entropy and exact mode interventions
are the original ones from rg_optimizers 1dacda9272ea. No estimator fallback.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import weightwatcher
from weightwatcher import WW_silverstein as ss, WW_sharp_mp as mp

ROOT = Path("experiments").resolve()
CPU = ROOT / "estimator_paper_cpu"
LOC = ROOT / "estimator_paper_localization"
MOTION = ROOT / "estimator_paper_followup/muon"
sys.path[:0] = list(map(str, (CPU, CPU/"conference", LOC, MOTION)))
import run
import diagnostics
import replay as original
from run import write
import audit as muon
import setol_export

assert weightwatcher.__version__ == "0.9.3"
METHODS = ("MLE_KS10", "Slope_MP", "Silverstein")
ALL = ("WW_original",) + METHODS


def evaluate(x, shape, method, meta, truth=None, entropy=None, true_g=None, omit=0):
    """Original projected/SVD metrics, retaining the first stage and chosen start."""
    assert method in ALL and omit == 0
    y = np.sort(np.asarray(x, dtype=np.float64))[::-1].copy()
    base = dict(meta, method=method, omit_top=omit,
                spectrum_sha256=hashlib.sha256(y.astype("<f8").tobytes()).hexdigest())
    tic = time.monotonic()
    try:
        if method == "Silverstein":
            r = ss.fit_silverstein(y, shape, backend="cpu")
            k = r["k"]
            fit = {k0: v for k0, v in r.items() if k0 not in ("cdf", "cdf_x")}
            fit.update(target="population", ids=list(range(k)), onset=r["population_onset"],
                       native_ks=r["cdf_ks"], full_ks=r["cdf_ks"])
            assert r["init_source"] == "sharp_mp" and not r["alpha_at_bound"]
        else:
            fit = run.fit(method, y, shape)
        row = run.metrics(y, shape, fit, truth, entropy, true_g)
        ids = sorted(row["ids"])
        row["is_prefix"] = ids == list(range(len(ids)))
        rest = np.delete(y, ids) if ids else y
        if len(rest) >= 2 and np.mean(rest)>0:
            fcdf, _ = mp.mp_values(rest, min(shape)/max(shape), float(np.mean(rest)))
            row["residual_mp_ks_common"] = run.cdf_ks(fcdf)
        if method == "Slope_MP":
            edge = row["bulk_mean"] * (1 + np.sqrt(row["q"]))**2
            bound = max(row["onset"], edge)
            count = int((y >= bound).sum())
            row.update(mp_edge=edge, test_threshold=bound, k_test=count)
        else:
            count = row["k"]
            row.update(test_threshold=row.get("empirical_cutoff", row["onset"]), k_test=count)
        row["ks_test"] = mp.selected_tail_ks(y[:count], row["alpha"])
        if count > 1 and y[count - 1] > 0:
            disp = np.log(y[:count] / y[count - 1])
            row["sample_min_test"] = y[count - 1]
            row["logsurvival_rmse_test"] = np.sqrt(np.mean((
                np.log((np.arange(count)+.5)/count) + (row["alpha"]-1)*disp)**2))
        if method == "Slope_MP":
            row["edge_hill_alpha"] = (1 + count/np.log(y[:count]/bound).sum()
                                      if count >= 10 else None)
    except ss.NoValidStarts as e:
        detail = dict(e.diagnostics)
        row = dict(detail, status="bound" if detail.get("alpha_at_bound") else "unresolved", error=str(e))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        row = dict(status="unresolved", error=repr(e))
    return dict(base, seconds=time.monotonic()-tic, **row)


def evaluate_local(method, x, shape, meta, entropy=None):
    return evaluate(x, shape, method, meta, entropy=entropy)


# Keep the campaign routes and all SVD policies. No numerical solver is patched.
run.evaluate = evaluate
diagnostics.compare = evaluate_local
setol_export.functional.evaluate = evaluate


def smoke():
    diagnostics.selftest()
    out = Path("results/test")
    rng = np.random.default_rng(123)
    w = rng.normal(size=(32, 64))
    w[:12] *= np.geomspace(12, 2, 12)[:,None]
    diagnostics.METHODS = ALL
    diagnostics.analyze(w, dict(cohort="smoke",checkpoint="smoke",layer="matrix"), out,
                        lambda new: {"reconstruction":float(np.linalg.norm(new-w))})
    rows = {r["method"]: r for r in original.read_jsonl(out / "fits.jsonl")}
    print({k: (r["status"],r.get("alpha"),r.get("error")) for k,r in rows.items()})
    assert set(rows) == set(ALL)
    assert all(r["status"] == "ok" for r in rows.values())
    assert np.isclose(rows["Silverstein"]["init_raw"], rows["Slope_MP"]["alpha"])
    assert rows["Silverstein"]["objective"]=="cdf"
    assert rows["MLE_KS10"]["erg_new_gap"] == 1
    assert (out / "vectors.jsonl").is_file() and (out / "interventions.jsonl").is_file()


def snapshot(item):
    import torch
    torch.set_num_threads(1)
    p, arm, ppl = item
    step = int(p.stem.split("_")[-1])
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    state = torch.load(p, map_location="cpu", weights_only=True)
    rows = []
    for name, a in state.items():
        if a.ndim != 2 or name == "lm_head.weight":
            continue
        depth, kind = muon.role(name)
        parts = list(zip("QKV", a.chunk(3, dim=0))) if kind == "QKV" else []
        for k, w in [(kind, a)] + parts:
            x = np.linalg.svd(w.double().numpy(), compute_uv=False) ** 2
            meta = dict(step=step, layer=name, kind=k, sha256=sha, M=len(x), arm=arm,
                        depth=depth, validation_ppl=ppl)
            for method in METHODS:
                r = evaluate(x, tuple(w.shape), method, meta)
                rows.append(r)
    assert len(rows) == 30 * len(METHODS)
    return rows


def trajectory(root, arm, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/"diagnostics.jsonl").exists()
    info = original.read(root/"status.json")
    design = original.read(root/"design.json")
    assert design["config"] == info["config"] == arm and design["seed"] == 1340
    obs = [original.read(p) for p in sorted((root/"observations").glob("step_*.json"))]
    ppls = {r["step"]:r["validation"]["perplexity"] for r in obs}
    assert min(ppls, key=ppls.get) == info["best_step"]
    files = sorted((root/"weights").glob("step_*.pt"))
    assert len(files)>1 and max(ppls)==info["last_observation_step"]
    tasks = [(f, arm, ppls[int(f.stem.split("_")[-1])]) for f in files]
    thin = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(snapshot, tasks):
            print(arm, group[0]["step"], "fits",len(group),flush=True)
            for r in group:
                write(out/"diagnostics.jsonl", r)
                v = dict(r, D=r.get("shared_conditional_tail_ks"))
                small = muon.record(r["step"], r["validation_ppl"], r["layer"], r["kind"], r["method"], v)
                for key in ("k_test","ks_test","test_threshold","onset","init_raw","alpha_init","tail_ks","n_valid_starts"):
                    small[key] = r.get(key)
                thin.append(small)
    d = pd.DataFrame(thin)
    assert len(d) == 90*len(files) and not d.duplicated(["step","method","kind","depth"]).any()
    ok = (d.status.eq("ok") & np.isfinite(d.alpha) & np.isfinite(d.D) & d.D.ge(0) &
          d.M.gt(0) & d.k.gt(0) & d.k.le(d.M))
    d["valid"] = ok
    d["tail"] = (d.k / d.M).where(ok, 0.)
    d["confidence"] = (d["tail"] / (d.D + .02)).where(ok, 0.)
    d["short_tail"] = d.k < 10
    d["flagged"] = ~ok | d.short_tail | d.at_bound | (d.alpha <= 1)
    d["arm"] = arm
    d.to_csv(out/"layers.csv", index=False)
    sums = muon.summarize(d)
    sums["arm"] = arm
    sums.to_csv(out/"trajectories.csv", index=False)
    print(d.groupby(["method", "status"]).size().to_string())
    assert set(d.loc[ok,"method"]) == set(METHODS)
    (out/"summary.json").write_text(json.dumps(dict(source_run=48003391297, config=arm,
        seed=1340, steps_analyzed=len(files), best_step=info["best_step"],
        best_ppl=min(ppls.values()), fits=len(d), valid=int(ok.sum())), indent=2))
    muon.plot(sums, arm, out, info["best_step"])


if __name__=="__main__":
    mode = sys.argv.pop(1)
    if mode == "local":
        if "vgg" in sys.argv or "setol" in sys.argv:
            diagnostics.METHODS = ALL
        original.main()
        if "vgg" in sys.argv:
            out = Path(sys.argv[sys.argv.index("--out")+1])
            spectra = {"FC1":[],"FC2":[]}
            with (out/"vectors.jsonl").open() as f:
                for line in f:
                    row=json.loads(line)
                    if row["side"]=="u":
                        spectra[row["layer"]].append(row["eigenvalue"])
            for tag, values in spectra.items():
                ref = np.sort(np.load(original.unique(Path("inputs"),tag.lower()+".npy")))[::-1]
                np.testing.assert_allclose(values,ref,rtol=1e-6,atol=1e-8)
                write(out/"spectrum_check.jsonl",dict(layer=tag,source=48898139319,
                    max_abs_error=float(np.max(np.abs(np.asarray(values)-ref)))))

    elif mode == "rank":
        setol_export.main()
    elif mode == "shake-sweep":
        import shakespeare
        shakespeare.main()
    elif mode == "trajectory":
        trajectory(Path("inputs"),sys.argv[1],Path("results/trajectory"),int(sys.argv[2]))
    elif mode == "smoke":
        smoke()
    else:
        raise ValueError(mode)
