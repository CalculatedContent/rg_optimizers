"""Checkpointed, open-ended seed 1340 continuation of the existing two arms."""
import argparse
import json
import math
import os
import shutil
import time
import zipfile
from pathlib import Path
from unittest.mock import patch
import extend as old

run, parent, ROOT = old.run, old.parent, old.ROOT
SEED = 1340
# Only the stopping horizon changes; the original warmup, cosine end and floor stay fixed.
SCHEDULE = dict(old.SCHEDULE, max_steps=10_000_000)

def read(p):
    return json.loads(p.read_text())

def write(p, obj):
    run.base.write_json(p, obj)

def load(p):
    return run.torch.load(p, map_location="cpu", weights_only=False)

def validate(folder, arm, origin):
    prov = read(folder / "provenance.json")
    source_result = read(origin / "result.json")
    execution = read(origin / "execution.json")
    assert (prov["arm"], prov["seed"]) == (arm, SEED)
    assert prov["schedule"] == old.SCHEDULE
    assert prov["continuation_source_sha256"] == run.base.sha(Path(old.__file__))
    assert prov["initial_weights_sha256"] == execution["initial_weights_sha256"]
    assert prov["parent_result_sha256"] == run.base.sha(origin / "result.json")
    assert prov["parent_checkpoint_sha256"] == read(origin / "checkpoint_hashes.json")["checkpoint_20000.pt"]
    for name, expected in prov["parent_sources"].items():
        assert run.base.sha(old.PARENT / name) == expected
    snap = load(folder / "last.pt")
    assert snap["identity"] == dict(arm=arm, seed=SEED, design_sha256=run.base.sha(folder / "provenance.json"))
    p = snap["progress"]
    assert p["step"] >= 20000 and p["step"] % 250 == 0
    assert p["history"][:41] == source_result["history"]
    old.verify_history(p["history"], p["step"] // 500 * 500)
    for row in p["history"]:
        assert row["validation"]["evaluated_targets"] == 55769
        assert row["test"]["evaluated_targets"] == 55769
    assert all(k in snap for k in ("optimizer", "rng", "model"))
    return snap, prov

def point(row):
    pairs = []
    for m in row["alpha"]["matrices"]:
        f = m["fits"][0] if m["fits"] else {}
        a,d,k,n = [f.get(key) for key in ("alpha","D","num_pl_spikes","num_evals")]
        if (f.get("status") == "success" and isinstance(a,(int,float)) and math.isfinite(a)
            and a > 0 and isinstance(d,(int,float)) and 0 <= d <= 1
            and type(k) is int and type(n) is int and 0 < k <= n):
            assert n == min(m["shape"])
            pairs.append((a,k/n,d))
    def avg(conf):
        if len(pairs) != 18:
            return None
        w = [p[1]/(p[2]+0.02) if conf else p[1] for p in pairs]
        return math.fsum(p[0]*v for p,v in zip(pairs,w))/math.fsum(w)
    return dict(step=row["step"], **{s+"_ppl":row[s]["perplexity"] for s in ("train","validation","test")},
                alpha_plain=avg(False), alpha_confidence=avg(True), valid_fits=len(pairs))

def spectra(state, names):
    out = {}
    for name in names:
        ev = run.torch.linalg.svdvals(state[name].detach().cpu().double()).square()
        assert len(ev) == 128
        probs = ev/ev.sum()
        positive = probs[probs>0]
        out[name] = dict(top13_share=float(probs[:13].sum()), effective_rank=float((-positive*positive.log()).sum().exp()),
                         participation_rank=float(1/probs.square().sum()), eigenvalues=ev.tolist())
    return out

def main(arm, mode):
    parent.frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    folder = ROOT / "runs" / arm / f"seed_{SEED}"
    origin = old.PARENT / "runs" / arm / f"seed_{SEED}"
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "train":
        choices = []
        for candidate in (folder, Path(os.environ["RUNNER_TEMP"])/"previous", Path(os.environ["RUNNER_TEMP"])/"old40"):
            if (candidate/"last.pt").is_file():
                s, _ = validate(candidate, arm, origin)
                choices.append((s["progress"]["step"], candidate))
            elif candidate != folder and (candidate/"provenance.json").is_file():
                raise ValueError(f"Incomplete candidate checkpoint: {candidate}")
        if choices:
            _, best = max(choices, key=lambda p:p[0])
            if best != folder:
                shutil.copytree(best,folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns("*.tmp","*.lock","result.json"))
        else:
            old.seed_from_parent(folder, arm, SEED)
        snap, prov = validate(folder,arm,origin)
        start = snap["progress"]["step"]
        # An old 100k result must never short-circuit a new continuation.
        (folder/"result.json").unlink(missing_ok=True)
        write(folder/"segment_start.json",dict(step=start,training_seconds=snap["progress"]["training_seconds"],
             start_wall=time.time(),source_run=os.getenv("GITHUB_RUN_ID"),schedule=SCHEDULE))
        print(f"VERIFIED RESUME {arm} seed {SEED} step {start}",flush=True)
        del snap
        radii = prov["initial_projection_norms"]
        data = run.base.load_data(parent.SOURCE/"data/input.txt")
        def examine(model,data,step):
            row = parent.EXAMINE(model,data,step)
            row["train"] = run.base.full_eval(model,data["train"])
            row["test"] = run.base.full_eval(model,data["test"])
            norms = {n:run.torch.linalg.vector_norm(p.detach()).item() for n,p in model.named_parameters() if n in radii}
            row["projection_frobenius_norms"] = norms
            row["max_relative_norm_error"] = max(abs(norms[n]/r-1) for n,r in radii.items())
            assert row["max_relative_norm_error"] < 1e-5
            return row
        with patch.object(run,"setup",parent.setup),patch.object(run,"examine",examine):
            run.trial(ROOT/"runs",data,arm,SEED,SCHEDULE,min(SCHEDULE["max_steps"],start+100000),
                      run.base.sha(folder/"provenance.json"))
    else:
        snap, prov = validate(folder,arm,origin)
        p = snap["progress"]
        start = read(folder/"segment_start.json")
        rows = [point(row) for row in p["history"]]
        best = min(rows[1:],key=lambda x:x["validation_ppl"])
        duration = time.time()-start["start_wall"]
        new = p["step"]-start["step"]
        train_seconds = p["training_seconds"]-start["training_seconds"]
        names = sorted(prov["initial_projection_norms"])
        with zipfile.ZipFile(origin/"checkpoints.zip") as z:
            tmp=folder/"origin20.pt.tmp"
            try:
                with z.open("checkpoint_20000.pt") as src,tmp.open("wb") as dst:
                    shutil.copyfileobj(src,dst)
                assert run.base.sha(tmp)==prov["parent_checkpoint_sha256"]
                initial=spectra(load(tmp)["model"],names)
            finally:
                tmp.unlink(missing_ok=True)
        current=spectra(snap["model"],names)
        write(folder/"spectra_endpoints.json",dict(parent_step=20000,parent=initial,actual_step=p["step"],current=current))
        write(folder/"history.json",p["history"])
        write(folder/"trajectory.json",rows)
        write(folder/"summary.json",dict(arm=arm,seed=SEED,actual_step=p["step"],last_evaluated=rows[-1],
             validation_selected=best,at_20000=rows[40],observed_test_min=min(rows[1:],key=lambda x:x["test_ppl"]),
             initial_weights_sha256=prov["initial_weights_sha256"],checkpoint_sha256=run.base.sha(folder/"last.pt"),
             n_measurements=len(rows),n_matrix_records=18*len(rows),new_steps=new,segment_start=start["step"],
             wall_seconds=duration,training_seconds=train_seconds,steps_per_wall_second=new/duration,
             total_training_seconds=p["training_seconds"],schedule=SCHEDULE,
             spectral_means={k:{metric:sum(v[metric] for v in ss.values())/len(ss) for metric in
                            ("top13_share","effective_rank","participation_rank")} for k,ss in
                            (("20000",initial),("current",current))}))
        print((folder/"summary.json").read_text(),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("kronh","muonh"))
    p.add_argument("mode",choices=("train","summarize"))
    a=p.parse_args()
    main(a.arm,a.mode)
