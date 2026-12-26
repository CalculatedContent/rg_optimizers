"""Compare merged WW 0.9.5 dual fits with independent fits and frozen WW 0.9.4 data."""
import hashlib, json, os, random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
import weightwatcher as ww

out = Path("results")
out.mkdir(exist_ok=True)
sha = "3190c70fdde0b895a1a2f7a2f5e6f452b0b7f596"
repo = "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints"
digest = "7b792aee936a20b6f3a310a6cd16820169f46a77334a99c33389281de03c961f"
assert ww.__version__ == "0.9.5", ww.__version__
torch.set_num_threads(1)
old = pd.read_csv("baseline/experiments/ww_context/results/records/SmolLM2-135M-intermediate-checkpoints-480000/metrics.csv", float_precision="round_trip")
assert len(old) == 420 and old.run_sha.eq(sha).all() and old.status.eq("success").all()
old = old.set_index(["block","role","estimator"], verify_integrity=True)
p = hf_hub_download(repo, "model.safetensors", revision=sha)
with open(p,"rb") as stream:
    assert hashlib.file_digest(stream,"sha256").hexdigest() == digest
print("Verified", repo, sha, digest)
methods = {"MLE": ("ww","ww_mle_"), "Slope-MP": ("sharp_mp","slp_mp_")}
fields = ["alpha","D","xmin","xmax","sigma","num_pl_spikes","alpha_weighted","log_alpha_norm"]
rows, comparisons, errors = [], [], []
calls = 0

def run(w, package, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    layer = torch.nn.Linear(w.size(1),w.size(0),bias=False,device="meta")
    layer.weight = torch.nn.Parameter(w.clone(),requires_grad=False)
    watcher = ww.WeightWatcher(model=torch.nn.Sequential(layer))
    with patch.object(watcher,"combined_eigenvalues",wraps=watcher.combined_eigenvalues) as counter:
        df = watcher.analyze(pl_package=package, all_prefixes=True, fix_fingers=False,
                             svd_method="accurate", plot=False, savefig=False,
                             max_evals=100000, max_N=100000)
    assert len(df)==1 and df.columns.is_unique
    return df, counter.call_count

with safe_open(p, framework="pt", device="cpu") as weights:
    for block, role in old.index.droplevel(2).unique():
        module = "self_attn" if role in ("Q","K","V","O") else "mlp"
        key = f"model.layers.{block}.{module}.{role.lower()}_proj.weight"
        w = weights.get_tensor(key).double().contiguous()
        seed = int(old.loc[(block,role,"MLE"),"ww_seed"])
        dual, n = run(w, ["ww","sharp_mp"], seed)
        calls += n
        if n != 1:
            errors.append([key,"spectrum count",n])
        rows.append(dual.assign(block=block,role=role))
        columns = set()
        for label,(pkg,prefix) in methods.items():
            single, _ = run(w, pkg, seed)
            columns.update(single.columns)
            try:
                pd.testing.assert_frame_equal(dual[single.columns], single, check_dtype=False,
                                              check_exact=False, rtol=1e-10, atol=1e-12)
            except (AssertionError,KeyError) as exc:
                errors.append([key,label,str(exc)[:400]])
            ref = old.loc[(block,role,label)]
            rec = dict(block=block,role=role,estimator=label,status=dual[prefix+"status"].iat[0])
            for field in fields:
                name = prefix+field
                x,y,z = dual[name].iat[0], single[name].iat[0], ref[field]
                rec.update({field:x,"single_"+field:y,"saved_"+field:z})
            comparisons.append(rec)
        if columns != set(dual.columns):
            errors.append([key,"unexpected columns",sorted(set(dual.columns)^columns)])
        if len(rows)%21 == 0:
            print("Matrices checked",len(rows),"dual errors",len(errors))
            pd.DataFrame(comparisons).to_csv(out/"comparison.csv",index=False)

pd.concat(rows,ignore_index=True).to_csv(out/"dual.csv",index=False)
tab = pd.DataFrame(comparisons)
tab.to_csv(out/"comparison.csv",index=False)
summary = dict(repo=repo,revision=sha,weight_sha256=digest,ww=ww.__version__,
               matrices=len(rows),dual_spectrum_calls=calls,errors=errors,results={})
ok = not errors and len(rows)==210 and tab.status.eq("success").all()
for label,g in tab.groupby("estimator"):
    for source,tol,atol in [("single",1e-10,1e-12),("saved",1e-7,1e-10)]:
        x = g[fields].to_numpy(float)
        y = g[[source+"_"+k for k in fields]].to_numpy(float)
        match = np.isclose(x,y,rtol=tol,atol=atol) & np.isfinite(x)
        if label == "Slope-MP":
            j = fields.index("sigma")
            match[:,j] |= np.isnan(x[:,j]) & np.isnan(y[:,j])
        summary["results"][label+" vs "+source] = dict(
            matched=int(match.all(axis=1).sum()),total=len(g),
            max_abs_delta=dict(zip(fields,[float(v) if np.isfinite(v) else None for v in np.abs(x-y).max(axis=0)])),
            mismatches=dict(zip(fields,(~match).sum(axis=0).tolist())))
        ok = ok and bool(match.all())
report = json.dumps(summary,indent=2)
(out/"summary.json").write_text(report)
print(report[:4000])
with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as stream:
    print("### SmolLM2-135M step 480000\n\n    "+report[:16000].replace("\n","\n    "),file=stream)
assert ok, "See comparison.csv and summary.json"
