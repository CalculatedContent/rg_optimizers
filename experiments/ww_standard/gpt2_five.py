"""Pinned endpoint comparison. No model-specific code, training or step selection."""
import hashlib, json, math, re, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer
import campaign as c
import measure

REPOS = [
    "zuu007/gpt2-from-scratch",
    "CuriosLM/gpt2-124m-fineweb-edu",
    "Anjaneyalu/gpt2-124m-fineweb-edu",
    "christianrss/chris-gpt-2-124m",
    "roger33303/gpt2-124m-fineweb-edu"
]
TEST = {
    "dataset": "Salesforce/wikitext",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "file": "wikitext-2-raw-v1/test-00000-of-00001.parquet",
    "column": "text"
}
OUT = Path("out")
OUT.mkdir(exist_ok=True)
TOK = "openai-community/gpt2"
TOKEN_SHA = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze():
    api = HfApi(token=False)
    rows = []
    for repo in REPOS:
        m = api.model_info(repo, revision="main", files_metadata=True)
        files = {s.rfilename: s for s in m.siblings}
        weight = files["model.safetensors"]
        assert re.fullmatch("[0-9a-f]{40}", m.sha)
        assert re.fullmatch("[0-9a-f]{64}", weight.lfs.sha256)
        rows.append(dict(family="GPT2-FineWeb-five", model=repo.split("/")[0],
                         repo=repo, sha=m.sha, lfs=weight.lfs.sha256, size=weight.size,
                         nominal_M="124", step="final", unit="release", architecture="gpt2",
                         bos="", context="256", tokenizer_present="tokenizer.json" in files))
        print("PIN", rows[-1])
    save(OUT/"inputs.json", dict(models=rows, ww=c.WW, dataset=TEST, tokenizer=TOK,
                                 tokenizer_sha=TOKEN_SHA))
    with tempfile.TemporaryDirectory() as d:
        p = hf_hub_download(TOK, "tokenizer.json", revision=TOKEN_SHA, local_dir=d, token=False)
        text = c.split_text(TEST, Path(d))
        ids = np.array(Tokenizer.from_file(p).encode(text, add_special_tokens=False).ids, dtype="<i8")
        starts = np.linspace(0, len(ids)-257, 64, dtype=int)
        x = np.stack([ids[i:i+257] for i in starts])
        assert np.diff(starts).min()>256 and x.max()<50257
        np.save(OUT/"windows.npy", x, allow_pickle=False)
        save(OUT/"windows.json", dict(target_sha=measure.h(x), labels_sha=measure.h(x[:,1:]),
             window_starts=starts.tolist(), tokenizer_file_sha256=digest(p),
             parquet_sha256=digest(Path(d)/TEST["file"]), token_stream_sha=measure.h(ids)))


def load_model(r, d):
    from transformers import GPT2LMHeadModel, GPT2Config
    from safetensors.torch import load_file
    def get(name):
        return hf_hub_download(r["repo"], name, revision=r["sha"], local_dir=d, token=False)
    conf = get("config.json")
    r["config"] = json.loads(Path(conf).read_text())
    r["config_sha256"] = digest(conf)
    assert r["config"]["model_type"] == "gpt2"
    cfg = GPT2Config.from_json_file(conf)
    assert (cfg.n_layer,cfg.n_head,cfg.n_embd)==(12,12,768)
    assert cfg.n_positions>=256 and cfg.vocab_size>=50257 and not cfg.add_cross_attention
    if r["tokenizer_present"]:
        p = get("tokenizer.json")
        r["tokenizer_sha256"] = digest(p)
        # Check the model's BPE against the canonical GPT2 input on the exact evaluation text.
        text = c.split_text(TEST, Path(d))
        ids = np.array(Tokenizer.from_file(p).encode(text,add_special_tokens=False).ids,dtype="<i8")
        assert measure.h(ids) == json.loads((OUT/"windows.json").read_text())["token_stream_sha"]
        r["tokenizer_check"] = "identical test stream"
    else:
        r["tokenizer_check"] = "canonical GPT2 only"
    p = get("model.safetensors")
    assert Path(p).stat().st_size==r["size"] and digest(p)==r["lfs"]
    r["verified_weight_sha256"] = r["lfs"]
    state = load_file(p, device="cpu")
    if cfg.tie_word_embeddings:
        a,b="transformer.wte.weight","lm_head.weight"
        if a not in state: state[a] = state[b]
        if b not in state: state[b] = state[a]
        assert torch.equal(state[a],state[b])
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(20261226)
    model = GPT2LMHeadModel(cfg).float()
    model.load_state_dict(state, strict=True)
    assert all(torch.equal(t, state[k].float()) for k,t in model.state_dict().items())
    r["params"] = sum(p.numel() for p in model.parameters())
    return model.eval()


@torch.inference_mode()
def score(model):
    x = np.load(OUT/"windows.npy",allow_pickle=False)
    win = json.loads((OUT/"windows.json").read_text())
    assert x.shape==(64,257) and win["labels_sha"]==measure.h(x[:,1:]) and win["target_sha"]==measure.h(x)
    torch.set_num_threads(3)
    full, common = [], []
    for a in torch.from_numpy(x):
        logits = model(input_ids=a[:-1][None,:],use_cache=False).logits[0].float()
        def nll(y):
            return float(torch.nn.functional.cross_entropy(y,a[1:],reduction="none").double().sum())
        full.append(nll(logits))
        common.append(full[-1] if logits.size(1)==50257 else nll(logits[:,:50257]))
    torch.set_num_threads(1)
    def checked(values):
        loss = math.fsum(values)/16384
        s = dict(win,loss=loss,ppl=math.exp(loss),nll=values,targets=16384)
        c.check_score(s,256)
        return s
    return checked(full), checked(common)


def run(i):
    r = json.loads((OUT/"inputs.json").read_text())["models"][i]
    assert r["repo"]==REPOS[i]
    folder = OUT/r["model"]
    folder.mkdir()
    with tempfile.TemporaryDirectory() as d:
        model = load_model(r,d)
        r["test"],r["common"] = score(model)
        print("TEST",r["model"],r["test"]["loss"],r["test"]["ppl"],r["test"]["labels_sha"])
        save(folder/"score.json",r)
        issues = []
        c.analyze_matrices(r,model,measure.projections,folder,issues)
        r["issues"] = issues
        df = pd.read_parquet(folder/"metrics.parquet")
        df.to_csv(folder/"matrices.csv",index=False)
        save(folder/"record.json",r)
        native = c.check_inventory(r,df)
        assert native in (50,51) and len(df)==2*(native+36)
        print("INVENTORY",native,len(df),issues)
        print(df.groupby(["ww_estimator","status"],dropna=False).size())


def report():
    rows, tables = [], []
    for p in sorted(OUT.glob("*/record.json")):
        r=json.loads(p.read_text())
        df=pd.read_parquet(p.parent/"metrics.parquet")
        c.check_inventory(r,df)
        c.check_score(r["test"],256)
        tables.append(df)
        for estimator, data in df.groupby("ww_estimator"):
            for group, mask in dict(native=data.ww_scope=="native",
                    projections=data.ww_role.isin(["Q","K","V","O","up","down"]),
                    KQ=data.ww_role.isin(["K","Q"]),K=data.ww_role=="K",Q=data.ww_role=="Q").items():
                s=data[mask]
                good=s[(s.status=="success") & np.isfinite(s.alpha) & (s.alpha>1)]
                w=good.gram_effective_rank
                res=dict(model=r["model"],sha=r["sha"],loss=r["test"]["loss"],ppl=r["test"]["ppl"],
                    common_ppl=r.get("common",{}).get("ppl",np.nan),estimator=estimator,group=group,
                    matrices=len(s),fits=len(good),alpha=good.alpha.mean(),
                    weighted=np.average(good.alpha,weights=w) if len(w) and np.isfinite(w).all() and (w>0).all() else np.nan)
                for key in ["num_traps","ERG_gap","ERG_gap_old","ERG_gap_new"]:
                    vals=pd.to_numeric(s.get(key,pd.Series(dtype=float)),errors="coerce")
                    vals=vals[np.isfinite(vals)]
                    res[key+"_coverage"]=len(vals)
                    if key=="num_traps":
                        res["traps"]=vals.sum(min_count=1)
                        res["matrices_with_traps"]=(vals>0).sum() if len(vals) else np.nan
                    elif key=="ERG_gap" and estimator=="MLE":
                        res["mle_original"]=vals.mean()
                    elif key!="ERG_gap" and estimator=="Slope-MP":
                        res[key]=vals.mean()
                rows.append(res)
    if tables:
        pd.concat(tables,ignore_index=True).to_csv(OUT/"all_matrices.csv",index=False)
        result=pd.DataFrame(rows)
        result.to_csv(OUT/"summary.csv",index=False)
        print(result.round(5).to_string(index=False))
    assert len(tables)==len(REPOS)
    for t in tables:
        assert {"ERG_gap_old","ERG_gap_new","num_traps"} <= set(t.columns)
        assert t.num_traps.notna().all() and t.groupby("ww_estimator").alpha.count().min()>0


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="freeze": freeze()
    elif cmd=="report": report()
    else: run(int(cmd))

