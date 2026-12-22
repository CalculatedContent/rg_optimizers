"""Restore fixed augmented AdamW endpoints and validate predictions on both held-out sets."""
import gzip, hashlib, io, json, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import torch

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def main(dataset, seed):
    root = Path("experiments/adamw_modified")
    fashion = root/"2026-11-15_fashion_mnist_mlp_experiment02"
    mnist = root/"2026-11-16_mnist_adamw_augmented120"
    provenance = (mnist if dataset == "MNIST" else fashion/"verification")/"Data_Provenance.json"
    spec = json.loads(provenance.read_text())
    splitpath = fashion/"recovery/split.npz"
    assert digest(splitpath.read_bytes()) == spec["split_sha256"]
    split = np.load(splitpath)
    tr, va = split["train"], split["validation"]
    assert len(tr)==55000 and len(va)==5000
    assert np.array_equal(np.sort(np.r_[tr,va]),np.arange(60000))
    inputs = {}
    for f in spec["files"]:
        name = f["name"]
        path = Path(name)
        subprocess.run(["curl","-fsSL","--retry","4","--max-time","100","-o",name,f["download_url"]],check=True)
        raw = path.read_bytes()
        assert digest(raw)==f["sha256"]
        images = "images" in name
        a = np.frombuffer(gzip.decompress(raw), np.uint8, offset=16 if images else 8)
        inputs[("x" if images else "y")+name.split("-")[0]] = a.reshape(-1,784) if images else a
    zips = list(Path("download").rglob("*.zip"))
    assert len(zips)==1,zips
    with zipfile.ZipFile(zips[0]) as z:
        suffix = f"runs/augmented/seed_{seed}/epoch_0120.pt"
        keys = [p for p in z.namelist() if p.endswith(suffix)]
        if len(keys)!=1:
            print("Archive examples",z.namelist()[:8], [p for p in z.namelist() if p.endswith("0120.pt")])
            raise ValueError(keys)
        prefix = keys[0].rsplit("/",1)[0]+"/"
        raw = z.read(keys[0])
        state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
        s=state["spec"]
        assert s["arm"]=="adamw" and s["augmentation"] and s["seed"]==seed and state["epoch"]==120
        net = state["model"]
        h=hashlib.sha256()
        for key,v in net.items():
            h.update(key.encode())
            h.update(v.numpy().tobytes())
        assert h.hexdigest()==state["model_hash"]
        model = {k.replace(".","_"):v.numpy() for k,v in net.items()}
        proof = dict(seed=seed, dataset=dataset, spec=s, path=keys[0], model_sha256=h.hexdigest(),
                     checkpoint_sha256=digest(raw), split_sha256=spec["split_sha256"])
        for part,x,y in [("validation",inputs["xtrain"][va],inputs["ytrain"][va]),
                         ("test",inputs["xt10k"],inputs["yt10k"])]:
            saved = np.load(io.BytesIO(z.read(prefix+part+"_logits_0120.npz")))
            np.testing.assert_array_equal(saved["labels"], y)
            a = x.astype("float32")/255
            for i in (1,2,3):
                a = a @ model[f"fc{i}_weight"].T + model[f"fc{i}_bias"]
                if i<3:
                    a = np.maximum(a,0)
            err = float(abs(a-saved["logits"]).max())
            assert err<0.001,err
            np.testing.assert_array_equal(a.argmax(1), saved["logits"].argmax(1))
            proof[part]=dict(n=len(y), correct=int((a.argmax(1)==y).sum()), max_abs_delta=err)
        print(json.dumps(proof))
        out = Path("verified")
        out.mkdir(exist_ok=True)
        (out/"provenance.json").write_text(json.dumps(proof,indent=2))
        np.savez_compressed(out/"inputs.npz",**model,**inputs,train=tr,validation=va)

if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
