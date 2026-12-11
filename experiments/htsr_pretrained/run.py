import sys,json,os
from pathlib import Path
import numpy as np
import torch
import torchvision.models as models
import weightwatcher as ww
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"power_law_fit"))
import grid
name=sys.argv[1]
out=Path("results");out.mkdir(exist_ok=True)
weights=getattr(models,{"vgg11":"VGG11_Weights","vgg13":"VGG13_Weights","vgg16":"VGG16_Weights","vgg19":"VGG19_Weights"}[name]).IMAGENET1K_V1
model=getattr(models,name)(weights=weights).eval()
rows=[]
for i,layer in enumerate(m for m in model.classifier if isinstance(m,torch.nn.Linear)):
    w=layer.weight.detach().numpy().astype(np.float64)
    m,n=sorted(w.shape)
    # Exact Gram eigenspectrum; no randomized approximation.
    gram=w@w.T if w.shape[0]<=w.shape[1] else w.T@w
    lam=np.maximum(np.linalg.eigvalsh(gram)[::-1],0)
    np.save(out/f"fc{i+1}.npy",lam)
    del gram,w
    native=ww.WeightWatcher(model=layer).analyze()
    native.to_csv(out/f"fc{i+1}_ww.csv",index=False)
    x=lam[1:]
    f=grid.fit(x,(m-1,n),("sharp","effective","free","survival_slope"))
    null=grid.fit(x,(m-1,n),("mp","effective","free","survival_slope"))
    if f is None: raise RuntimeError("missing fit")
    k=1+f["posterior_k"]
    g=f["tail_onset"]*np.exp(1/(f["alpha"]-1))
    pos=lam[lam>lam[0]*1e-12]
    def gap(scale):
        t=np.cumsum(np.log(pos/scale))
        j=np.flatnonzero((t[:-1]>=0)&(t[1:]<0))
        return int(j[0]+2-k) if len(j) else None
    ids=np.r_[0,np.asarray(f["posterior_indices"],dtype=int)+1]
    energy=float(lam[ids].sum()/lam.sum())
    rows.append(dict(layer=i+1,shape=list(layer.weight.shape),fit=f,null_score=null["score"],gap_new=gap(g),gap_fixed=gap(lam.mean()),retained_rank=k,retained_energy=energy,relative_frobenius_error=float(np.sqrt(max(0,1-energy)))))
    (out/"summary.json").write_text(json.dumps(rows,indent=2))
    print(name,i+1,rows[-1],flush=True)
