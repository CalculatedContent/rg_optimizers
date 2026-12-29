"""Pinned torchvision VGG spectral replay; no ImageNet performance claims."""
import argparse,hashlib,sys
from pathlib import Path
import numpy as np
import torch
import torchvision
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import METHODS,evaluate,write,save_csv
from benchmark_diagnostics import haar_entropy_threshold
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def gram(w,block=1024):
    m,n=w.shape
    g=np.zeros((m,m),np.float64)
    for j in range(0,n,block):
        a=w[:,j:j+block].astype(np.float64)
        g+=a@a.T
    eig,u=np.linalg.eigh(g);eig=eig[::-1].copy();u=u[:,::-1].copy()
    if eig[-1]<-1e-8*eig[0]:raise ValueError("negative Gram eigenvalue")
    eig=np.maximum(eig,0)
    # The left/right vectors of the reduced SVD, not entropy of eigenvalues.
    p=u*u
    hl=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=0)/np.log(m)
    h=np.zeros(m);total=np.zeros(m)
    denom=np.sqrt(np.maximum(eig,eig[0]*1e-30))
    for j in range(0,n,block):
        a=w[:,j:j+block].astype(np.float64)
        v=(u.T@a)/denom[:,None]
        p=v*v
        total+=p.sum(axis=1)
        h-=np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)
    good=total>1e-12
    hr=np.full(m,np.nan)
    hr[good]=(h[good]/total[good]+np.log(total[good]))/np.log(n)
    if np.any(np.abs(total[good]-1)>1e-5):print("right vector norm deviations",float(np.max(np.abs(total[good]-1))),flush=True)
    return eig,dict(left=hl,right=hr,left_threshold=haar_entropy_threshold(m),right_threshold=haar_entropy_threshold(n))
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",choices=["vgg11","vgg13","vgg16","vgg19"],required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);a.out.mkdir(parents=True,exist_ok=True)
    weights=getattr(torchvision.models,a.model.upper()+"_Weights").IMAGENET1K_V1
    state=weights.get_state_dict(progress=True,check_hash=True)
    path=Path(torch.hub.get_dir())/"checkpoints"/weights.url.rsplit("/",1)[-1]
    meta=dict(panel="vgg",cohort=a.model,checkpoint="IMAGENET1K_V1",source_url=weights.url,checkpoint_sha256=digest(path),torch_version=torch.__version__,torchvision_version=torchvision.__version__)
    for j,key in enumerate(["classifier.0.weight","classifier.3.weight"],1):
        w=state[key].numpy();x,ent=gram(w)
        info=dict(meta,layer=f"FC{j}",m=min(w.shape),n=max(w.shape))
        np.save(a.out/f"FC{j}_spectrum.npy",x)
        for method in METHODS:write(a.out/"fits.jsonl",evaluate(x,w.shape,method,info,entropy=ent))
        print("finished",a.model,key,w.shape,flush=True)
    save_csv(a.out/"fits.jsonl")
if __name__=="__main__":main()
