"""Native WW and independent PyTorch check of aggregate and prediction recovery."""
from pathlib import Path
import gzip, json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import weightwatcher as ww
import replay
from weightwatcher_msd import analyze_esd

torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)
output=Path('verified')
output.mkdir(exist_ok=True)
X,Y,Xte,Yte=replay.load()
rows=[];func=[]
def inspect(w,clipped=False):
    d,k=w.shape
    model=nn.Sequential(nn.Linear(k,d,bias=False))
    with torch.no_grad():model[0].weight.copy_(w)
    t=ww.WeightWatcher(model=model).analyze(min_evals=50,ERG=True,fix_fingers='clip_xmax' if clipped else False,plot=False)
    assert len(t)==1
    a=t.iloc[0]
    sv=torch.linalg.svdvals(w.double()).numpy()**2
    e,_=analyze_esd(sv,max(w.shape),min(w.shape))
    return {**{key:a[key] for key in ['alpha','xmin','num_pl_spikes','num_ERG_spikes','ERG_gap','detX_val','detX_val_unrescaled']},**e}
for src in sorted(Path('download').glob('setol-LR-*/LR_*/seed_*/final.npz')):
    d=np.load(src)
    tag=dict(task='mnist',seed=int(d['seed']),lr=float(d['lr']),epoch=int(d['epoch']))
    val=torch.from_numpy(d['val'])
    tr=torch.from_numpy(np.setdiff1d(np.arange(len(Y)),d['val']))
    data=dict(train=(X[tr],Y[tr]),validation=(X[val],Y[val]),test=(Xte,Yte))
    net=replay.build()
    net.load_state_dict({k:torch.from_numpy(d[k]) for k in net.state_dict()})
    net.eval()
    pair=[];sv=[]
    for layer,lin in enumerate((net[0],net[2]),1):
        W=lin.weight.detach()
        p=inspect(W)
        pair.append(p)
        rows.append(dict(**tag,layer='FC'+str(layer),**p))
        sv.append(torch.linalg.svd(W.double(),full_matrices=False))
    with torch.no_grad():
        for key,(x,y) in data.items():
            logits=net(x)
            base_pred=logits.argmax(1);ref=F.cross_entropy(logits.double(),y).item()
            for method,k in [('WW','num_pl_spikes'),('ERG','num_ERG_spikes')]:
                r=[int(z[k]) for z in pair]
                t=x
                for j,(u,s,v) in enumerate(sv):
                    w=((u[:,:r[j]]*s[:r[j]])@v[:r[j]]).float()
                    t=F.relu(F.linear(t,w,net[j*2].bias))
                out=net[4](t)
                guess=out.argmax(1)
                func.append(dict(**tag,case=method,split=key,r1=r[0],r2=r[1],baseline_correct=int((base_pred==y).sum()),
                      correct=int((guess==y).sum()),changed=int((base_pred!=guess).sum()),ce=F.cross_entropy(out.double(),y).item(),baseline_ce=ref))
    print(tag,[(row['alpha'],row['num_pl_spikes'],row['num_ERG_spikes']) for row in pair],flush=True)
    pd.DataFrame(rows).to_csv(output/'native.csv',index=False)
    pd.DataFrame(func).to_csv(output/'torch_metrics.csv',index=False)
assert len(func)==180,len(func)
for src in sorted(Path('download/sgdm-five').glob('seed_*/final.npz')):
    d=np.load(src)
    tag=dict(task='shakespeare',seed=int(src.parent.name.split('_')[1]),lr=None,epoch=20000)
    for j in range(4):
        prefix=f'transformer.h.{j}.'
        q,k,v=np.split(d[prefix+'attn.c_attn.weight'],3)
        for layer,W in [('Q',q),('K',k),('V',v),('O',d[prefix+'attn.c_proj.weight']),('in',d[prefix+'mlp.c_fc.weight']),('out',d[prefix+'mlp.c_proj.weight'])]:
            p=inspect(torch.from_numpy(W),True)
            rows.append(dict(**tag,layer=layer+str(j),**p))
    print(tag,flush=True)
    pd.DataFrame(rows).to_csv(output/'native.csv',index=False)
assert len(rows)==180,len(rows)
print('Complete: 60 MLP hidden layers, 120 Shakespeare projections, 180 joint MNIST truncation scores.')

