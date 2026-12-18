"""Fresh validation on the exact registered rank grids, 80 Shakespeare Q/K matrices."""
from pathlib import Path
import argparse, sys, json
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
cpu = HERE.parents[1] / 'estimator_paper_cpu'
sys.path[:0]=[str(cpu),str(cpu/'conference')]
import shakespeare as sh
from run import evaluate, write
from corpus import ensure_corpus

def run(a):
    torch.set_num_threads(2)
    src=a.source/'short_test_adamw_graft/experiments/2026-11-24_five_seeds'
    sys.path.insert(0,str(src/'frozen_source/short_test'))
    import common as base
    data=base.load_data(ensure_corpus(src))
    model,state,expected,digest=sh.load(a,base,20000)
    model.eval()
    b,pred=sh.full(model,base,data,'validation')
    assert abs(b['nll']-expected)<1e-5
    grid=json.loads((HERE/'ranks.json').read_text())[digest]
    assert len(grid)==8
    seen=set()
    params=dict(model.named_parameters())
    a.out.mkdir(parents=True,exist_ok=True)
    for name,w in sh.weights(state):
        if not name.endswith(('.Q','.K')):continue
        assert name not in seen
        seen.add(name)
        u,s,v=np.linalg.svd(w.astype(float),full_matrices=False)
        x=s*s
        info=dict(optimizer=a.optimizer,seed=a.seed,checkpoint_sha256=digest,step=20000,layer=name)
        root,role=name.rsplit('.',1)
        param=params[root]
        saved=param.detach().clone()
        ranks=grid[name]
        assert ranks==sorted(set(ranks)) and set(range(0,len(s)+1,8))<=set(ranks)
        assert ranks[0]==0 and ranks[-1]==len(s)==128
        choices={}
        for method in ('MLE_KS10','WW_original','Slope_MP'):
            r=evaluate(x,w.shape,method,info)
            write(a.out/'fits.jsonl',r)
            assert r['status']=='ok' and r['ids']==list(range(r['k']))
            choices[method+'_start']=int(r['k'])
            choices[method+'_geometric']=int(r['erg_new_rank'])
            choices['arithmetic']=int(r['erg_old_rank'])
        # Any solver change remains visible in coverage. Never modify the
        # registered reference set based on predictions or validation loss.
        rows={}
        try:
            with torch.no_grad():
                for k in sorted(set(ranks)|set(choices.values())):
                    test=((u[:,:k]*s[:k])@v[:k]).astype(w.dtype)
                    param.chunk(3,dim=0)['QKV'.index(role)].copy_(torch.from_numpy(test))
                    z,_=sh.full(model,base,data,'validation',pred)
                    row=dict(info,rank=k,registered=k in ranks,passes=sh.passes(z,b),
                             nll_delta=z['nll']-b['nll'],accuracy_delta=z['accuracy']-b['accuracy'],
                             energy=float(x[:k].sum()/x.sum()),**z)
                    rows[k]=row
                    write(a.out/'ranks.jsonl',row)
        finally:
            with torch.no_grad():param.copy_(saved)
        assert abs(rows[len(s)]['nll_delta'])<2e-5 and rows[len(s)]['agreement']>=.9999
        passing=[k for k in ranks if rows[k]['passes']]
        failed=[k for k in ranks if not rows[k]['passes']]
        stable=min(k for k in passing if k>max(failed,default=-1))
        for method,k in choices.items():
            write(a.out/'paired.jsonl',dict(info,method=method,rank=k,passes=rows[k]['passes'],
                registered=k in ranks,first=min(passing),persistent=stable))
        print(name,len(ranks),len(rows),'first',min(passing),'persistent',stable,flush=True)
    assert seen==set(grid)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--source',type=Path,default=Path('frozen'))
    p.add_argument('--optimizer',choices=['sgdm','adamw'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,default=Path('results'))
    run(p.parse_args())
