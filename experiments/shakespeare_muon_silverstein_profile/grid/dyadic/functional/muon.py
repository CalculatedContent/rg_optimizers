"""Focused full-validation, full-test ablation of Muon control K1."""
import csv,sys
from pathlib import Path
from weights import corpus,HERE
from plan import groups,lookup,fetch_state
from perturb import *
if __name__=='__main__':
    key,= [k for k in groups() if k[0]=='Muon-control' and k[2]==547250]
    row,= [r for r in groups()[key] if r['label']=='K1']
    st,_=fetch_state(key)
    obj=Intervention(st,row,lookup())
    data=corpus()
    data['train_panel']=sampled(data.pop('train'),128,934230)
    ranks=list(map(int,sys.argv[1:])) or [128,1,3,11,122,32,64,96,127,8,80,16]
    file=HERE/('K1_subset.csv' if sys.argv[1:] else 'K1.csv')
    base=scores(st,data)
    with file.open('w') as f:
        for j,k in enumerate(ranks):
            alt,out=obj.change(k)
            out.update(compare(alt,data,base) if k!=128 else {**base,**{n+'_base':v for n,v in base.items() if not n.endswith('_targets')},**{n+'_delta':0 for n in base if not n.endswith('_targets')},**{n+'_pct':0 for n in base if n.endswith('_ppl')}})
            if j==0:
                writer=csv.DictWriter(f,fieldnames=list(out));writer.writeheader()
            writer.writerow(out);f.flush()
            print(k,out['validation_ppl'],out['test_ppl'],out['test_ppl_pct'],flush=True)
