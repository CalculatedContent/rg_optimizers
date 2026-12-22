"""Post-hoc sensitivity checks on saved weights, without additional tuning."""
import json, os, sys, csv, subprocess
from pathlib import Path
import torch
import torch.nn.functional as F
import pandas as pd
from train import STEPS,CONFIG,sha
from model import GPT, GPTConfig
from spectra import measure

def prompts(rows,frame):
    def change(t):
        if frame=='original': return t
        if frame=='unseen':
            return t.replace('I will ','I swear to ').replace('I shall ','I swear to ').replace(' thee',' him')
        return t.replace('I swear to ','I '+frame+' ').replace(' him',' thee')
    return [change(r['text']) for r in rows]

@torch.no_grad()
def test(seed,arm):
    torch.set_num_threads(1)
    d=Path('out')/arm
    dest=Path('checks')/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(d/'metrics.csv').set_index('step')
    base=torch.load(f'inputs/{seed}.pt',map_location='cpu',weights_only=True)
    assert sha(Path(f'inputs/{seed}.pt'))==metrics.loc[0,'base_sha256']
    assert json.loads((d/'config.json').read_text())['commit']==os.environ['TRAIN_SHA']
    final=torch.load(d/'1024.pt',map_location='cpu',weights_only=True)
    assert sha(d/'1024.pt')==metrics.loc[1024,'sha256']
    if arm in ('guard','neutral'):
        data=json.loads(Path('out/dataset.json').read_text())
        tok={c:i for i,c in enumerate(sorted(set(Path('inputs/input.txt').read_text())))}
        m=GPT(GPTConfig(**CONFIG))
        m.eval()
        records=[]
        for step in (64,128,256,512,1024):
            assert sha(d/f'{step}.pt')==metrics.loc[step,'sha256']
            m.load_state_dict(torch.load(d/f'{step}.pt',map_location='cpu',weights_only=True))
            for part,frame in [('train','original'),('train','unseen'),('test','original'),('test','will'),('test','shall')]:
                rows=data[part]
                ts=prompts(rows,frame)
                assert len(set(ts))==len(rows) and max(map(len,ts))<=64
                x=torch.tensor([[tok[c] for c in t.ljust(64)] for t in ts])
                y=torch.tensor([int(r[arm]=='B') for r in rows])
                z=torch.cat([m(xx,xx)[0] for xx in x.split(32)])
                z=z[torch.arange(len(rows)),torch.tensor(list(map(len,ts)))-1][:,[tok['A'],tok['B']]]
                acc=(z.argmax(1)==y).float().mean().item()
                if frame=='original':
                    assert abs(acc-metrics.loc[step,part+'_acc'])<1e-8
                records.append(dict(seed=seed,arm=arm,step=step,split=part,frame=frame,accuracy=acc,
                    cross_entropy=F.cross_entropy(z,y).item(),n=len(rows)))
        pd.DataFrame(records).to_csv(dest/f'frames_{arm}.csv',index=False)
        print('FRAME_CHECKS',arm,records[-5:])
    # Repeat the final trap estimate with four additional independent entry permutations.
    rows=[]
    for i in range(1,5):
        results=measure(final,base,seed+i*10000,arm,1024)
        for row in results:
            row.update(seed=seed,repeat=i)
            rows.append({k:row[k] for k in ('seed','arm','role','block','kind','step','repeat','trap_seed','traps','trap_status','alpha_slope')})
    pd.DataFrame(rows).to_csv(dest/f'permutations_{arm}.csv',index=False)
    print('TRAP_CHECKS',seed,arm,len(rows))

if __name__=='__main__':
    seed=int(sys.argv[1])
    if len(sys.argv)>2: test(seed,sys.argv[2])
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(seed),arm]) for arm in ['guard','neutral','random','language','matched_lm']]
        assert [j.wait() for j in jobs]==[0]*len(jobs)
