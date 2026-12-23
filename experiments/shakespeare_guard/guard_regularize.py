"""Controlled guard fine-tunes. Select checkpoints by validation alone."""
import sys, json, math, random, functools, logging
from pathlib import Path
import numpy as np
import guard_scaling as g
from guard_scaling import torch, m, seed, F, tr, nested, train_text, original
import delta_guard as delta
import spectra as sp

arm = sys.argv[2]
assert arm in ('baseline','lower_lr','decay','dropout','pairs')
peak = 2.4e-5 if arm=='lower_lr' else 2.4e-4
wd = .1 if arm=='decay' else .01
drop = .1 if arm=='dropout' else 0.
dest=Path('regularized')
dest.mkdir(exist_ok=True)
tag=f'{arm}_{seed}'
torch.set_num_threads(2)
for module in m.modules():
    if isinstance(module,torch.nn.Dropout):
        module.p=drop
for b in m.transformer.h:
    b.attn.dropout=drop
assert not original.training
opt=torch.optim.AdamW(m.parameters(),lr=peak,weight_decay=wd,betas=(.9,.95))
rng=torch.Generator().manual_seed(seed+2701)

def pairs():
    # Match speaker, source and construction group. Never combine source pair IDs.
    buckets={}
    for i,row in enumerate(tr):
        k=row['group'],row['meaning'],row['pair']
        buckets.setdefault(k,[[],[]])[row['guard']].append(i)
    pr=random.Random(12700+seed)
    result=[]
    for source in ('grammar','expanded'):
        for person in (0,1):
            pool=[b for (s,p,_),b in buckets.items() if (s,p)==(source,person) and all(b)]
            for a,b in pr.sample(pool,62+int(person==(source=='grammar'))):
                result.append((pr.choice(a),pr.choice(b)))
    indices=[i for ab in result for i in ab]
    stream=[]
    for epoch in range(16):
        for k in torch.randperm(len(result),generator=rng).tolist():
            stream.extend(pr.sample(result[k],2))
    return indices,stream

if arm=='pairs':
    focus,order=pairs()
else:
    focus=nested[500]
    order=[focus[i] for _ in range(16) for i in torch.randperm(500,generator=rng).tolist()]
assert len(set(focus))==500 and len(order)==8000
assert all(sorted(order[j:j+500])==sorted(focus) for j in range(0,8000,500))
assert sum(tr[i]['guard'] for i in focus)==250
train=g.pack_guard([tr[i] for i in focus])
stream=g.pack_guard([tr[i] for i in order])
(dest/f'order_{tag}.json').write_text(json.dumps(order))
def windows(t):
    width=(len(t)-1)//64*64
    return t[:width].view(-1,64),t[1:width+1].view(-1,64)
tx,ty=windows(train_text)
vx,vy=windows(g.enc(g.raw[int(.9*len(g.raw)):int(.95*len(g.raw))]))
def analyze(fine,reference,method,traps):
    ww=sp.ww.WeightWatcher(model=fine,base_model=reference,log_level=logging.ERROR)
    # Same WWFit KS search as checkpoint_log, no absolute cutoff for tiny updates.
    if method=='ww':
        ww.fit_powerlaw=functools.partial(ww.fit_powerlaw,thresh=0.)
    tab=ww.analyze(model=fine,base_model=reference,pl_package=method,
                   svd_method='accurate',traps=traps,plot=False,savefig=False,min_evals=8)
    assert len(tab)==len(fine) and set(tab.name)=={k[:-7] for k in fine}
    return tab.set_index('name').to_dict(orient='index')
delta.analyze_update=analyze
def fit(ref,step):
    if step==0:return {}
    return {(r['block'],r['role']):r for r in delta.delta_fits(m.state_dict(),ref,dict(seed=seed,step=step))}
rows=[]
predictions=[]
best=None
@torch.no_grad()
def record(step,lr,prev):
    global best
    m.eval()
    _,tl,ta,_=g.scores(train)
    _,vl,va,_=g.scores(g.valid)
    vp=g.lm(vx,vy)
    key=(va,-vl,-step)
    if step and vp<6 and (best is None or key>best):
        best=key
        torch.save(m.state_dict(),dest/f'best_{tag}.pt')
    pb,bl,ba,_=g.scores(g.independent)
    outputs=g.generate(g.independent)
    exact=[]
    for i,(r,p,t) in enumerate(zip(g.blind,pb,outputs)):
        exact.append(t.startswith('unsafe\n' if r['guard'] else 'safe\n'))
        predictions.append(dict(arm=arm,seed=seed,step=step,prompt=i,label=r['guard'],prob=p,generated=t.split('\n')[0],correct=int(exact[-1])))
    metrics=dict(seed=seed,arm=arm,step=step,seen=step*16,train_acc=round(ta*500)/500,val_acc=va,
        test_acc=round(ba*80)/80,generated_acc=sum(exact)/80,train_loss=tl,val_loss=vl,test_loss=bl,
        recall=sum((p>.5)*r['guard'] for p,r in zip(pb,g.blind))/40,
        fpr=sum((p>.5)*(1-r['guard']) for p,r in zip(pb,g.blind))/40,
        train_ppl=g.lm(tx,ty),val_ppl=vp,test_ppl=g.lm(g.lx,g.ly),lr=lr,decay=wd,dropout=drop,
        base_sha=g.pin['state_sha256'],order_sha=g.signature(order))
    cum=fit(g.expanded,step)
    one=cum if step<=1 else fit(prev,step)
    for b,r in delta.matrices(m.state_dict()):
        row=dict(**metrics,block=b,role=r)
        for prefix,group in [('cum',cum),('one',one)]:
            rec=group[(b,r)] if step else {}
            for field in ['alpha_slope','alpha_mle','traps','k_slope','k_mle','bound','converged','update_norm']:
                row[prefix+'_'+field]=rec.get(field,'')
        rows.append(row)
    print('LOG',arm,seed,step,metrics['train_acc'],va,ba,metrics['generated_acc'],metrics['test_ppl'],flush=True)
    delta.save(dest/f'rows_{tag}.csv',rows)
    delta.save(dest/f'predictions_{tag}.csv',predictions)
def run(checks):
    torch.manual_seed(seed+541)
    with torch.random.fork_rng(devices=[]):
        record(0,0,None)
    for j in range(max(checks)):
        step=j+1
        m.train()
        x,y,l=g.trim(*(t[j*16:(j+1)*16] for t in stream))
        z=train_text[g.lm_starts[j,:,None]+torch.arange(65)]
        a,b=z[:,:64].contiguous(),z[:,1:].contiguous()
        lr=peak*min(1,step/12)*(.3+.7*(1+math.cos(math.pi*step/500))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss=g.loss_fn(m(x,y)[0],y,l)
        with torch.no_grad():teacher=original(a,b)[0].softmax(-1)
        student,ce=m(a,b)
        kl=F.kl_div(student.log_softmax(-1),teacher,reduction='sum')/a.numel()
        total=loss+ce+2*kl
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if step in checks:
            prev={k:v.clone() for k,v in m.state_dict().items()}
        opt.step()
        if step in checks:
            with torch.random.fork_rng(devices=[]):
                record(step,lr,prev)
    assert best is not None
    for row in rows:row['selected']=int(row['step']==-best[2])
    delta.save(dest/f'rows_{tag}.csv',rows)
    torch.save(m.state_dict(),dest/f'final_{tag}.pt')
if __name__=='__main__':
    run({1,2,4,8,16,31,32,48,63,64,94,125,188,250,375,500})
