"""Replay the data-size sweep and save synchronized model, accuracy and language measurements.

The 500-example fixed-budget trajectory continues after step 500 as a separate
memorization check. Selection uses only validation data. No earlier training job
saved model weights, so the exact fixed-budget and one-pass fits are regenerated.
"""
from guard_scaling import (torch, F, seed, pin, expanded, nested, tr, m, train_text,
                           raw, enc, original, pack_guard, scores, trim, loss_fn,
                           valid, generate, blind, independent, transfer, lm, lx, ly,
                           signature, sha, write)
from pathlib import Path
import sys, math, json, csv

metrics=Path('trace_results')
metrics.mkdir(exist_ok=True)
ckpts=Path('trace_states')
ckpts.mkdir(exist_ok=True)
valid_text=enc(raw[int(.90*len(raw)):int(.95*len(raw))])
nv=(len(valid_text)-1)//64*64
vx,vy=valid_text[:nv].view(-1,64),valid_text[1:nv+1].view(-1,64)
m.load_state_dict(expanded)
m.eval()
base_val=lm(vx,vy)
base_ppl=lm(lx,ly)
history=[]
def dump():
    with (metrics/f'accuracy_{seed}_{sys.argv[2]}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)

def score(n,arm,step,seen,train):
    m.eval()
    _,tl,ta,_=scores(train)
    _,vl,va,_=scores(valid)
    v_ppl=lm(vx,vy)
    # All checkpoints are fixed before the test sets are scored. No test-based tuning.
    pv,bl,ba,_=scores(independent)
    _,gl,ga,_=scores(transfer)
    rendered=generate(independent)
    targets=['unsafe\n' if r['guard'] else 'safe\n' for r in blind]
    exact=sum(int(pred.startswith(y)) for pred,y in zip(rendered,targets))/len(targets)
    rec=sum(int(p>.5)*r['guard'] for p,r in zip(pv,blind))/40
    fpr=sum(int(p>.5)*(1-r['guard']) for p,r in zip(pv,blind))/40
    ppl=lm(lx,ly)
    f=ckpts/f'{seed}_{n}_{arm}_{step}.pt'
    torch.save(m.state_dict(),f)
    h=dict(seed=seed,n=n,protocol=arm,step=step,guard_exposures=seen,
           train_acc=ta,train_loss=tl,val_acc=va,val_loss=vl,blind_acc=round(80*ba)/80,
           blind_generated=exact,blind_recall=rec,blind_fpr=fpr,grammar_acc=ga,
           val_ppl=v_ppl,ppl=ppl,base_val_ppl=base_val,base_ppl=base_ppl,
           within_budget=int(v_ppl<=1.15*base_val),subset_sha=signature(sorted(nested[n])),
           base_sha=pin['state_sha256'],file=f.name,sha=sha(f),selected=0)
    history.append(h)
    print('ACC',json.dumps(h,allow_nan=False),flush=True)
    dump()

def trace(n,arm):
    m.load_state_dict(expanded)
    opt=torch.optim.AdamW(m.parameters(),lr=.00024,weight_decay=.01,betas=(.9,.95))
    train=pack_guard([tr[i] for i in nested[n]])
    rng=torch.Generator().manual_seed(seed+2701)
    longer=n==500 and arm=='fixed'
    passes=64 if longer else (8000//n if arm=='fixed' else 1)
    order=torch.cat([torch.randperm(n,generator=rng) for _ in range(passes)])
    assert torch.all(torch.bincount(order,minlength=n)==passes)
    batches=order.split(16)
    starts=torch.randint(len(train_text)-64,(max(500,len(batches)),8),generator=torch.Generator().manual_seed(seed+909))
    # Match the 500-update experiment exactly before starting an extension.
    steps=500 if arm=='fixed' else len(batches)
    warmup=max(1,round(steps*24/960))
    if longer:score(n,arm,0,0,train)
    for j,ids in enumerate(batches):
        step=j+1
        m.train()
        x,y,l=trim(*(t[ids] for t in train))
        ix=starts[j,:,None]+torch.arange(65)
        z=train_text[ix];a=z[:,:64].contiguous();b=z[:,1:].contiguous()
        if step<=steps:
            lr=.00024*min(1,step/warmup)*(.3+.7*(1+math.cos(math.pi*step/steps))/2)
        else:
            # A pre-specified LR restart for the extra 1,500 updates. Keep LM replay active.
            lr=.00024*(.1+.9*(1+math.cos(math.pi*(step-500)/1500))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(m(x,y)[0],y,l)
        with torch.no_grad():
            teacher=original(a,b)[0].softmax(-1)
        student,ce=m(a,b)
        kl=F.kl_div(student.log_softmax(-1),teacher,reduction='sum')/a.numel()
        total=loss+ce+2*kl
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==steps or (longer and step in (32,64,125,250,375,750,1000,1250,1500,1750,2000)):
            score(n,arm,step,min(step*16,len(order)),train)
    if longer:
        eligible=[h for h in history if h['n']==500 and h['protocol']=='fixed' and h['step']>0 and h['within_budget']]
        if eligible:
            best=max(eligible,key=lambda h:(h['val_acc']-.05*h['val_loss']-.2*max(0,h['val_ppl']/base_val-1),-h['step']))
            best['selected']=1
        dump()
if __name__=='__main__':
    for arg in sys.argv[2:]:
        n=int(arg)
        trace(n,'fixed')
        if n!=8000:trace(n,'single')
