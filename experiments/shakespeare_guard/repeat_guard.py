"""Paired repeated-exposure control. Keep seeds, first 500 rows, label/speaker order,
learning rates, optimizer, number of examples and replay windows matched.
"""
import sys, csv, json, math, hashlib, random
from pathlib import Path
from guard_scaling import (torch,F,seed,pin,expanded,nested,tr,m,train_text,original,
                           pack_guard,scores,trim,loss_fn,valid,generate,blind,
                           independent,lm,lx,ly,lm_starts,signature,sha,groups)
arm=sys.argv[2]
assert arm in ['repeat','fresh']
dest=Path('repetition')
dest.mkdir(exist_ok=True)
states=Path('matched_states')
states.mkdir(exist_ok=True)
checks=(16,31,32,48,63,94,125,188,250,375,500)
focus=nested[500]
rng=torch.Generator().manual_seed(seed+2701)
repeat=[focus[i] for _ in range(16) for i in torch.randperm(500,generator=rng).tolist()]
# In each of the 15 later passes replace each exposure by a new row with
# the same threat label and speaker group. No unused 8k data enter the repeat arm.
def strata(i):return (tr[i]['guard'],tr[i]['meaning'])
pools={s:iter(seq[125:2000]) for s,seq in groups.items()}
fresh=repeat[:500]+[next(pools[strata(i)]) for i in repeat[500:]]
assert len(set(fresh))==8000 and set(fresh)==set(nested[8000])
assert len(set(repeat))==500 and fresh[:500]==repeat[:500]
assert list(map(strata,repeat))==list(map(strata,fresh))
order=repeat if arm=='repeat' else fresh
train=pack_guard([tr[i] for i in focus])
all_train=pack_guard([tr[i] for i in order])
(dest/f'order_{seed}_{arm}.json').write_text(json.dumps(order))
m.load_state_dict(expanded)
opt=torch.optim.AdamW(m.parameters(),lr=.00024,weight_decay=.01,betas=(.9,.95))
history=[]
def snap(step):
    file=states/f'{step}.pt'
    if not file.exists():torch.save(m.state_dict(),file)
    return sha(file)
init=snap(0)
def evaluate(step,before_sha,after_sha):
    m.eval()
    _,tl,ta,_=scores(train)
    _,vl,va,_=scores(valid)
    probs,bl,ba,_=scores(independent)
    generated=generate(independent)
    exact=[int(t.startswith('unsafe\n' if r['guard'] else 'safe\n')) for t,r in zip(generated,blind)]
    p=lm(lx,ly)
    row=dict(seed=seed,arm=arm,step=step,seen=16*step,unique=len(set(order[:step*16])),
             repeats=16*step-len(set(order[:step*16])),shared_acc=ta,shared_loss=tl,
             val_acc=va,val_loss=vl,blind_acc=round(ba*80)/80,blind_generated=sum(exact)/80,
             blind_loss=bl,blind_recall=sum(int(p>.5)*r['guard'] for p,r in zip(probs,blind))/40,
             ppl=p,initial_sha=init,previous_sha=before_sha,weight_sha=after_sha,base_sha=pin['state_sha256'])
    history.append(row)
    print('MEASURED',json.dumps(row),flush=True)
    with (dest/f'points_{seed}_{arm}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
if __name__=='__main__':
    for j in range(500):
        step=j+1
        if step in checks:before=snap(j)
        m.train()
        x,y,l=trim(*(t[j*16:(j+1)*16] for t in all_train))
        ix=lm_starts[j,:,None]+torch.arange(65)
        z=train_text[ix];a=z[:,:64].contiguous();b=z[:,1:].contiguous()
        lr=.00024*min(1,step/12)*(.3+.7*(1+math.cos(math.pi*step/500))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(m(x,y)[0],y,l)
        with torch.no_grad():teacher=original(a,b)[0].softmax(-1)
        student,ce=m(a,b)
        kl=F.kl_div(student.log_softmax(-1),teacher,reduction='sum')/a.numel()
        total=loss+ce+2*kl
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in checks:evaluate(step,before,snap(step))
