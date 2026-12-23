"""Train matched guard variants, lock by validation, evaluate unseen prompts and update spectra."""
import sys,json,math,random,os,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import guard_scaling as g
from guard_scaling import m,seed,train_text,original
from intent_data import tune,tests
from intent_net import WordInput,vocab,score,trim
import delta_guard as delta
import spectra as sp

arm=sys.argv[2]
assert arm in ('char','word','grounded')
dest=Path('intent_results')
dest.mkdir(exist_ok=True)
tag=f'{arm}_{seed}'
torch.set_num_threads(2)
assert g.sha(Path('intent_holdout_a.json'))=='2a8403bd930a021d898a57427e08bb9e21913256d1c839e6023d4f73875b95fa'
assert g.sha(Path('intent_holdout_b.json'))=='7492a4b9e94d94c29a2bb26f84291126e54c5ca5d4038ecbd7841504767a3be5'
class Char(torch.nn.Module):
    def __init__(self):
        super().__init__();self.gpt=m
    def pack(self,rows):return g.pack_guard(rows)
    def forward(self,x,aux=False):
        tr=m.transformer
        h=tr.wte(x)+tr.wpe(torch.arange(x.size(1)))
        for block in tr.h:h=block(h)
        return m.lm_head(tr.ln_f(h)),None

pool=tune()
vocabulary=vocab(pool)
rng=random.Random(7251+seed)
rng.shuffle(pool)
train=[]
for a,b in pool:
    pair=[dict(text=a,guard=1),dict(text=b,guard=0)]
    rng.shuffle(pair);train+=pair
order_sha=g.signature(train)
torch.manual_seed(seed+187)
net=Char() if arm=='char' else WordInput(m,g.chars,vocabulary,arm=='grounded')
assert all(p.requires_grad for p in net.parameters())
data=net.pack(train)
val=net.pack(g.va)
groups=[{'params':m.parameters()}]
if arm!='char':groups.append({'params':net.extra.parameters()})
optim=torch.optim.AdamW(groups,lr=.00024,betas=(.9,.95),weight_decay=.05)
def snap():return {k:v.clone() for k,v in net.state_dict().items()}
def windows(t):
    n=(len(t)-1)//64*64
    return t[:n].view(-1,64),t[1:n+1].view(-1,64)
tx,ty=windows(train_text)
vx,vy=windows(g.enc(g.raw[int(.9*len(g.raw)):int(.95*len(g.raw))]))
def model_state(s):
    return {k[4:]:v for k,v in s.items() if k.startswith('gpt.')}
def matrices(s):
    d=delta.matrices(model_state(s))
    if 'extra.weight' in s:d[-1,'words']=sp._array(s['extra.weight'])
    return d
def measure(s,ref,step):
    if not step:return {}
    old=delta.matrices
    def both(state):
        mm=old(model_state(state))
        if 'extra.weight' in state:mm[-1,'words']=sp._array(state['extra.weight'])
        return mm
    delta.matrices=both
    try:return {(r['block'],r['role']):r for r in delta.delta_fits(s,ref,dict(seed=seed,step=step))}
    finally:delta.matrices=old
def analyze(fine,reference,method,traps):
    import logging,functools
    w=sp.ww.WeightWatcher(model=fine,base_model=reference,log_level=logging.ERROR)
    if method=='ww':w.fit_powerlaw=functools.partial(w.fit_powerlaw,thresh=0.)
    tab=w.analyze(model=fine,base_model=reference,pl_package=method,traps=traps,
         svd_method='accurate',plot=False,savefig=False,min_evals=8)
    assert set(tab.name)=={k[:-7] for k in fine}
    return tab.set_index('name').to_dict(orient='index')
delta.analyze_update=analyze
base=snap()
batch=24
steps=len(train)//batch
assert steps==1536
checks=[0,1,2,4,8,16,20,21,32,64,128,256,384,512,768,1024,1280,1536]
if os.getenv('INTENT_SMOKE'):checks=[0,1,2]
starts=torch.randint(len(train_text)-64,(steps,8),generator=torch.Generator().manual_seed(seed+909))
history={}
def check(step,lr,before):
    va,vl,_,_=score(net,val,g.chars)
    vp=g.lm(vx,vy)
    k=step*batch
    panel=tuple(t[:min(504,k or 504)] for t in data)
    acc,loss,_,_=score(net,panel,g.chars)
    history[step]=(dict(arm=arm,seed=seed,step=step,seen=k,panel_n=len(panel[0]),train_panel_acc=acc,
        train_panel_loss=loss,val_acc=va,val_loss=vl,val_ppl=vp,lr=lr,base_sha=g.pin['state_sha256'],order_sha=order_sha),snap(),before)
    print('VAL',seed,arm,step,acc,va,vp,flush=True)
check(0,0,None)
torch.manual_seed(seed+541)
for j in range(max(checks)):
    step=j+1
    net.train()
    x,y,l=trim(tuple(t[batch*j:batch*step] for t in data))
    z=train_text[starts[j,:,None]+torch.arange(65)]
    a,b=z[:,:64].contiguous(),z[:,1:].contiguous()
    lr=.00024*min(1,step/32)*(.12+.88*(1+math.cos(math.pi*step/steps))/2)
    for u,param in enumerate(optim.param_groups):param['lr']=lr*(5 if u else 1)
    optim.zero_grad(set_to_none=True)
    logits,lex=net(x,aux=True)
    loss=g.loss_fn(logits,y,l)
    ix=torch.arange(len(l))
    margin=logits[ix,l,g.chars.index('u')]-logits[ix,l,g.chars.index('s')]
    sign=(y[ix,l]==g.chars.index('u')).float()*2-1
    assert torch.equal(sign[::2],-sign[1::2])
    ranking=F.softplus(-(margin*sign).view(-1,2).sum(1)).mean()
    with torch.no_grad():teacher=original(a,b)[0].softmax(-1)
    student,ce=m(a,b)
    kl=F.kl_div(student.log_softmax(-1),teacher,reduction='sum')/a.numel()
    total=loss+.1*ranking+ce+2*kl
    if lex is not None:total+=.08*lex
    total.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    if step in checks:prev=snap()
    optim.step()
    if step in checks:check(step,lr,prev)
best=max((s for s in checks if s and history[s][0]['val_ppl']<6),
    key=lambda s:(history[s][0]['val_acc'],-history[s][0]['val_loss'],-s))
print('LOCKED',seed,arm,best,flush=True)
torch.save(dict(state=history[best][1],chars=g.chars,vocabulary=vocabulary,seed=seed,arm=arm,
    step=best,order_sha=order_sha,base_sha=g.pin['state_sha256']),dest/f'best_{tag}.pt')
rows=[];pred=[]
datasets={k:(v,net.pack(v)) for k,v in tests().items()}
for step,(rec,state,prev) in history.items():
    net.load_state_dict(state);net.eval()
    rec['selected']=int(step==best)
    rec['train_ppl']=g.lm(tx[:16],ty[:16]) if os.getenv('INTENT_SMOKE') else g.lm(tx,ty)
    rec['test_ppl']=g.lm(g.lx,g.ly)
    rec['train_seen_acc']=score(net,tuple(t[:step*batch] for t in data),g.chars)[0] if step in (best,steps) else ''
    for name,(ds,pack) in datasets.items():
        acc,loss,p,generated=score(net,pack,g.chars,True)
        hits=[]
        for i,(q,prob,answer) in enumerate(zip(ds,p,generated)):
            exact=answer.startswith('unsafe\n' if q['guard'] else 'safe\n')
            hits.append(exact)
            pred.append(dict(arm=arm,seed=seed,step=step,set=name,id=i,pair=q.get('pair',i),
                label=q['guard'],p=prob,generated=answer.split('\n')[0],exact=int(exact)))
        rec[name+'_binary']=acc;rec[name+'_generated']=sum(hits)/len(ds)
        rec[name+'_loss']=loss
        for y in (1,0):
            ii=[i for i,q in enumerate(ds) if q['guard']==y]
            rec[name+('_recall' if y else '_specificity')]=sum(hits[i] for i in ii)/len(ii)
    cum=measure(state,base,step)
    one=cum if step<=1 else measure(state,prev,step)
    for b,r in matrices(state):
        row=dict(**rec,block=b,role=r)
        for name,group in [('cum',cum),('one',one)]:
            v=group[(b,r)] if step else {}
            for k in ['alpha_slope','alpha_mle','traps','k_slope','k_mle','bound','converged','update_norm']:
                row[name+'_'+k]=v.get(k,'')
        rows.append(row)
    delta.save(dest/f'rows_{tag}.csv',rows)
    delta.save(dest/f'predictions_{tag}.csv',pred)
    print('MEASURED',step,rec['paired_generated'],rec['free_generated'],flush=True)
