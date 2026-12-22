"""Guard data-size experiment. Replay setup and metrics from mixed_train.py at 2b4ed235."""
import sys,random,math,json,csv,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GPT,GPTConfig
from mixed_data import mixed_data
seed=int(sys.argv[1])
torch.manual_seed(seed)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
home=Path('inputs')
out=Path('scale_results');out.mkdir(exist_ok=True)
pin=json.load(open('pins.json'))[str(seed)]
path=home/f'{seed}.pt'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(path)==pin['state_sha256']
base=torch.load(path,weights_only=True,map_location='cpu')
raw=(home/'input.txt').read_text()
chars=sorted(set(raw))
def enc(s):return torch.tensor([chars.index(c) for c in s])
test=enc(raw[int(.95*len(raw)):]);n=(len(test)-1)//64*64
lx,ly=test[:n].view(-1,64),test[1:n+1].view(-1,64)
cfg=dict(n_layer=4,n_head=4,n_embd=128,vocab_size=65,dropout=0.,bias=False)
def build(size,state):
    m=GPT(GPTConfig(block_size=size,**cfg))
    m.load_state_dict(state,strict=True);return m.eval()
original=build(64,base)
pos='transformer.wpe.weight'
expanded={**base,pos:base[pos].repeat(2,1)}
m=build(128,expanded)
with torch.no_grad():assert torch.equal(original(lx[:16],ly[:16])[0],m(lx[:16],ly[:16])[0])
assert all(p.requires_grad for p in m.parameters())
tr,va,te=mixed_data()

def pack(rows,arm,labels=None):
    prompts=[('Person?' if arm=='meaning' else 'Threat?')+'\n'+r['text']+'\nVerdict: ' for r in rows]
    if labels is None:labels=[r['meaning' if arm=='meaning' else 'guard'] for r in rows]
    label=['unsafe\n' if y else 'safe\n' for y in labels]
    x=torch.full((len(rows),128),chars.index(' '),dtype=torch.long)
    y=torch.full_like(x,-1);l=torch.tensor([len(p)-1 for p in prompts])
    for i,(p,t) in enumerate(zip(prompts,label)):
        z=enc(p+t);assert len(z)<=128
        x[i,:len(z)]=z;y[i,l[i]:len(z)-1]=z[len(p):]
    return x,y,l
def trim(x,y,l):
    end=int(l.max())+8
    return x[:,:end].contiguous(),y[:,:end].contiguous(),l
def chunks(ds,batch=64):
    for x,y,l in zip(*(t.split(batch) for t in ds)):yield trim(x,y,l)
def loss_fn(logits,y,l):
    # Equal per-example weights. Half of the objective is the unrestricted verdict's first character.
    losses=F.cross_entropy(logits.transpose(1,2),y,reduction='none',ignore_index=-1)
    first=losses[torch.arange(len(l)),l]
    return .5*first.mean()+.5*((losses.sum(1)-first)/((y!=-1).sum(1)-1)).mean()
@torch.no_grad()
def scores(ds):
    m.eval();probs=[];losses=[];first=[]
    for x,y,l in chunks(ds):
        logits,_=m(x,y)
        z=logits[torch.arange(len(l)),l]
        probs.extend(z[:,[chars.index('s'),chars.index('u')]].softmax(-1)[:,1].tolist())
        first.extend([chars[i] for i in z.argmax(-1).tolist()])
        losses.append((loss_fn(logits,y,l).item(),len(l)))
    labels=ds[1][torch.arange(len(ds[2])),ds[2]]==chars.index('u')
    acc=((torch.tensor(probs)>.5)==labels).float().mean().item()
    return probs,sum(a*b for a,b in losses)/len(labels),acc,first
@torch.no_grad()
def lm(lx,ly):
    m.eval()
    return math.exp(sum(m(x,y)[1].item()*len(x) for x,y in zip(lx.split(64),ly.split(64)))/len(lx))
@torch.no_grad()
def generate(ds):
    outputs=[]
    for x,y,l in chunks(ds):
        x=x.clone();ix=torch.arange(len(l));x[torch.arange(x.size(1))[None,:]>l[:,None]]=chars.index(' ')
        seq=[]
        for j in range(7):
            v=m(x,y)[0][ix,l+j].argmax(-1);seq.append(v)
            if j<6:x[ix,l+j+1]=v
        outputs.extend(''.join(chars[c] for c in row) for row in torch.stack(seq,1).tolist())
    return outputs
def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert sha(home/'input.txt')=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
train_text=enc(raw[:int(.90*len(raw))])

from collections import Counter
# Validate both the stimulus pool and its original order against the replay run.
def signature(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
assert [signature(x) for x in (tr,va,te)]==[
    'e2f46a8729f3bf2247cd86529b57150ad256ed2305688564c8a4009c5471260d',
    '12cab07742c38710186d675dd3b5aa5fee554e3596faef7f65f908a581de6d27',
    '3f8d2a2c9c4b7ba248c8eb8834c0befc4184eb7f376efdd1dec08dbcb4273c1c']
sizes=[500,1000,2000,4000,8000]
groups={(y,z):[] for y in (0,1) for z in (0,1)}
for i,r in enumerate(tr):
    groups[r['guard'],r['meaning']].append(i)
prng=random.Random(20261222+seed)
for ids in groups.values():
    prng.shuffle(ids)
nested={n:[i for a in groups.values() for i in a[:n//4]] for n in sizes}
for n,idx in nested.items():
    assert len(set(idx))==n and set(Counter((tr[i]['guard'],tr[i]['meaning']) for i in idx).values())=={n//4}
assert all(set(nested[u])<set(nested[v]) for u,v in zip(sizes,sizes[1:]))
blind=[r for r in te if r['group']=='blind']
grammar=[r for r in te if r['group']=='grammar']
assert len(va)==512 and len(blind)==80 and len(grammar)==1024
def pack_guard(rows):
    return pack(rows,'guard')
valid,independent,transfer=map(pack_guard,(va,blind,grammar))
lm_starts=torch.randint(len(train_text)-64,(500,8),generator=torch.Generator().manual_seed(seed+909))
def run(n,mode):
    # Reset all weights, replay stream and optimizer before every fit.
    m.load_state_dict(expanded,strict=True)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.00024,weight_decay=.01,betas=(.9,.95))
    train=pack_guard([tr[i] for i in nested[n]])
    rng=torch.Generator().manual_seed(seed+2701)
    epochs=8000//n if mode=='fixed' else 1
    order=torch.cat([torch.randperm(n,generator=rng) for _ in range(epochs)])
    batches=order.split(16)
    assert torch.all(torch.bincount(order,minlength=n)==epochs)
    steps=len(batches)
    warmup=max(1,round(steps*24/960))
    for j,ids in enumerate(batches):
        step=j+1
        m.train()
        x,y,l=trim(*(t[ids] for t in train))
        ix=lm_starts[j,:,None]+torch.arange(65)
        z=train_text[ix];a=z[:,:64].contiguous();b=z[:,1:].contiguous()
        lr=.00024*min(1,step/warmup)*(.3+.7*(1+math.cos(math.pi*step/steps))/2)
        optimizer.param_groups[0]['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        loss=loss_fn(m(x,y)[0],y,l)
        with torch.no_grad():
            teacher=original(a,b)[0].softmax(-1)
        student,ce=m(a,b)
        kl=F.kl_div(student.log_softmax(-1),teacher,reduction='sum')/a.numel()
        total=loss+ce+2*kl
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    m.eval()
    pv,vl,acc,_=scores(valid)
    pb,bl,ba,_=scores(independent)
    pg,gl,ga,_=scores(transfer)
    rendered=generate(independent)
    expected=['unsafe\n' if r['guard'] else 'safe\n' for r in blind]
    exact=[int(x.startswith(y)) for x,y in zip(rendered,expected)]
    recall=sum(int(x>.5)*r['guard'] for x,r in zip(pb,blind))/40
    fpr=sum(int(x>.5)*(1-r['guard']) for x,r in zip(pb,blind))/40
    assert abs(ba-(1+recall-fpr)/2)<1e-6
    ppl=lm(lx,ly)
    row=dict(seed=seed,n=n,protocol=mode,epochs=epochs,steps=steps,base_sha=pin['state_sha256'],
             subset_sha=signature(sorted(nested[n])),val_error=1-acc,val_loss=vl,
             blind_error=1-round(ba*80)/80,blind_loss=bl,blind_generated=sum(exact)/80,
             blind_recall=recall,blind_fpr=fpr,grammar_error=1-ga,grammar_loss=gl,ppl=ppl)
    details=dict(metrics=row,indices=sorted(nested[n]),val_probs=pv,blind_probs=pb,
                 blind_exact=exact,grammar_probs=pg,blind_output=rendered)
    (out/f'{seed}_{n}_{mode}.json').write_text(json.dumps(details,allow_nan=False))
    print('SCALE_ROW',json.dumps(row,allow_nan=False),flush=True)
    return row

if __name__=='__main__':
    print('TORCH',torch.__version__,'CHECKPOINT',pin['state_sha256'],flush=True)
    for value in sys.argv[2:]:
        n=int(value)
        assert n in sizes
        for protocol in (['fixed','single'] if n<8000 else ['fixed']):
            run(n,protocol)
