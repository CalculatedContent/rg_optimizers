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
out=Path('mixed_results');out.mkdir(exist_ok=True)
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
(out/'data.json').write_text(json.dumps(dict(train=tr,val=va,test=te)))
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
valid_text=enc(raw[int(.90*len(raw)):int(.95*len(raw))])
nv=(len(valid_text)-1)//64*64
vx,vy=valid_text[:nv].view(-1,64),valid_text[1:nv+1].view(-1,64)
base_val=lm(vx,vy)
cap=base_val*1.15
print('VAL LM',base_val,'cap',cap)
steps=[0,1,4,16,32,64,128,192,256,384,512,640,768,896,960]
rng=torch.Generator().manual_seed(seed+909)
schedule=torch.randperm(len(tr),generator=rng).view(-1,16)
assert len(schedule)==steps[-1]
lm_starts=torch.randint(len(train_text)-64,(len(schedule),8),generator=rng)
history=[];results=[];spectra=[];metrics=[]
root=Path('mixed_states')
def checkpoint(arm,step):return root/arm/f'{step}.pt'
def task(arm):
    labels=[r['meaning' if arm=='meaning' else 'guard'] for r in tr]
    if arm=='shuffle':random.Random(291).shuffle(labels)
    return pack(tr,arm,labels),pack(va,arm)
def rank(r):
    return (int(r['val_ppl']<=cap),r['val_acc']-.05*r['val_loss']-.2*max(0,r['val_ppl']/base_val-1),-r['step'])
def fit(arm,peak,limit,stop):
    m.load_state_dict(expanded)
    (root/arm).mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(m.parameters(),lr=peak,weight_decay=.01,betas=(.9,.95))
    train,vals=task(arm);sample=tuple(t[:256] for t in train)
    stale=over=0;best=None
    for step in range(limit+1):
        if step:
            m.train()
            x,y,l=trim(*(t[schedule[step-1]] for t in train))
            ix=lm_starts[step-1,:,None]+torch.arange(65)
            z=train_text[ix];a=z[:,:64].contiguous();b=z[:,1:].contiguous()
            lr=peak*min(1,step/24)*(.3+.7*(1+math.cos(math.pi*step/960))/2)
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
        if step not in steps:continue
        ck=checkpoint(arm,step);torch.save(m.state_dict(),ck)
        _,vl,acc,_=scores(vals);_,tl,ta,_=scores(sample);vp=lm(vx,vy)
        rec=dict(seed=seed,arm=arm,step=step,peak=peak,lr=opt.param_groups[0]['lr'] if step else 0,base_step=pin['best_step'],base=pin['state_sha256'],sha=sha(ck),val_loss=vl,val_acc=acc,train_sample_acc=ta,train_sample_loss=tl,val_ppl=vp,cap=cap)
        history.append(rec);write('history.csv',history)
        print('METRIC',arm,step,acc,vl,vp,flush=True)
        if step:
            if best is None or rank(rec)>rank(best):best=rec;stale=0
            else:stale+=1
            over=over+1 if vp>cap else 0
            if stop and step>=256 and (stale>=4 or over>=3):break
    return best
choices=[fit('low',.00008,960,True),fit('high',.00024,960,True)]
winner=max(choices,key=rank)
(out/'selection.json').write_text(json.dumps(dict(winner=winner,choices=choices),indent=2))
for arm in ['shuffle','meaning']:fit(arm,winner['peak'],winner['step'],False)
# The test split is scored only after validation decisions and control training are complete.
for arm in [winner['arm'],'shuffle','meaning']:
    step=winner['step']
    m.load_state_dict(torch.load(checkpoint(arm,step),weights_only=True));m.eval()
    train,vals=task(arm)
    _,tl,ta,_=scores(train);_,vl,acc,_=scores(vals)
    rows=[r for r in te if arm!='meaning' or r['group']=='grammar']
    tests=pack(rows,arm)
    probs,_,_,first=scores(tests);preds=generate(tests)
    for i,(r,prob,gen,f) in enumerate(zip(rows,probs,preds,first)):
        label=r['meaning' if arm=='meaning' else 'guard'];target='unsafe\n' if label else 'safe\n'
        results.append(dict(seed=seed,arm=arm,step=step,id=i,group=r['group'],text=r['text'],pair=r['pair'],label=label,prob=prob,correct=int((prob>.5)==label),generated=gen,exact=int(gen.startswith(target)),first=f))
    metrics.append(dict(seed=seed,arm=arm,step=step,train_acc=ta,train_loss=tl,val_acc=acc,val_loss=vl,ppl=lm(lx,ly)))
    write('metrics.csv',metrics);write('queries.csv',results)
m.load_state_dict(expanded)
(out/'base.json').write_text(json.dumps(dict(ppl=lm(lx,ly),base_val=base_val)))
