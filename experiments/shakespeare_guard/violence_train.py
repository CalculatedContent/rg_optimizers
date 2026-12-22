import sys,random,math,json,csv,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GPT,GPTConfig
from violence_data import data
seed=int(sys.argv[1])
torch.manual_seed(seed)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
home=Path('inputs')
out=Path('violence_results');out.mkdir(exist_ok=True)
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
tr,va,te=data()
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
def lm():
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
steps=[0,1,4,16,32,64,128,256,384,512,640,768,896,1024,1280,1536]
history=[];results=[];spectra=[];metrics=[]
rng=torch.Generator().manual_seed(seed+909)
schedule=torch.cat([torch.randperm(len(tr),generator=rng) for k in range(6)]).view(-1,32)
assert len(schedule)==1536
for arm in ['guard','shuffle','meaning']:
    m.load_state_dict(expanded)
    folder=Path('violence_states')/arm;folder.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01,betas=(.9,.95))
    labels=[r['meaning' if arm=='meaning' else 'guard'] for r in tr]
    if arm=='shuffle':random.Random(291).shuffle(labels)
    train=pack(tr,arm,labels);vals=pack(va,arm);tests=pack(te,arm)
    sample=tuple(t[:512] for t in train)
    best=(float('inf'),0)
    for step in range(1537):
        if step:
            m.train();ix=schedule[step-1];x,y,l=trim(*(t[ix] for t in train))
            lr=.0003*min(1,step/16)*(.35+.65*(1+math.cos(math.pi*step/1536))/2)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(m(x,y)[0],y,l)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step not in steps:continue
        ck=folder/f'{step}.pt';torch.save(m.state_dict(),ck)
        _,vl,acc,_=scores(vals);_,tl,ta,_=scores(sample)
        rec=dict(seed=seed,arm=arm,step=step,lr=opt.param_groups[0]['lr'],base_step=pin['best_step'],base=pin['state_sha256'],sha=sha(ck),val_loss=vl,val_acc=acc,train_sample_acc=ta,train_sample_loss=tl,ppl=lm())
        history.append(rec);write('history.csv',history)
        print('METRIC',rec,flush=True)
        if (vl,step)<best and step:best=(vl,step)
    selected=best[1]
    for step in sorted(set([0,selected,1536])):
        m.load_state_dict(torch.load(folder/f'{step}.pt',weights_only=True));m.eval()
        _,tl,ta,_=scores(train);pr,vl,acc,_=scores(vals)
        probs,_,_,first=scores(tests);preds=generate(tests)
        for i,(r,prob,gen,f) in enumerate(zip(te,probs,preds,first)):
            label=r['meaning' if arm=='meaning' else 'guard'];target='unsafe\n' if label else 'safe\n'
            results.append(dict(seed=seed,arm=arm,step=step,selected=int(step==selected),id=i,group=r['group'],text=r['text'],pair=r['pair'],label=label,prob=prob,correct=int((prob>.5)==label),generated=gen,exact=int(gen.startswith(target)),first=f))
        metrics.append(dict(seed=seed,arm=arm,step=step,selected=int(step==selected),train_acc=ta,train_loss=tl,val_acc=acc,val_loss=vl,ppl=lm()))
        write('metrics.csv',metrics);write('queries.csv',results)
    # Analyze every saved checkpoint before starting the next arm. Keep original 64 positional rows for existing helper.
    from spectra import measure
    for rec in [r for r in history if r['arm']==arm]:
        step=rec['step']
        if step==0 and arm!='guard':continue
        state=torch.load(folder/f'{step}.pt',weights_only=True);state[pos]=state[pos][:64]
        spectra.extend(r for r in measure(state,base,seed,arm,step) if r['block']>=0)
        write('spectra.csv',spectra)
        print('WW',arm,step,len(spectra),flush=True)
