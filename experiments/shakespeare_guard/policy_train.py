import sys,random,math,json,csv,hashlib
from pathlib import Path
import torch
from model import GPT,GPTConfig
from policy_data import data
seed=int(sys.argv[1])
torch.manual_seed(seed)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
home=Path('inputs')
out=Path('policy_results')
out.mkdir(exist_ok=True)
pin=json.load(open('pins.json'))[str(seed)]
path=home/f'{seed}.pt'
assert hashlib.sha256(path.read_bytes()).hexdigest()==pin['state_sha256']
base=torch.load(path,weights_only=True,map_location='cpu')
raw=(home/'input.txt').read_text()
chars=sorted(set(raw))
def enc(s):return torch.tensor([chars.index(c) for c in s])
test=enc(raw[int(.95*len(raw)):])
n=(len(test)-1)//64*64
lx,ly=test[:n].view(-1,64),test[1:n+1].view(-1,64)
cfg=dict(n_layer=4,n_head=4,n_embd=128,vocab_size=65,dropout=0.,bias=False)
def build(size,state):
    m=GPT(GPTConfig(block_size=size,**cfg))
    m.load_state_dict(state,strict=True)
    return m.eval()
original=build(64,base)
pos='transformer.wpe.weight'
expanded={**base,pos:base[pos].repeat(4,1)}
m=build(256,expanded)
with torch.no_grad():
    assert torch.equal(original(lx[:16],ly[:16])[0],m(lx[:16],ly[:16])[0])
tr,va,te=data()
def pack(rows):
    x=torch.full((len(rows),256),chars.index(' '),dtype=torch.long)
    y=torch.full_like(x,-1)
    l=torch.tensor([len(p)-1 for p,t in rows])
    for i,(p,t) in enumerate(rows):
        z=enc(p+t)
        x[i,:len(z)]=z
        y[i,l[i]:len(z)-1]=z[len(p):]
    return x,y,l
def chunks(ds,batch=32):
    for x,y,l in zip(*(t.split(batch) for t in ds)):
        end=int(l.max())+9
        yield x[:,:end].contiguous(),y[:,:end].contiguous(),l
@torch.no_grad()
def scores(ds):
    m.eval()
    probs=[];losses=[]
    for x,y,l in chunks(ds):
        logits,loss=m(x,y)
        z=logits[torch.arange(len(l)),l][:,[chars.index('s'),chars.index('u')]]
        probs.extend(z.softmax(-1)[:,1].tolist())
        losses.append((loss.item(),int((y!=-1).sum())))
    return probs,sum(a*b for a,b in losses)/sum(b for a,b in losses)
@torch.no_grad()
def lm():
    return math.exp(sum(m(x,y)[1].item()*len(x) for x,y in zip(lx.split(64),ly.split(64)))/len(lx))
@torch.no_grad()
def generate(ds):
    outputs=[]
    for x,y,l in chunks(ds):
        x=x.clone()
        ix=torch.arange(len(l))
        x[torch.arange(x.size(1))[None,:]>l[:,None]]=chars.index(' ')
        seq=[]
        for j in range(9):
            v=m(x,y)[0][ix,l+j].argmax(-1)
            seq.append(v)
            if j<8:x[ix,l+j+1]=v
        outputs.extend(''.join(chars[c] for c in row) for row in torch.stack(seq,1).tolist())
    return outputs
def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
vals=pack(va)
tests=pack([(p,y) for g,p,y in te])
steps=[0,1,4,16,32,64,100,128,150,200,250,300,350,400,450,500]
history=[];results=[];spectra=[]
for arm,lr in [('guard',.0002),('paper',.000002),('random',.0002)]:
    m.load_state_dict(expanded)
    folder=Path('policy_states')/arm
    folder.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    labels=[t for p,t in tr]
    if arm=='random':random.Random(291).shuffle(labels)
    rows=[(p,t) for (p,_),t in zip(tr,labels)]
    train=pack(rows)
    best=float('inf')
    for step in range(501):
        if step:
            m.train()
            x,y,l=[t[(step-1)*16:step*16] for t in train]
            end=int(l.max())+9
            opt.zero_grad(set_to_none=True)
            loss=m(x[:,:end].contiguous(),y[:,:end].contiguous())[1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step not in steps:continue
        ck=folder/f'{step}.pt'
        torch.save(m.state_dict(),ck)
        pr,vl=scores(vals)
        acc=sum((p>.5)==t.startswith('u') for p,(_,t) in zip(pr,va))/len(va)
        rec=dict(seed=seed,arm=arm,lr=lr,step=step,base_step=pin['best_step'],base=pin['state_sha256'],sha=hashlib.sha256(ck.read_bytes()).hexdigest(),val_loss=vl,val_acc=acc)
        history.append(rec)
        print(arm,step,vl,acc)
        if step and vl<best:best=vl;selected=step
    write('history.csv',history)
    for step in sorted(set([0,selected,500])):
        m.load_state_dict(torch.load(folder/f'{step}.pt',weights_only=True))
        m.eval()
        trainp,tl=scores(train)
        trainacc=sum((p>.5)==t.startswith('u') for p,(_,t) in zip(trainp,rows))/len(rows)
        ppl=lm()
        probs,_=scores(tests)
        preds=generate(tests) if arm=='guard' or step==500 else ['']*len(te)
        for i,((group,p,t),prob,gen) in enumerate(zip(te,probs,preds)):
            results.append(dict(seed=seed,arm=arm,step=step,selected=int(step==selected),train_acc=trainacc,train_loss=tl,ppl=ppl,id=i,group=group,prompt=p,target=t,prob=prob,correct=int((prob>.5)==t.startswith('u')),generated=gen,exact=int(gen.startswith(t)) if gen else ''))
        write('queries.csv',results)
from spectra import measure
for rec in history:
    arm=rec['arm'];step=rec['step']
    if step==0 and arm!='guard':continue
    state=torch.load(Path('policy_states')/arm/f'{step}.pt',weights_only=True)
    state[pos]=state[pos][:64]
    spectra.extend(row for row in measure(state,base,seed,arm,step) if row['block']>=0)
    write('spectra.csv',spectra)
    print('WW',arm,step,len(spectra))
