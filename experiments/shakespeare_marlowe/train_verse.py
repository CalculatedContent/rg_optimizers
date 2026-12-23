"""Single pass next-character adaptation on Marlowe with Shakespeare replay.
Test scoring happens only after validating and locking the checkpoint.
"""
import csv, hashlib, json, math, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GPT, GPTConfig

seed = int(sys.argv[1])
out = Path('results')
out.mkdir(exist_ok=True)
torch.manual_seed(seed + 510)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(2)
home = Path('inputs')
base_path = home / f'{seed}.pt'
pin = json.loads(Path('pins.json').read_text())[str(seed)]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base_path) == pin['state_sha256']
base = torch.load(base_path, weights_only=True, map_location='cpu')
raw = (home / 'input.txt').read_text()
chars = ''.join(sorted(set(raw)))
assert len(chars) == 65
config = dict(n_layer=4, n_head=4, n_embd=128, block_size=64, vocab_size=65, dropout=0.035, bias=False)
net = GPT(GPTConfig(**config))
net.load_state_dict(base, strict=True)
assert all(p.requires_grad for p in net.parameters())
vocab = {c:i for i,c in enumerate(chars)}

def windows(s):
    assert not set(s)-set(chars), repr(set(s)-set(chars))
    return torch.tensor([vocab[c] for c in s]).unfold(0, 65, 64).contiguous()

a,b = int(.9*len(raw)), int(.95*len(raw))
sh_train, sh_val = windows(raw[:a]), windows(raw[a:b])
train = windows(Path('train.txt').read_text())
val = windows(Path('val.txt').read_text())
rng = torch.Generator().manual_seed(seed+163)
def shuffle(t):
    return t[torch.randperm(len(t),generator=rng)]
train, replay = shuffle(train), shuffle(sh_train)
batch = 16
steps = len(train)//batch
assert steps > 32 and steps*8 <= len(replay)
checks = sorted({0,1,2,4,8,16,32,steps,*range(64,steps,32)})
panel = train[:min(512,batch*steps)]
def snapshot():
    return {k:t.clone() for k,t in net.state_dict().items()}

@torch.no_grad()
def score(t, chunks=None):
    net.eval()
    loss, correct = [], 0
    for z in t.split(64):
        x, y = z[:,:64], z[:,1:].contiguous()
        logits,_ = net(x,y)
        nll = F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').view_as(y)
        loss.extend(nll.mean(1).double().tolist())
        correct += int((logits.argmax(-1)==y).sum())
    if chunks is not None:
        chunks.extend(loss)
    avg = math.fsum(loss)/len(loss)
    return dict(nll=avg,ppl=math.exp(avg),acc=correct/(64*len(loss)),chars=len(loss)*64)

def add(row,tag,res):
    row.update({tag+'_'+k:v for k,v in res.items()})

def csvout(name, records):
    with (out/name).open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

opt = torch.optim.AdamW(net.parameters(),lr=7.5e-5,betas=(.9,.95),weight_decay=.10)
states, before, hist = {}, {}, []
best, best_loss, stale = 0, math.inf, 0
for step in range(steps+1):
    lr = 0.
    if step:
        if step in checks:
            before[step] = snapshot()
        lr = 7.5e-5 * (step/8 if step<=8 else .55+.45*math.cos(math.pi*(step-8)/(steps-8)))
        opt.param_groups[0]['lr'] = lr
        z = torch.cat([train[(step-1)*batch:step*batch],replay[(step-1)*8:step*8]])
        opt.zero_grad(set_to_none=True)
        net.train()
        _,loss=net(z[:,:64],z[:,1:].contiguous())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    if step not in checks:
        continue
    row = dict(seed=seed,step=step,lr=lr,base_sha=pin['state_sha256'],marlowe_seen=step*batch*64)
    states[step] = snapshot()
    for tag,ds in [('train_panel',panel),('val',val),('sh_val',sh_val)]:
        add(row,tag,score(ds))
    if step == 0:
        limit = 1.01*row['sh_val_ppl']
    eligible = row['sh_val_ppl']<=limit
    if eligible and row['val_nll'] < best_loss:
        best,best_loss,stale = step,row['val_nll'],0
    elif step>=32:
        stale+=1
    row.update(eligible=eligible,best_so_far=best)
    hist.append(row)
    print('VALIDATION',step,round(row['val_ppl'],5),round(row['sh_val_ppl'],5),best,flush=True)
    if stale >= 3:
        break

locked = dict(seed=seed,base_pin=pin,selected=best,last=step,max_steps=steps,
              sh_val_limit=limit,params=sum(t.numel() for t in net.parameters()),
              shakespeare_sha=sha(home/'input.txt'),validation_nll=best_loss,
              train_sha=sha(Path('train.txt')),validation_sha=sha(Path('val.txt')))
(out/'lock.json').write_text(json.dumps(locked,indent=2))
print('LOCKED',seed,best,flush=True)
torch.save(dict(state=states[best],config=config,chars=chars,**locked),out/'selected.pt')
torch.save(dict(states=states,before=before,seed=seed),out/'trace.pt')
# Test and training scores are read retrospectively, after the immutable selection.
test = windows(Path('test.txt').read_text())
sh_test = windows(raw[b:])
train_ref = shuffle(sh_train)[:512]
bywindow = []
for row in hist:
    t = row['step']
    net.load_state_dict(states[t],strict=True)
    row['selected'] = int(t==best)
    for tag,ds in [('test',test),('sh_test',sh_test),('sh_train_panel',train_ref)]:
        per = []
        add(row,tag,score(ds,per))
        if t in {0,best} and tag in {'test','sh_test'}:
            bywindow.extend(dict(seed=seed,step=t,dataset=tag,window=i,nll=v) for i,v in enumerate(per))
    if t:
        add(row,'train_seen',score(train[:t*batch]))
    else:
        add(row,'train_seen',dict(nll='',ppl='',acc='',chars=0))
    if t in {0,best}:
        add(row,'train_all',score(train[:steps*batch]))
    else:
        add(row,'train_all',dict(nll='',ppl='',acc='',chars=steps*batch*64))
    print('SCORED',t,row['test_ppl'],row['sh_test_ppl'],flush=True)
csvout('history.csv',hist)
csvout('windows.csv',bywindow)
sample = []
for t in sorted({0,best}):
    net.load_state_dict(states[t])
    net.eval()
    torch.manual_seed(4512)
    prompt = 'Enter the King.\n'
    ids = torch.tensor([[vocab[c] for c in prompt]])
    s = net.generate(ids,240,temperature=.8)[0]
    sample.append('Step '+str(t)+'\n'+''.join(chars[int(i)] for i in s))
(out/'sample.txt').write_text('\n\n'.join(sample))
