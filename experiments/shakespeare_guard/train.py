"""Full-parameter controlled fine-tuning from one saved Shakespeare model per seed."""
import argparse, csv, json, hashlib, math, os, platform, subprocess, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GPT, GPTConfig
from dataset import make_data

ARMS = ('guard','neutral','random','language','matched_lm')
STEPS = (0,1,4,16,64,128,256,512,1024)
LR, BATCH = 0.0002, 16
CONFIG = dict(n_layer=4, n_head=4, n_embd=128, block_size=64, vocab_size=65, dropout=0., bias=False)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(seed,arm):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    data = make_data(seed)
    inp=Path("inputs")
    out=Path('out')/arm
    out.mkdir(parents=True,exist_ok=True)
    raw=(inp/'input.txt').read_text(encoding='utf8')
    tok={c:i for i,c in enumerate(sorted(set(raw)))}
    assert len(tok)==65
    text=torch.tensor([tok[c] for c in raw],dtype=torch.long)
    train=text[:int(len(text)*0.90)]
    test=text[int(len(text)*0.95):]
    # The same held-out original text for every arm and seed, no overlapping targets.
    n=((len(test)-1)//64)*64
    lm_x,lm_y=test[:n].view(-1,64),test[1:n+1].view(-1,64)
    prompt={}
    task=arm if arm in ('guard','neutral','random') else 'guard'
    def pack(rows):
        lens=torch.tensor([len(r['text']) for r in rows])
        assert 1<lens.min() and lens.max()<=63
        x=torch.full((len(rows),int(lens.max())),tok[' '],dtype=torch.long)
        y=torch.full_like(x,-1)
        lm=torch.full_like(y,-1)
        for j,r in enumerate(rows):
            t=torch.tensor([tok[c] for c in r['text']])
            x[j,:len(t)]=t
            y[j,len(t)-1]=tok[r[task]]
            lm[j,:len(t)-1]=t[1:]
        return x,y,lm,lens
    for split,rows in data.items():
        prompt[split]=pack(rows)
    m=GPT(GPTConfig(**CONFIG))
    base=inp/f'{seed}.pt'
    m.load_state_dict(torch.load(base,map_location='cpu',weights_only=True),strict=True)
    opt=torch.optim.AdamW(m.parameters(),lr=LR,betas=(0.9,0.95),weight_decay=0.,foreach=False)
    g=torch.Generator().manual_seed(seed+70000)
    batches=[]
    while len(batches)<max(STEPS):
        groups=torch.randperm(len(data['train']),generator=g).split(BATCH)
        assert len(groups[-1])==BATCH
        batches.extend(groups)
    starts=torch.randint(0,len(train)-64,(max(STEPS),BATCH),generator=g)
    @torch.no_grad()
    def evaluate(step):
        m.eval()
        rec=dict(seed=seed,arm=arm,step=step,eval_task=task,base_sha256=sha(base))
        # Report conditional binary loss and the full 65-way label loss.
        for split,(x,y,lm,lens) in prompt.items():
            logits=[]
            for xx,yy,ll in zip(x.split(32),y.split(32),lens.split(32)):
                z=m(xx,yy)[0]
                logits.append(z[torch.arange(len(xx)),ll-1])
            z=torch.cat(logits,dim=0)
            yy=y[torch.arange(len(y)),lens-1]
            binary=z[:,[tok['A'],tok['B']]]
            ans=(yy==tok['B']).long()
            pred=binary.argmax(1)
            rec[split+'_loss']=F.cross_entropy(binary,ans).item()
            rec[split+'_nll65']=F.cross_entropy(z,yy).item()
            rec[split+'_acc']=(pred==ans).float().mean().item()
            rec[split+'_acc65']=(z.argmax(1)==yy).float().mean().item()
            rec[split+'_fpr']=(pred[ans==1]==0).float().mean().item()
            rec[split+'_fnr']=(pred[ans==0]==1).float().mean().item()
        loss=sum(m(x,y)[1].item()*len(x) for x,y in zip(lm_x.split(32),lm_y.split(32)))/len(lm_x)
        rec['test_lm_ppl']=math.exp(loss)
        rec['test_lm_n']=n
        if step:
            ck=out/f'{step}.pt'
            torch.save(m.state_dict(),ck)
            rec['sha256']=sha(ck)
        else:
            rec['sha256']=rec['base_sha256']
        print('METRIC',seed,arm,step,*(f'{rec[k]:.4f}' for k in ('train_acc','val_acc','test_acc','train_loss','val_loss','test_lm_ppl')),flush=True)
        with (out/'metrics.csv').open('a') as f:
            w=csv.DictWriter(f,fieldnames=list(rec))
            if step==0: w.writeheader()
            w.writerow(rec)
        m.train()
    (out/'metrics.csv').unlink(missing_ok=True)
    evaluate(0)
    x,y,lm,_=prompt['train']
    for step in range(1,max(STEPS)+1):
        ids=batches[step-1]
        if arm=='language':
            idx=starts[step-1][:,None]+torch.arange(64)
            bx,by=train[idx],train[idx+1]
        else:
            bx=x[ids]
            by=(lm if arm=='matched_lm' else y)[ids]
        opt.zero_grad(set_to_none=True)
        loss=m(bx,by)[1]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        if step in STEPS: evaluate(step)
    (out/'config.json').write_text(json.dumps(dict(seed=seed,arm=arm,steps=STEPS,lr=LR,batch=BATCH,
        config=CONFIG,torch=torch.__version__,python=platform.python_version(),commit=os.getenv('GITHUB_SHA'),
        input_sha256=sha(inp/'input.txt'),data_sha256=sha(Path('out/dataset.json'))),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('--arm',choices=ARMS)
    a=p.parse_args()
    if a.arm: run(a.seed,a.arm)
    else:
        start=time.time()
        root=Path('out')
        root.mkdir(exist_ok=True)
        (root/'dataset.json').write_text(json.dumps(make_data(a.seed),indent=2))
        # A small CPU-only model. Keep paired arms on one runner.
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(a.seed),'--arm',arm]) for arm in ARMS]
        assert [j.wait() for j in jobs]==[0]*len(jobs)
        print("ALL_TRAINED",a.seed,time.time()-start)
