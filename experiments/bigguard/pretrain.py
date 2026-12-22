"""Train from scratch in resumable stages. Language model selection uses validation only."""
import argparse,hashlib,io,json,math,os,time,zipfile,sys,csv
from pathlib import Path
import torch,requests
from torch.nn import functional as F
from model import Model,CONFIG,T,V

SEED=1340
STEPS=7500
BATCH=32
PEAK=.0006
WARMUP=150
EVAL=250
REF='5703e5f10c2551ee6164fad7498c0162216ddc1d'
SRC='short_test_adamw_graft/experiments/2026-11-24_five_seeds/experiment_inputs.zip'
EXPECTED='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
BASE=Path('base')
RUN=Path('run')
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def prepare():
    headers={'Accept':'application/vnd.github.raw+json'}
    if os.getenv('GH_TOKEN'): headers['Authorization']='Bearer '+os.environ['GH_TOKEN']
    for i in range(4):
        try:
            r=requests.get(f'https://api.github.com/repos/CalculatedContent/rg_optimizers/contents/{SRC}?ref={REF}',headers=headers,timeout=90)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as f: raw=f.read('data/input.txt')
            assert hashlib.sha256(raw).hexdigest()==EXPECTED
            BASE.mkdir(exist_ok=True)
            (BASE/'input.txt').write_bytes(raw)
            return
        except Exception:
            if i==3: raise
            time.sleep(2**i)

def lr(n):
    if n<=WARMUP:return PEAK*n/WARMUP
    progress=(n-WARMUP)/(STEPS-WARMUP)
    return PEAK*(.1+.45*(1.+math.cos(math.pi*progress)))

@torch.no_grad()
def validation(net,seq):
    net.eval()
    total=0.
    n=(len(seq)-1)//T*T
    for a,b in zip(seq[:n].view(-1,T).split(BATCH),seq[1:n+1].view(-1,T).split(BATCH)):
        total+=F.cross_entropy(net(a).reshape(-1,V),b.reshape(-1),reduction='sum').item()
    net.train()
    return total/n

def save_weights(net,p):
    tmp=p.with_suffix('.part')
    torch.save(net.state_dict(),tmp)
    tmp.replace(p)

def train(start,end):
    RUN.mkdir(exist_ok=True)
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    g=torch.Generator().manual_seed(SEED+10)
    inp=BASE/'input.txt'
    assert sha(inp)==EXPECTED
    raw=inp.read_text(encoding='utf8')
    table={ch:i for i,ch in enumerate(sorted(set(raw)))}
    assert len(raw)==1115394 and len(table)==V
    seq=torch.tensor([table[c] for c in raw],dtype=torch.long)
    a,b=int(.90*len(raw)),int(.95*len(raw))
    trainset,val=seq[:a],seq[a:b]
    model=Model()
    decay=[p for p in model.parameters() if p.ndim>=2]
    norms=[p for p in model.parameters() if p.ndim<2]
    opt=torch.optim.AdamW([{'params':decay,'weight_decay':.1},{'params':norms,'weight_decay':0.}],
                            lr=PEAK,betas=(.9,.99),fused=True)
    best=BASE/'best.pt'
    manifest=BASE/'manifest.json'
    progress=RUN/'latest.pt'
    log=BASE/'history.csv'
    if start:
        assert sha(progress)==(RUN/'latest.sha256').read_text().strip()
        ck=torch.load(progress,map_location='cpu',weights_only=True)
        m=json.loads(manifest.read_text())
        assert ck['step']==start==m['trained_steps'] and m['sha256']==sha(best) and m['seed']==SEED
        assert m['config']==CONFIG and m['input_sha256']==EXPECTED and m['validation_ppl']==math.exp(ck['best_loss'])
        model.load_state_dict(ck['state'],strict=True)
        opt.load_state_dict(ck['opt'])
        g.set_state(ck['generator'])
        torch.set_rng_state(ck['cpu_rng'])
        best_loss=ck['best_loss']
        best_step=m['step']
        del ck
    else:
        assert not log.exists()
        best_loss=math.inf
        best_step=None
        # Check causality with different suffixes.
        with torch.no_grad():
            example=trainset[:T].reshape(1,T).repeat(2,1)
            example[1,32:]=(example[1,32:]+1)%V
            scores=model(example)
            torch.testing.assert_close(scores[0,:32],scores[1,:32],atol=3e-5,rtol=3e-5)
        initial=validation(model,val)
        print('START',CONFIG,'seed',SEED,'validation PPL',math.exp(initial),flush=True)
        with log.open('w') as f:
            writer=csv.writer(f)
            writer.writerow(['step','tokens','learning_rate','train_nll','validation_nll','validation_ppl','best_step','best_ppl'])
            writer.writerow([0,0,0,'',initial,math.exp(initial),'',''])
    assert start<end<=STEPS
    loss_sum=0.
    count=0
    last=time.monotonic()
    started=last
    print('RUN',start,end,'threads',torch.get_num_threads(),flush=True)
    for step in range(start+1,end+1):
        pos=torch.randint(0,len(trainset)-T,(BATCH,1),generator=g)+torch.arange(T)
        x,y=trainset[pos],trainset[pos+1]
        for group in opt.param_groups:group['lr']=lr(step)
        opt.zero_grad(set_to_none=True)
        logits=model(x)
        loss=F.cross_entropy(logits.view(-1,V),y.reshape(-1))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        loss_sum+=loss.item()
        count+=1
        if step<=3 or step%50==0:
            print('STEP',step,round(loss.item(),5),round(grad.item(),3),round(time.monotonic()-started,1),flush=True)
        if step==end or step%EVAL==0:
            seconds=time.monotonic()-last
            value=validation(model,val)
            assert math.isfinite(value)
            if value<best_loss:
                best_loss,best_step=value,step
                save_weights(model,best)
            with log.open('a') as f:
                csv.writer(f).writerow([step,step*BATCH*T,lr(step),loss_sum/count,value,math.exp(value),best_step,math.exp(best_loss)])
            print('VALID',step,'perplexity',math.exp(value),'best',best_step,'seconds per update',seconds/count,flush=True)
            count=0
            loss_sum=0.
            last=time.monotonic()
    train_seconds=time.monotonic()-started
    if end<STEPS:
        torch.save(dict(step=end,state=model.state_dict(),opt=opt.state_dict(),
                        generator=g.get_state(),cpu_rng=torch.get_rng_state(),best_loss=best_loss),progress)
        (RUN/'latest.sha256').write_text(sha(progress))
    else:
        save_weights(model,BASE/'final.pt')
    model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True))
    assert abs(validation(model,val)-best_loss)<1e-4
    m=dict(seed=SEED,config=CONFIG,parameters=sum(p.numel() for p in model.parameters()),
           optimizer='AdamW',peak_lr=PEAK,warmup=WARMUP,weight_decay=.1,betas=[.9,.99],batch=BATCH,
           sha256=sha(best),input_sha256=sha(inp),step=best_step,validation_ppl=math.exp(best_loss),
           run_id=os.getenv('GITHUB_RUN_ID'),commit=os.getenv('GITHUB_SHA'),trained_steps=end,
           tokens=end*BATCH*T,segment_seconds=train_seconds,torch=str(torch.__version__))
    if end==STEPS:m['final_sha256']=sha(BASE/'final.pt')
    manifest.write_text(json.dumps(m,indent=2))
    Path('stage.json').write_text(json.dumps(m,indent=2))
    print('VERIFIED',m,flush=True)
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print(f"AdamW finished step {end:,} of {STEPS:,} ({m['tokens']:,} characters). Best validation perplexity {m['validation_ppl']:.4f} at step {best_step:,}.",file=f)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:train(int(sys.argv[1]),int(sys.argv[2]))
