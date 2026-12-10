"""Controlled CPU reproduction of the all-layer MNIST learning-rate grid in
charlesmartin14/SETOL_experiments at 956b30540b013c34feafc2ffa7bf03859a2d394e.
Use independent, explicitly recorded seeds and freeze a split before evaluation.
"""
import os,sys,gzip,hashlib,urllib.request,json,random,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

URL='https://raw.githubusercontent.com/fgnt/mnist/ae608a02b796c9ee908c082585a5f006fe05258e/'
NAMES={'train-images-idx3-ubyte.gz':'f68b3c2dcbeaaa9fbdd348bbdeb94873',
       'train-labels-idx1-ubyte.gz':'d53e105ee54ea40749a09fcbcd1e9432',
       't10k-images-idx3-ubyte.gz':'9fb629c4189551a2d022fa330f9573f3',
       't10k-labels-idx1-ubyte.gz':'ec29112dd5afa0611ce80d1b7f02629c'}
def obtain():
    Path('mnist').mkdir(exist_ok=True)
    for name,digest in NAMES.items():
        p=Path('mnist')/name
        for base in (URL,'https://storage.googleapis.com/cvdf-datasets/mnist/','https://ossci-datasets.s3.amazonaws.com/mnist/'):
            try:
                if p.is_file() and hashlib.md5(p.read_bytes()).hexdigest()==digest:break
                data=urllib.request.urlopen(base+name,timeout=45).read()
                if hashlib.md5(data).hexdigest()!=digest:continue
                p.write_bytes(data)
                break
            except OSError as e:print(name,e,flush=True)
        assert p.is_file() and hashlib.md5(p.read_bytes()).hexdigest()==digest
def load():
    a=[]
    for name,digest in NAMES.items():
        d=(Path('mnist')/name).read_bytes()
        assert hashlib.md5(d).hexdigest()==digest
        images='images' in name
        x=torch.from_numpy(np.frombuffer(gzip.decompress(d),dtype=np.uint8,offset=16 if images else 8).copy())
        a.append(x.view(-1,784).float()/255 if images else x.long())
    return a
def build():
    net=nn.Sequential(nn.Linear(784,300),nn.ReLU(),nn.Linear(300,100),nn.ReLU(),nn.Linear(100,10))
    for c in net:
        if isinstance(c,nn.Linear):
            nn.init.xavier_normal_(c.weight)
            nn.init.zeros_(c.bias)
    return net
def run(job):
    scale,seed=job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    X,Y,Te,Ty=load()
    val=np.random.permutation(60000)[:6000]
    tr=np.setdiff1d(np.arange(60000),val)
    vx,vy=X[val],Y[val]
    X,Y=X[tr],Y[tr]
    net=build()
    labels=F.one_hot(Y,10).float()
    lr=scale*.01
    opt=torch.optim.SGD(net.parameters(),lr=lr,momentum=0.,weight_decay=0.)
    path=Path('runs')/('LR_'+str(scale))/('seed_'+str(seed))
    path.mkdir(parents=True,exist_ok=True)
    def save(name,e):
        state={k:v.detach().numpy() for k,v in net.state_dict().items()}
        np.savez(path/(name+'.npz'),**state,val=val,epoch=e,seed=seed,lr=lr)
    save('initial',0)
    best=float('inf');counter=0
    now=time.time()
    for e in range(1,1001):
        net.train()
        loss_sum=0.
        for i,ix in enumerate(torch.randperm(54000).split(32)):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(X.index_select(0,ix)),labels.index_select(0,ix))
            loss.backward()
            opt.step()
            loss_sum+=loss.item()
        trend=loss_sum/(i+1)
        assert np.isfinite(trend)
        counter=0 if trend<best-.0001 else counter+1
        if not counter:best=trend
        with torch.no_grad():
            net.eval()
            pv=net(vx)
            pt=net(Te)
            rec=dict(epoch=e,training_loss=trend,val_ce=F.cross_entropy(pv,vy).item(),test_ce=F.cross_entropy(pt,Ty).item(),val_correct=int((pv.argmax(1)==vy).sum()),test_correct=int((pt.argmax(1)==Ty).sum()),patience=counter)
        with (path/'history.jsonl').open('a') as out:print(json.dumps(rec),file=out)
        if e in (1,5,10) or e%20==0 or counter>=3:
            print(scale,seed,rec,round(time.time()-now,2),flush=True)
        if e==1 or e%10==0 or counter>=3 or e==1000:save('final',e)
        if counter>=3:break
    return [scale,seed,e,rec['test_correct']]
if __name__=='__main__':
    obtain()
    if len(sys.argv)>1:
        scale=int(sys.argv[1])
        seeds=list(map(int,sys.argv[2:])) or [0,1,2,3,4]
        with ProcessPoolExecutor(max_workers=min(4,len(seeds))) as p:
            print(list(p.map(run,[(scale,s) for s in seeds])))

