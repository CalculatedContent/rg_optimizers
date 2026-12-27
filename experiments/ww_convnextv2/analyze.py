"""ConvNeXt V2 endpoints. Full-head classification before WeightWatcher."""
import csv, json, math, os, sys, random, io, re, hashlib, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from transformers import ConvNextV2Config, ConvNextV2ForImageClassification, ConvNextImageProcessor
import pyarrow.parquet as pq
from safetensors.torch import load_file
import campaign
import weightwatcher as ww

OUT=Path('out')
OUT.mkdir(exist_ok=True)
NAMES=['atto','tiny']
LABELS=['tench','English springer','cassette player','chain saw','church','French horn','garbage truck','gas pump','golf ball','parachute']
IDS=[0,217,482,491,497,566,569,571,574,701]
assert ww.__version__=='0.9.5' and os.environ['WW_REF']==campaign.WW

def save(file,r):
    file.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')

def sha(path):
    with open(path,'rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()

def pin(repo,kind,names):
    info=HfApi(token=False).repo_info(repo,repo_type=kind,files_metadata=True)
    items={s.rfilename:s for s in info.siblings}
    if not names:
        names=sorted(n for n in items if n.startswith('320px/validation') and n.endswith('.parquet'))
        assert names,sorted(items)[:30]
    paths={}
    for f in names:
        s=items[f]
        paths[f]=dict(size=s.size,lfs=s.lfs.sha256 if s.lfs else None,blob=s.blob_id)
        if f.endswith(('.parquet','.safetensors')):
            assert re.fullmatch('[a-f0-9]{64}',s.lfs.sha256)
    return dict(repo=repo,kind=kind,revision=info.sha,files=paths)

def get(info,name):
    path=Path(hf_hub_download(info['repo'],name,revision=info['revision'],repo_type=info['kind'],token=False))
    expected=info['files'][name]
    assert path.stat().st_size==expected['size']
    if expected['lfs']:
        assert sha(path)==expected['lfs']
    else:
        assert hashlib.sha1(f'blob {path.stat().st_size}\0'.encode()+path.read_bytes()).hexdigest()==expected['blob']
    return path

def freeze():
    plan={'ww':campaign.WW,'code':os.environ['GITHUB_SHA'],'labels':LABELS,'targets':IDS}
    for m in NAMES:
        plan[m]=pin('facebook/convnextv2-'+m+'-1k-224','model',['config.json','preprocessor_config.json','model.safetensors'])
    for repo in ('frgfm/imagenette','ShaomuTan/imagenette'):
        try:
            data=pin(repo,'dataset',[])
            paths=[get(data,n) for n in data['files']]
            tab=pq.read_table([str(p) for p in paths],columns=['image','label'])
            assert len(tab)==3925
            y=tab['label'].to_numpy()
            assert set(y)==set(range(10))
            meta=json.loads(tab.schema.metadata[b'huggingface'])['info']['features']['label']['names']
            assert [v.lower() for v in meta]==[v.lower() for v in LABELS],meta
            break
        except Exception:
            traceback.print_exc()
    else:
        raise ValueError('Could not validate the Imagenette source')
    plan['dataset']=data
    rng=np.random.default_rng(20261227)
    chosen=sorted(int(i) for c in range(10) for i in rng.choice(np.flatnonzero(y==c),100,replace=False))
    rows=[]
    for i in chosen:
        b=tab['image'][i].as_py()['bytes']
        rows.append(dict(row=i,sha256=hashlib.sha256(b).hexdigest(),label=int(y[i]),target=IDS[int(y[i])]))
    pd.DataFrame(rows).to_csv(OUT/'targets.csv',index=False)
    plan['targets_sha256']=sha(OUT/'targets.csv')
    save(OUT/'pins.json',plan)
    print('PINS',plan)

def evaluate(m,folder,plan):
    info=plan[m]
    cfg=ConvNextV2Config.from_json_file(str(get(info,'config.json')))
    assert cfg.num_labels==1000 and len(cfg.depths)==4
    for i,name in zip(IDS,LABELS):
        assert name.lower().replace(' ','') in cfg.id2label[i].lower().replace(' ',''),(i,name,cfg.id2label[i])
    proc=ConvNextImageProcessor.from_json_file(str(get(info,'preprocessor_config.json')))
    print(m,cfg.depths,cfg.hidden_sizes,proc)
    net=ConvNextV2ForImageClassification(cfg)
    weights=load_file(str(get(info,'model.safetensors')),device='cpu')
    net.load_state_dict(weights,strict=True)
    net.eval()
    d=plan['dataset']
    tab=pq.read_table([str(get(d,n)) for n in d['files']],columns=['image','label'])
    assert sha(OUT/'targets.csv')==plan['targets_sha256']
    rows=pd.read_csv(OUT/'targets.csv').to_dict('records')
    assert len(rows)==1000
    torch.set_num_threads(3)
    with torch.inference_mode():
        for start in range(0,len(rows),16):
            part=rows[start:start+16]
            ims=[]
            for row in part:
                b=tab['image'][row['row']].as_py()['bytes']
                assert hashlib.sha256(b).hexdigest()==row['sha256']
                assert IDS[tab['label'][row['row']].as_py()]==row['target']
                ims.append(Image.open(io.BytesIO(b)).convert('RGB'))
            x=proc(images=ims,return_tensors='pt')['pixel_values']
            assert list(x.shape[1:])==[3,224,224]
            logits=net(pixel_values=x).logits
            assert logits.shape==(len(part),1000) and torch.isfinite(logits).all()
            lp=logits.double().log_softmax(dim=1)
            for r,logp in zip(part,lp):
                top=logp.topk(5).indices.tolist()
                r.update(nll=-float(logp[r['target']]),pred=top[0],top5=json.dumps(top),
                         hit1=int(top[0]==r['target']),hit5=int(r['target'] in top))
    df=pd.DataFrame(rows)
    assert df.nll.ge(0).all() and df.hit1.mean()>.05 and df.target.value_counts().eq(100).all()
    df.to_csv(folder/'scores.csv',index=False)
    score=dict(model=m,loss=float(df.nll.mean()),top1=float(df.hit1.mean()),top5=float(df.hit5.mean()),
               n=len(rows),parameters=sum(p.numel() for p in net.parameters()),depths=cfg.depths,
               widths=cfg.hidden_sizes,targets_sha256=plan['targets_sha256'],processor=proc.to_dict())
    save(folder/'evaluation.json',score)
    print('EVALUATED',m,score['top1'],score['top5'],score['loss'])
    torch.set_num_threads(1)
    return net

def describe(name,mod,depths):
    x=re.search(r'stages\.(\d+)\.layers\.(\d+)\.(.+)$',name)
    if x:
        stage,layer,leaf=x.groups()
        stage,layer=int(stage),int(layer)
        role={'pwconv1':'expand','pwconv2':'contract','dwconv':'depthwise'}[leaf]
        return stage+1,layer,sum(depths[:stage])+layer,role
    if 'downsampling' in name:
        return int(re.search(r'stages\.(\d+)',name)[1])+1,-1,-1,'downsample'
    if 'embeddings' in name:return 1,-1,-1,'stem'
    if name=='classifier':return 5,-1,-1,'classifier'
    raise ValueError(name)

def pooled(mod,b,role):
    seed=int(hashlib.sha256(f'{b}/{role}'.encode()).hexdigest()[:8],16)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    layer=torch.nn.Conv2d(mod.in_channels,mod.out_channels,mod.kernel_size,groups=mod.groups,bias=False,device='meta')
    layer.weight=torch.nn.Parameter(mod.weight.detach().cpu().double().clone(),requires_grad=False)
    a=ww.WeightWatcher(model=torch.nn.Sequential(layer)).analyze(
        pl_package=list(campaign.EST.values()),all_prefixes=True,ERG=True,traps=True,pool=True,
        svd_method='accurate',min_evals=1,max_evals=100000,max_N=100000,fix_fingers=False,plot=False,savefig=False)
    dim=min(mod.weight.shape[:2])*math.prod(mod.kernel_size)
    return campaign.fit_rows(a,b,role,seed,dim)

def analyze(m):
    folder=OUT/m
    folder.mkdir(exist_ok=True)
    plan=json.loads((OUT/'pins.json').read_text())
    net=evaluate(m,folder,plan)
    layers=[]
    for name,mod in net.named_modules():
        if isinstance(mod,(torch.nn.Conv2d,torch.nn.Linear)):
            layers.append((name,mod,*describe(name,mod,net.config.depths)))
    assert len(layers)==sum(net.config.depths)*3+5
    assert {n for n,p in net.named_parameters() if sum(k>1 for k in p.shape)>=2}=={n+'.weight' for n,*_ in layers}
    pd.DataFrame([dict(name=n,shape=str(list(w.shape)),elements=w.numel(),
                    kind='matrix' if sum(k>1 for k in w.shape)>=2 else 'bias or channel vector')
                  for n,w in net.named_parameters()]).to_csv(folder/'inventory.csv',index=False)
    frames=[]
    for i,(n,mod,s,j,b,role) in enumerate(layers):
        conv=isinstance(mod,torch.nn.Conv2d)
        for view in (['pooled','unfolded'] if conv else ['linear']):
            try:
                if view=='pooled':df=pooled(mod,i,role)
                else:df=campaign.fit(mod.weight.detach().flatten(1),i,role)
            except Exception as e:
                traceback.print_exc()
                df=pd.DataFrame([dict(ww_estimator=est,status='failed',alpha=np.nan,ww_error=repr(e)[:240]) for est in campaign.EST])
            frames.append(df.assign(model=m,stage=s,stage_block=j,block=b,role=role,view=view,
                module=n,shape=json.dumps(list(mod.weight.shape)),weight_count=mod.weight.numel(),layer_order=i))
    df=pd.concat(frames,ignore_index=True)
    assert len(df)==2*(4*sum(net.config.depths)+9)
    df.to_csv(folder/'matrices.csv',index=False)
    print('COVERAGE',m,df.groupby(['view','ww_estimator','status']).size().to_string())
    assert df[df['view']=='linear'].groupby('ww_estimator').alpha.max().min()>1

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:analyze(sys.argv[1])
