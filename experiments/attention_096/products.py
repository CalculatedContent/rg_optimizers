"""QK and VO only. CPU Slope-MP on the compact squared spectrum from WeightWatcher 0.9.6."""
import csv, hashlib, io, json, math, os, re, struct, sys, time, zipfile, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import requests
import numpy as np
import pandas as pd
import weightwatcher as ww
from weightwatcher.attention import WWSyntheticLayer
from weightwatcher.constants import DEFAULT_PARAMS, FRAMEWORK
from weightwatcher.WW_sharp_mp import fit_sharp_mp
assert ww.__version__=='0.9.6'
cfg=dict(DEFAULT_PARAMS,attention_blocks=True,attention_spectrum='squared',attention_full_product=False,enable_stats=False)
watch=ww.WeightWatcher()
def sha(b):
    return hashlib.sha256(b).hexdigest()
def grab(url,lo=None,hi=None,revision=None,digest=None):
    for trial in range(5):
        try:
            hd={'Range':f'bytes={lo}-{hi}'} if lo is not None else {}
            with requests.get(url,headers=hd,timeout=(30,150),stream=True) as r:
                if r.status_code==429:
                    time.sleep(max(65,int(r.headers.get('Retry-After',0))+3))
                    continue
                r.raise_for_status()
                if lo is not None:
                    assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {lo}-{hi}/')
                    hdr=[x.headers for x in [*r.history,r]]
                    assert any(x.get('X-Repo-Commit')==revision for x in hdr)
                    assert any(x.get('X-Linked-Etag','').strip('"')==digest for x in hdr)
                data=r.content
                if lo is not None:assert len(data)==hi-lo+1
                return data
        except (requests.RequestException, AssertionError,KeyError):
            if trial==4:raise
            time.sleep(3*2**trial)
    raise OSError('Download failed after backoff')
def parse(r,buf):
    n=struct.unpack('<Q',buf[:8])[0]+8
    assert 8<n<=len(buf)
    tab=json.loads(buf[8:n]);blocks={}
    for k,t in tab.items():
        m=re.fullmatch(r'(?:model|pico_decoder)\.layers\.(\d+)\.(?:self_attn|attention)\.([kqvo])_proj\.weight',k)
        if m:blocks.setdefault(int(m[1]),{})[m[2]]=t
    assert set(blocks)==set(range(r['layers']))
    offsets={}
    for b,proj in blocks.items():
        assert set(proj)==set('koqv')
        off={}
        for k,t in proj.items():
            h=r['heads'] if k in 'oq' else r['kv_heads'];d=r['hd'];w=r['width']
            assert t['shape']==[h*d,w] and t['dtype'] in ('BF16','F32')
            lo,hi=t['data_offsets']; assert hi-lo==(4 if t['dtype']=='F32' else 2)*h*d*w
            off[k]=(n+lo,n+hi,t['dtype'])
        left=min(x[0] for x in off.values());right=max(x[1] for x in off.values())
        assert right-left<=sum(x[1]-x[0] for x in off.values())+1048576
        offsets[b]=(left,right,off)
    return offsets
def fit(vec):
    if vec.size<12 or vec.sum()<=0:
        return dict(alpha=None,raw_alpha=None,k=0,posterior_k=0,tail_ks=None,converged=False,at_bound=False,valid=False,eligible=0,error='insufficient spectrum')
    f=fit_sharp_mp(vec,(len(vec),)*2,backend='cpu')
    ok=bool(f['converged'] and np.isfinite(f['alpha']) and f['alpha']>1 and np.isfinite(f['tail_ks']) and f['k']>0)
    return dict(alpha=f['alpha'] if ok and f['k']>=2 else None,raw_alpha=f['alpha'],k=f['k'],posterior_k=f['posterior_k'],tail_ks=f['tail_ks'],converged=bool(f['converged']),at_bound=bool(f['alpha_at_bound']),valid=ok,eligible=int(ok and f['k']>=2),error='')
def calc(r,b,layout,raw):
    lo,hi,off=layout
    assert len(raw)==hi-lo
    width,dim,heads,nkv=r['width'],r['hd'],r['heads'],r['kv_heads']
    assert heads*dim==width and heads%nkv==0
    mats={}
    for k,(a,z,dt) in off.items():
        y=memoryview(raw)[a-lo:z-lo]
        x=np.frombuffer(y,'<f4') if dt=='F32' else (np.frombuffer(y,'<u2').astype('<u4')<<16).view('<f4')
        x=x.reshape((-1,width))
        if k=='o':x=x.T
        assert np.isfinite(x).all()
        mats[k]=x.reshape((-1,dim,width))
    block=SimpleNamespace(block_id=b,name=f'layers.{b}.attn',width=width,head_dim=dim,num_heads=heads,num_kv_heads=nkv)
    block.load_pair=lambda p,h:(mats[p[0].lower()][h].T,mats[p[1].lower()][h//(heads//nkv)])
    rows=[]
    for h in range(heads):
        for p in ['QK','OV']:
            layer=WWSyntheticLayer(block,h,p,0,FRAMEWORK.PYSTATEDICT,cfg)
            layer.materialize(block);watch.apply_esd(layer,cfg)
            vec=layer.evals[::-1].clip(0); assert len(vec)==dim and np.isfinite(vec).all()
            q=vec[vec>0]/vec.sum();rank=float(np.exp(-q@np.log(q))) if len(q) else float('nan')
            rows.append(dict(id=r['id'],pair='VO' if p=='OV' else p,block=b,head=h,kv=h//(heads//nkv),hd=dim,effective_rank=rank,**fit(vec)))
    return rows
def process(r,out,threads=3):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assert re.fullmatch('[a-f0-9]{40}',r['revision']) and re.fullmatch('[a-f0-9]{64}',r['sha'])
    assert re.fullmatch(r'(?:(?:jkminder|pico-lm|open-sci)/[a-zA-Z0-9_.-]+|HuggingFaceTB/SmolLM2-(?:135M|360M)-intermediate-checkpoints)',r['repo'])
    url='https://huggingface.co/'+r['repo']+'/resolve/'+r['revision']+'/model.safetensors'
    def load(lo,hi):
        return grab(url,lo,hi-1,r['revision'],r['sha'])
    idx=parse(r,load(0,131072))
    def one(b):
        dst=out/(r['id']+f'_{b}.parquet')
        if dst.exists():return pd.read_parquet(dst)
        a,z,_=idx[b];raw=load(a,z)
        df=pd.DataFrame(calc(r,b,idx[b],raw))
        df['range_sha256']=sha(raw);df['revision']=r['revision'];df['ww_version']='0.9.6'
        df.to_parquet(dst.with_suffix('.temp'),index=False);dst.with_suffix('.temp').replace(dst)
        return df
    requested=r.get('missing',list(range(len(idx))))
    assert requested and set(requested)<=set(idx) and len(requested)==len(set(requested))
    with ThreadPoolExecutor(threads) as pool:
        data=pd.concat(pool.map(one,requested),ignore_index=True)
    assert len(data)==2*r['heads']*len(requested) and not data.duplicated(['id','pair','block','head']).any()
    assert data.revision.eq(r['revision']).all()
    return data
def minder_spec(row):
    depth=int(row['depth'])
    return dict(id=f"minder_{row['index']}",repo=row['repo'],revision=row['sha'],sha=row['weights'][0]['lfs'],width=depth*64,hd=128,heads=depth//2,kv_heads=depth//2,layers=depth)
def native(row,buf):
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        sums={k:v for v,k in (line.split() for line in z.read('SHA256SUMS').decode().splitlines())}
        for name in ['metrics.parquet','record.json']:assert sha(z.read(name))==sums[name]
        rec=json.loads(z.read('record.json'));ck=rec['checkpoint']
        assert rec['preflight']=='passed' and all(ck[k]==v for k,v in row.items())
        assert ck['weight_files_sha256']['model.safetensors']==row['weights'][0]['lfs']
        ppl=rec['scores']['test']['ppl'];assert np.isfinite(ppl) and ppl>0
        frame=pd.read_parquet(io.BytesIO(z.read('metrics.parquet')))
        assert len(frame)==rec['rows']==2*(7*row['depth']+3)
        assert frame.ww_scope.eq('native').all() and set(frame.ww_estimator)=={'MLE','Slope-MP'}
        return frame,ppl
def attach(frame,h):
    # Keep original estimator rows at their original granularity.
    df=frame.copy()
    for pair in ('QK','VO'):
        keep=h[(h.pair==pair)&(h.eligible==1)]
        summed=keep.assign(walpha=keep.effective_rank*keep.alpha).groupby('block')[['effective_rank','walpha']].sum()
        avg=summed.walpha/summed.effective_rank
        df['ww096_'+pair+'_alpha_erank']=df.ww_block.map(avg)
        df['ww096_'+pair+'_n']=df.ww_block.map(keep.groupby('block').size()).where(df.ww_block>=0).astype('Int64')
    assert df[frame.columns].equals(frame)
    return df
def merge_minder(row,buf,p):
    original,ppl=native(row,buf)
    original['ww096_checkpoint']=minder_spec(row)['id']
    merged=attach(original,p)
    for df in [p,merged]:
        df['source_index']=row['index'];df['source_model']=row['model'];df['source_phase']=row['phase']
        df['source_step']=row['step'];df['source_revision']=row['sha'];df['source_test_ppl']=ppl
    return merged
