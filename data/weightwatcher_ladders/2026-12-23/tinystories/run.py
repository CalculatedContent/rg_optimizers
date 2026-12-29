"""Run from this directory with the original ladder package on PYTHONPATH."""
import hashlib, io, math, re, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

sizes = ['1M','3M','8M','1Layer-21M','28M','33M','2Layers-33M']
models = {group+s:'roneneldan/TinyStories-'+prefix+s
          for group,prefix in [('base-', ''),('instruct-', 'Instruct-')] for s in sizes}
models['instruct-1Layer-21M']='roneneldan/TinyStories-Instuct-1Layer-21M'

def measure(uid):
    import torch
    import pyarrow.parquet as pq
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ladder import probes, metrics
    repo=models[uid]
    rev=model_info(repo).sha
    tokrepo='EleutherAI/gpt-neo-125M'
    tokrev=model_info(tokrepo).sha
    tok=AutoTokenizer.from_pretrained(tokrepo,revision=tokrev)
    model=AutoModelForCausalLM.from_pretrained(repo,revision=rev,weights_only=True).float().eval()
    assert model.config.model_type=='gpt_neo'
    out=Path('results')/uid
    out.mkdir(exist_ok=True,parents=True)
    cache=Path(tempfile.mkdtemp())
    meta=dict(uid=uid,repo=repo,revision=rev,tokenizer=tokrepo,tokenizer_revision=tokrev,
              ww=metrics.WW_SHA,parameters=sum(p.numel() for p in model.parameters()))
    torch.set_num_threads(3)
    for split in ['test','validation','train']:
        data=probes.download(split,cache)
        assert hashlib.sha256(data).hexdigest()==probes.DIGESTS[split]
        ids=tok.encode('\n\n'.join(pq.read_table(io.BytesIO(data),columns=['text']).column(0).to_pylist()),add_special_tokens=False)
        ctx=probes.CTX
        starts=np.linspace(0,len(ids)-1-ctx,probes.WINDOWS,dtype=int)
        total=correct=count=0
        with torch.inference_mode():
            for i in starts:
                x=torch.tensor(ids[i:i+ctx+1])
                logits=model(x[None,:-1],use_cache=False).logits[0]
                total+=torch.nn.functional.cross_entropy(logits,x[1:],reduction='none').double().sum().item()
                correct+=(logits.argmax(-1)==x[1:]).sum().item()
                count+=ctx
        assert count==16384 and math.isfinite(total)
        meta.update({split+'_ppl':math.exp(total/count),split+'_accuracy':correct/count,split+'_targets':count})
    print(meta,flush=True)
    torch.set_num_threads(1)
    rows=[]
    for name,param in model.state_dict().items():
        if param.ndim!=2 or not name.endswith('weight'):
            continue
        m=re.search(r'\.h\.(\d+)\.',name)
        role=name.split('.')[-2]
        role={'k_proj':'K','q_proj':'Q','v_proj':'V'}.get(role,role)
        w=param.contiguous().numpy().copy()
        seed=int(hashlib.sha256(name.encode()).hexdigest()[:8],16)
        with tempfile.TemporaryDirectory() as tmp:
            pair=metrics.analyze_matrix(name,w,tmp,seed)
        for tag,row in pair.items():
            rows.append(dict(row,uid=uid,matrix_id=name,block=int(m[1]) if m else None,role=role,
                             kind='raw',estimator=tag,weight_sha256=hashlib.sha256(w.tobytes()).hexdigest()))
    df=pd.DataFrame(rows)
    df.to_csv(out/'matrices.csv.xz',index=False)
    pd.DataFrame([meta]).to_csv(out/'checkpoint.csv',index=False)
    assert not df.duplicated(['matrix_id','estimator']).any()
    for role in ['K','Q']:
        assert len(df[df.role==role])==2*model.config.num_layers
    assert df.analysis_complete.all(),df.loc[~df.analysis_complete,['matrix_id','analysis_error']]

def report():
    import matplotlib.pyplot as plt
    records=[]
    for uid in models:
        path=Path('results')/uid
        if not (path/'matrices.csv.xz').exists():
            continue
        df=pd.read_csv(path/'matrices.csv.xz')
        meta=pd.read_csv(path/'checkpoint.csv').iloc[0]
        for est,g in df.groupby('estimator'):
            for label,mask in [('Keys',g.role=='K'),('Queries',g.role=='Q'),('K + Q',g.role.isin(['K','Q'])),('Whole model',g.kind=='raw')]:
                h=g[mask & g.fit_ok]
                a=np.average(h.alpha,weights=h.num_pl_spikes/h.N) if len(h) else np.nan
                records.append([uid,meta.test_ppl,est,label,len(h),mask.sum(),a])
    table=pd.DataFrame(records,columns=['uid','test_ppl','estimator','scope','valid','total','weighted_alpha'])
    table.to_csv('alpha_vs_perplexity.csv',index=False)
    for est in ['slope_mp','mle']:
        fig,axes=plt.subplots(2,4,figsize=(18,8),layout='constrained')
        for axis,(group,scope) in zip(axes.flat,[(g,s) for g in ['base','instruct'] for s in ['Keys','Queries','K + Q','Whole model']]):
            points=table[(table.estimator==est)&(table.scope==scope)&table.uid.str.startswith(group)]
            axis.set(title=group.title()+' · '+scope,xlabel='WikiText-2 test perplexity',ylabel='Weighted α')
            axis.axhline(2,color='gray',ls=':')
            for r in points.itertuples():
                axis.scatter(r.test_ppl,r.weighted_alpha)
                axis.annotate(r.uid.split('-',1)[1],(r.test_ppl,r.weighted_alpha),xytext=(2,4),textcoords='offset points',fontsize=8)
            axis.margins(.22)
        fig.suptitle('TinyStories · '+est+' · k/N weighting')
        fig.savefig(est+'.png',dpi=145)
    Path('README.md').write_text('# TinyStories\n\n'+str(table.uid.nunique())+' of 14 checkpoints have tables. Check analysis_complete and fit_ok per matrix. Each valid fit receives weight k/N. Whole-model means count each original 2D weight entry once. WikiText-2 uses 16 windows of 1024 targets per split. Revisions and hashes identify source weights.\n\n[Values](alpha_vs_perplexity.csv)\n\n![Slope-MP](slope_mp.png)\n\n![MLE](mle.png)\n')
if __name__=='__main__':
    report() if sys.argv[1]=='report' else measure(sys.argv[1])
