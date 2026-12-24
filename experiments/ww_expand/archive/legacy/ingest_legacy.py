"""Rebuild legacy.csv.gz from archived measurements. See LEGACY.md for source paths."""
from pathlib import Path
import argparse, gzip, hashlib, json, zipfile
import numpy as np
import pandas as pd

WW='8fcfe6d1b358b790921ea4e2d8050686bf1963d6'
COLS='family model seed step uid ppl role block estimator alpha k M N D er valid xmin lambda_max'.split()
KEY=['uid','block','role','estimator']
OLD_ROLES=dict(K='K',Q='Q',V='V',O='O',MLP_GATE='gate',MLP_UP='up',MLP_DOWN='down')
ROLES=set(OLD_ROLES.values())
CODE={'Gemstone':'Gemstones','ettin':'Ettin','OpenELM':'OpenELM','SmolLM2':'SmolLM2','hubble':'Hubble','OLMo':'OLMo'}
def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('.'),help='Directory with orig.zip, ai2.zip and archived Pico inputs')
    p.add_argument('--long',type=Path,default=Path('.'),help='Directory with six long pilot archives and long_archives.csv')
    p.add_argument('--reference',type=Path,help='Optional prior by_layer.csv.gz for K/Q verification')
    p.add_argument('--out',type=Path,default=Path('.'))
    return p.parse_args()

def old_ladder(root,name,job):
    with zipfile.ZipFile(root/name) as z:
        assert json.loads(z.read('summary.json'))['complete']
        m=pd.read_csv(z.open('checkpoints.csv'))
        assert m.uid.is_unique and m.checked_complete.all() and m.probes_ok.eq(4).all()
        assert m.weightwatcher_commit.eq(WW).all()
        assert m.wikitext_test_tokens.eq(16384).all()
        np.testing.assert_allclose(np.exp(m.wikitext_test_nll),m.wikitext_test_ppl,rtol=1e-12)
        cols='uid kind role block estimator alpha num_pl_spikes M N D entropy matrix_rank fit_ok analysis_complete xmin lambda_max'.split()
        t=pd.read_csv(z.open('all-metrics.csv.gz'),compression='gzip',usecols=cols)
        assert set(t.role.unique())==set(OLD_ROLES)|{'HEAD','EMBED','MLP_FUSED','QKV'}
        t=t[t.role.isin(OLD_ROLES)].copy()
        assert t.analysis_complete.all() and t.fit_ok.notna().all()
        # "derived" in these files refers to projections split from a packed weight.
        assert set(t[t.kind=='derived'].role)<={'Q','K','V','MLP_UP','MLP_GATE'}
        assert not t.duplicated(KEY).any()
        m=m.loc[m.step>0].copy()
        m['model']=m.repo.str.split('/').str[-1]
        m['family']=m.family.map({'pythia':'Pythia','datadecide':'DataDecide'})
        m=m.rename(columns={'wikitext_test_ppl':'ppl','wikitext_test_tokens':'targets','wikitext_test_nll':'loss',
                            'revision':'tag','sha':'revision','weightwatcher_commit':'ww'})
        m['source']=name
        m['run_id']=job
        m['eval_corpus']='WikiText-2 test'
        m['bos']=pd.NA
        m['nominal_tokens']=m.nominal_tokens.astype('Int64')
        m=m['family model seed step uid repo revision tag weights_sha256 eval_corpus bos ppl targets loss depth source run_id ww nominal_tokens code_commit'.split()]
        t=t.merge(m['uid family model seed step ppl'.split()],on='uid',validate='m:1',how='inner')
        t['role']=t.role.map(OLD_ROLES)
        t['valid']=t.fit_ok.astype(int)
        t['er']=np.exp(t.entropy*np.log(t.matrix_rank+1e-10))
        t=t.rename(columns={'num_pl_spikes':'k'})
        print(name,len(m),len(t),flush=True)
        return t[COLS],m

def pico(root):
    primary=pd.read_csv(root/'layer_weights.csv.gz',usecols=['revision','primary','step'])
    assert primary.groupby('revision').primary.nunique().eq(1).all()
    keep=set(primary.loc[primary.primary & (primary.step>0),'revision'])
    assert len(keep)==376
    rows=[]
    ids={}
    with gzip.open(root/'native.jsonl.gz','rt') as stream:
        for row in map(json.loads,stream):
            uid=row['revision']
            if uid not in keep:continue
            model={'tiny':'Pico-11M','small':'Pico-65M','medium':'Pico-181M'}[row['size']]
            m=row['metrics']
            assert m['analysis_complete'] and row['role'] in ('K','Q')
            base=['Pico',model,'default',row['step'],uid,row['paloma']]
            index=dict(zip(COLS[:6],base),repo=row['repo'],revision=uid,tag=row['branch'],weights_sha256=row['sha256'],
                 eval_corpus='Paloma (author-reported)',bos=None,depth=12,source='native.jsonl.gz',run_id=51480208062,ww=WW,
                 aliases=json.dumps(row.get('aliases',[])),branch_tip=row.get('tip'))
            assert index==ids.setdefault(uid,index)
            er=np.exp(m['entropy']*np.log(m['matrix_rank']+1e-10))
            rows.append(base+[row['role'],row['block'],row['estimator'],m['alpha'],m['num_pl_spikes'],m['M'],m['N'],
                              m['D'],er,int(m['fit_ok']),m['xmin'],m['lambda_max']])
    assert set(ids)==keep
    print('Pico',len(ids),len(rows),flush=True)
    return pd.DataFrame(rows,columns=COLS),pd.DataFrame(ids.values())

def long_ladder(root):
    meta=pd.read_csv(root/'long_archives.csv').set_index('file')
    assert set(meta.index)=={s+'.zip' for s in ['small','medium','midlarge','bos','apple','large']}
    raw,alternative={},{}
    for filename,rec in meta.iterrows():
        f=root/filename
        assert hashlib.sha256(f.read_bytes()).hexdigest()==rec.sha256
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                assert not n.endswith('.error.txt')
                if not n.endswith(('.json.gz','.bos.gz')):continue
                d=json.loads(gzip.decompress(z.read(n)))
                key=d['model'],d['step']
                dst=alternative if n.endswith('.bos.gz') else raw
                assert key not in dst
                dst[key]=filename,d
    assert len(raw)==286 and len(alternative)==102
    assert set(alternative)=={k for k in raw if k[0].startswith(('ettin-','OpenELM-'))}
    rows=[];ids=[]
    for key,(name,x) in sorted(raw.items()):
        score_name,y=alternative.get(key,(name,x))
        for field in ['revision','repo','target_sha','weights_sha256','targets','tag']:assert x[field]==y[field]
        if 'labels_sha' in x and 'labels_sha' in y:assert x['labels_sha']==y['labels_sha']
        assert x['ww']==WW
        for v in (x,y):
            assert len(v['nll'])==16 and v['targets']==16384
            np.testing.assert_allclose(np.exp(sum(v['nll'])/v['targets']),v['ppl'],rtol=1e-12)
        model,step=key
        fam=CODE[model.split('-')[0]]
        uid=model+'::'+x['revision']
        base=[fam,model,'default',step,uid,y['ppl']]
        ids.append(dict(zip(COLS[:6],base),repo=x['repo'],revision=x['revision'],tag=x['tag'],weights_sha256=x['weights_sha256'],
               eval_corpus='WikiText-2 validation',bos=int(key in alternative),targets=y['targets'],loss=y['loss'],
               depth=len(x['fits'])//14,source=name,run_id=meta.loc[name,'run'],ww=x['ww'],code_commit=meta.loc[name,'commit'],
               eval_source=score_name,eval_run_id=meta.loc[score_name,'run'],ppl_plain=x['ppl'],target_sha=y['target_sha'],
               input_target_sha=y.get('input_target_sha'),labels_sha=y.get('labels_sha'),nll_windows=json.dumps(y['nll']),
               nll_windows_plain=json.dumps(x['nll'])))
        for r in x['fits']:
            assert r['role'] in ROLES
            rows.append(base+[r['role'],r['block'],r['estimator'],r['alpha'],r['k'],r['M'],r['N'],r['ks'],r['effective_rank'],
                              int(r['fit_ok']),r['xmin'],r.get('lambda_max',np.nan)])
    print('Long',len(ids),len(rows),flush=True)
    return pd.DataFrame(rows,columns=COLS),pd.DataFrame(ids)

def save(df,path):
    tmp=path.with_name('.tmp_'+path.name)
    df.to_csv(tmp,index=False,compression={'method':'gzip','mtime':0,'compresslevel':4})
    tmp.replace(path)

def main(args):
    inputs=[old_ladder(args.archive,'orig.zip',51387379404),old_ladder(args.archive,'ai2.zip',51458107814),
            pico(args.archive),long_ladder(args.long)]
    t=pd.concat([x for x,m in inputs],ignore_index=True)
    m=pd.concat([y for x,y in inputs],ignore_index=True)
    m['bos']=m.bos.astype('Int64')
    m['targets']=m.targets.astype('Int64')
    m['eval_run_id']=m.eval_run_id.astype('Int64')
    m['nominal_tokens']=m.nominal_tokens.astype('Int64')
    m['scope']=np.where(m.family.eq('Pico'),'KQ','block')
    m['roles']=np.select([m.family.eq('Pico'),m.family.eq('Pythia')],['K,Q','K,Q,V,O,up,down'],'K,Q,V,O,up,gate,down')
    assert len(m)==3404 and m.uid.is_unique and m.step.gt(0).all() and m.ppl.gt(0).all()
    assert m[['family','model','seed']].drop_duplicates().shape[0]==92
    apple=m.family.eq('OpenELM')
    assert m.loc[~apple,'revision'].str.fullmatch('[0-9a-f]{40}').all()
    assert m.loc[apple,'revision'].str.startswith('https://docs-assets.developer.apple.com/').all()
    assert m.weights_sha256.str.fullmatch('[0-9a-f]{64}(,[0-9a-f]{64})*').all()
    assert m.groupby('model').eval_corpus.nunique().eq(1).all()
    assert not t.duplicated(KEY).any() and set(t.uid)==set(m.uid)
    assert t.block.mod(1).eq(0).all()
    t['block']=t.block.astype(int)
    assert sorted(t.estimator.unique())==['mle','slope_mp']
    assert t.groupby(KEY[:-1]).estimator.nunique().eq(2).all()
    assert t.groupby(KEY[:-1]).er.nunique().eq(1).all()
    assert t.groupby('uid').ppl.nunique().eq(1).all() and t.er.ge(1).all()
    assert t.M.gt(0).all() and t.M.le(t.N).all()
    # The full Cartesian product of role, block and estimator is present for each UID.
    expected=m.set_index('uid')
    actual=t.groupby('uid').agg(count=('valid','size'),low=('block','min'),high=('block','max'),roles=('role',lambda x:set(x)))
    for uid,rec in actual.iterrows():
        roles=set(expected.loc[uid,'roles'].split(','))
        depth=expected.loc[uid,'depth']
        assert (rec['count'],rec.low,rec.high,rec.roles)==(2*depth*len(roles),0,depth-1,roles),uid
    t.loc[t.valid.eq(0),['alpha','xmin','k','D']]=np.nan
    v=t[t.valid.eq(1)]
    assert v.alpha.gt(1).all() and v[['k','D','xmin']].gt(0).all().all()
    assert (v.xmin.lt(v.lambda_max)|v.lambda_max.isna()).all()
    assert t.lambda_max.isna().equals(t.family.isin(set(CODE.values())))
    t['k']=t.k.astype('Int64')
    if args.reference:
        ref=pd.read_csv(args.reference,float_precision='round_trip')
        ref.loc[ref.valid.eq(0),['k','D']]=np.nan
        old=ref.set_index(KEY).sort_index()
        new=t[t.role.isin(['K','Q'])].set_index(KEY).sort_index()
        assert old.index.equals(new.index) and len(old)==181752
        for col in ['family','model','seed','step','valid','M','N']:
            assert old[col].eq(new[col]).all(),col
        for col in ['alpha','ppl','k','D','er']:
            o=old[col].to_numpy(dtype=float,na_value=np.nan)
            n=new[col].to_numpy(dtype=float,na_value=np.nan)
            np.testing.assert_allclose(o,n,atol=1e-13,rtol=1e-12,equal_nan=True)
            print(col,'max absolute difference',np.nanmax(np.abs(o-n)),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    save(m.sort_values(['family','model','seed','step']),args.out/'legacy_index.csv.gz')
    save(t.sort_values(['family','model','seed','step','block','role','estimator'])[COLS],args.out/'legacy.csv.gz')
    print(t.groupby('family').agg(steps=('uid','nunique'),fits=('valid','size'),valid=('valid','sum')))
    print('All',len(m),len(t),len(v))
if __name__=='__main__':
    main(parse_args())
