"""Generate per-matrix and per-family vector diagnostics, plus grid prefix contrasts."""
from pathlib import Path
import csv, json, collections, argparse, zipfile, gzip
import numpy as np
from load import load,D
from extract import save

def reference(raw,modern):
    table=json.loads(modern.read_text())
    for _,tag,_,_ in json.loads((D/'sources.json').read_text()):
        with zipfile.ZipFile(raw/(tag+'.zip')) as z:
            for line in z.open('diagnostics/nulls.jsonl'):
                r=json.loads(line);assert r['draws']==4096
                d=str(r['dimension'])
                if d in table:
                    for k,limits in r['thresholds'].items():
                        if k in table[d]:assert np.allclose(limits,table[d][k])
                table[d]=r['thresholds']
    for d in (10,588,1280,5120):
        rng=np.random.default_rng(np.random.SeedSequence([81731,d,4096]))
        chunks=[]
        for _ in range(32):
            p=rng.standard_normal((128,d))**2;p/=p.sum(1,keepdims=True)
            pk=p.max(1);ipr=(p*p).sum(1)
            chunks.append(np.stack([-(p*np.log(np.maximum(p,1e-300))).sum(1)/np.log(d),
                ipr**(-.25),np.sqrt(p).sum(1)/np.sqrt(pk),pk],axis=1))
        table[str(d)]=dict(zip(('entropy','ww_participation','ww_localization','max_mass'),
                np.quantile(np.concatenate(chunks),[.05,.95],axis=0).T.tolist()))
    (D/'reference.json').write_text(json.dumps(table,sort_keys=True,indent=2)+'\n')

def family(g):
    return 'Muon' if g.startswith('Muon-') else g

def main():
    table=json.loads((D/'reference.json').read_text())
    vec=load();metas={r['label']:r for name in ['atlas','extra'] for r in csv.DictReader((D.parent/(name+'.csv')).open())}
    dimensions=collections.defaultdict(list)
    for k,r in metas.items():dimensions[family(r['group'])].append(k)
    perf={r['label']:r for r in csv.DictReader((D/'performance.csv').open())}
    agg=[];rows=[];flags={};details={}
    for k,t in sorted(vec.items()):
        g=family(metas[k]['group']);d=t['dimension']
        mask=np.isfinite(t['entropy']).all(0);m=mask.size
        pr=t['pr_normalized'];loc=t['ww_localization']/d[:,None]
        out=dict(label=k,family=g,m=m,valid=int(mask.sum()))
        ref=[table[str(j)] for j in d]
        flag={}
        for field,name in [('entropy','H'),('ww_participation','P'),('ww_localization','L'),('max_mass','peak')]:
            idx=int(field=='max_mass')
            threshold=np.array([r[field][idx] for r in ref])[:,None]
            flag[name]=(t[field]>threshold if idx else t[field]<threshold) & mask
        flag['three']=flag['H']|flag['P']|flag['L']
        flag['four']=flag['three']|flag['peak']
        for name,a in flag.items():
            n=int(a.any(0).sum())
            out[name+'_either']=n;out[name+'_both']=int(a.all(0).sum())
            out[name+'_in_top_count']=int(a.any(0)[:n].sum())
        for name,x in [('entropy',t['entropy']),('participation_norm',pr),('localization_norm',loc)]:
            for side in (0,1):
                out[name+'_'+'uv'[side]]=round(float(np.mean(x[side,mask])),8)
        rows.append(out);flags[k]=flag;details[k]=mask,t['entropy'].mean(0),pr.mean(0),loc.mean(0)
    save('per_matrix.csv',rows)
    for g,keys in sorted(dimensions.items()):
        cov=[k for k in keys if k in vec]
        rec=dict(family=g,matrices=len(keys),vectors_available=len(cov),mode_pairs=sum(int(metas[k]['m']) for k in cov),
                 valid_pairs=sum(int(details[k][0].sum()) for k in cov),performance_available=sum(bool(perf[k]['source']) for k in keys),
                 both_available=sum(bool(perf[k]['source']) for k in cov))
        for name in ('H','P','L','three','four'):
            for side in ('either','both'):
                cnt=sum(int(r[name+'_'+side]) for r in rows if r['family']==g)
                rec[name+'_'+side+'_pct']=round(100*cnt/rec['valid_pairs'],2) if rec['valid_pairs'] else ''
        agg.append(rec)
    save('coverage.csv',agg)
    kept={}
    def score(ranks):
        records={}
        for label,value in ranks:
            if label not in vec:continue
            assert label not in records
            mask,ent,pr,loc=details[label]
            k=round(float(value))
            assert 0<=k<=len(mask)
            cut=np.arange(len(mask))<k
            top=mask & cut;rest=mask & ~cut
            out=dict(label=label,family=family(metas[label]['group']),rule=rule,m=len(mask),k=k,
                     top=int(top.sum()),rest=int(rest.sum()),eligible=int(min(top.sum(),rest.sum())>=10))
            for name,vals in [('entropy',ent),('participation',pr),('localization',loc),
                              ('three',flags[label]['three'].any(0)),('both',flags[label]['three'].all(0))]:
                out[name+'_delta']=round(float(vals[top].mean()-vals[rest].mean()),8) if top.any() and rest.any() else ''
            records[label]=out
        if records:kept[rule]=records
    for path in sorted((D.parent/'out').glob('matrices_*.csv')):
        rule=path.stem[9:]
        with path.open() as fp:
            score((r['label'],r['k']) for r in csv.DictReader(fp))
        if rule in kept:save('contrast_'+rule+'.csv',list(kept[rule].values()))
    for folder,pattern in [('tail','*.csv.gz'),('starts','starts_*.csv.gz')]:
        for path in sorted((D.parent/folder/'out').glob(pattern)):
            rule=path.name.split('.')[0]
            if not rule.startswith(('MLE_', 'Slope_', 'starts_')):continue
            with gzip.open(path,'rt') as fp:
                score((r['label'],r['rank']) for r in csv.DictReader(fp) if r['status']=='ok')
    for rule,divisor in [('fixed_eighth',8),('fixed_half',2)]:
        score((k,len(t['entropy'][0])/divisor) for k,t in vec.items())
    def summary(available):
        summaries=[]
        for rule,chosen in available.items():
            for g in list(sorted(dimensions))+['pooled']:
                valid=[kept[rule][label] for label in sorted(chosen) if kept[rule][label]['family']==g or g=='pooled']
                if not valid:continue
                s=dict(family=g,rule=rule,eligible=len(valid),median_rank_fraction=round(float(np.median([r['k']/r['m'] for r in valid])),6))
                for nm in ['entropy','participation','localization','three','both']:
                    v=np.array([j[nm+'_delta'] for j in valid])
                    s[nm+'_median_delta']=round(float(np.median(v)),7)
                    s[nm+'_pct_in_localized_direction']=round(100*float(np.mean(v>0 if nm in ('three','both') else v<0)),1)
                summaries.append(s)
        return summaries
    available={rule:{k for k,r in records.items() if r['eligible']} for rule,records in kept.items()}
    summaries=summary(available)
    if summaries:save('contrasts.csv',summaries)
    primary=['KS','AD','joint','dyadic','weighted','drop2','MLE_native','Slope_native','fixed_eighth','fixed_half']
    if set(primary)<=set(available):
        shared=set.intersection(*(available[r] for r in primary))
        if shared:
            save('paired_contrasts.csv',summary({r:shared for r in primary}))
            save('paired_labels.csv',[dict(label=k,**{r:kept[r][k]['k'] for r in primary}) for k in sorted(shared)])
    print(len(vec),'matrices,',sum(r['valid'] for r in rows),'valid mode pairs')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thresholds',nargs=2,type=Path,metavar=('ARTIFACT_DIR','MODERN_THRESHOLDS_JSON'))
    args=parser.parse_args()
    if args.thresholds:reference(*args.thresholds)
    main()
