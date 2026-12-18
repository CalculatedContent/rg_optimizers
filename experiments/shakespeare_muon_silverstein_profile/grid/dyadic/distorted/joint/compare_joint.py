"""Compare archived full AD and 4 windows against 10/20/30% with seed-clustered CIs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BOOTSTRAP = np.random.default_rng(91723624).integers(0,16,size=(10000,16))


def read(widths,full=False):
    raw = pd.concat([pd.read_csv(BASE / f'grid_{w}.csv.gz') for w in widths])
    old = pd.read_csv(BASE / 'refined.csv.gz')
    new = pd.concat([pd.read_csv(HERE / (('full_' if full else '')+str(w)) / 'refined.csv.gz') for w in widths])
    old = old[old.width.isin(widths)]
    assert 'joint' not in old.method.unique()
    assert set(new.method)=={'joint'} and len(new)==80*len(widths)
    d = pd.concat([raw.assign(stage='grid'), old.assign(stage='refined'), new.assign(stage='refined')],ignore_index=True)
    d = d[d.method.isin(['AD','drop2','joint','slope','dyadic','log_2','KS'])].copy()
    assert not d.duplicated(['stage','label','method']).any()
    assert d.groupby(['stage','method']).size().eq(80*len(widths)).all()
    assert d.groupby('label').seed.nunique().eq(1).all()
    assert d.groupby('label').scenario.nunique().eq(1).all()
    assert d.groupby('label').width.nunique().eq(1).all()
    d['resolved'] = d.status.eq('ok')
    d['APE'] = 100*(d.onset/1.2-1).abs()
    d['alpha_error'] = (d.alpha-2).abs()
    d['rank_error'] = (d['rank']-6).abs()
    d['hit'] = d.resolved & (d.APE<=25)
    d['triple_hit'] = d.hit & (d.alpha_error<=.25) & (d.rank_error<=4)
    d['factor_2_error'] = d.resolved & ((d.onset>=2.4) | (d.onset<=.6))
    # Count identical archived center coordinates separately from binary-outcome ties.
    centers = raw[['label','method','alpha','k','scale','ratio']].copy()
    centers['grid_center'] = list(map(tuple, centers[['alpha','k','scale','ratio']].to_numpy()))
    d = d.merge(centers[['label','method','grid_center']], on=['label','method'], how='left', validate='many_to_one')
    assert d.resolved.eq(d.onset.notna()).all()
    return d


def contrast(v, base, metric):
    left = v[metric].astype(float)
    right = base[metric].astype(float)
    both = left.notna() & right.notna()
    flag = metric in ('hit','triple_hit','resolved','factor_2_error')
    z = (left-right)*(100 if flag else 1)
    seeded = z.groupby(v.seed).agg(['sum','count']).reindex(range(16))
    denominator = seeded['count'].values[BOOTSTRAP].sum(axis=1)
    valid = denominator>0
    numerator = seeded['sum'].values[BOOTSTRAP].sum(axis=1)
    lo,hi = np.percentile(numerator[valid]/denominator[valid],[2.5,97.5]) if valid.any() else (np.nan, np.nan)
    return dict(metric=metric,pairs=int(both.sum()),seeds=int((seeded['count']>0).sum()),
                mean=left[both].mean(),reference_mean=right[both].mean(),
                delta=z.mean(),low=lo,high=hi,larger=int((z>0).sum()),smaller=int((z<0).sum()),
                ties=int((z==0).sum()),both_yes=int(((left==1)&(right==1)).sum()) if flag else None,
                both_no=int(((left==0)&(right==0)).sum()) if flag else None)


def analyze(d):
    comparisons=[]; scores=[]; matched=[]
    for width,group in [('all',d),*d.groupby('width')]:
        for stage,t in group.groupby('stage'):
            for method,m in t.groupby('method'):
                null = m[m.scenario=='MP']
                pos = m[m.scenario!='MP']
                scores.append(dict(width=width,stage=stage,method=method,positive=len(pos),
                    resolved=pos.resolved.sum(),hits=pos.hit.sum(),hit_pct=100*pos.hit.mean(),
                    triple_hits=pos.triple_hit.sum(),mean_APE=pos.APE.mean(),median_APE=pos.APE.median(),
                    mean_alpha_error=pos.alpha_error.mean(),mean_rank_error=pos.rank_error.mean(),
                    test_KS=pos.test_KS.mean(),test_AD=pos.test_AD.mean(),nulls=len(null),null_returns=null.resolved.sum(),
                    null_wins=null.win.sum(min_count=1),null_comparisons=null.win.count()))
            for method,reference in [('drop2','AD'),('joint','AD'),('joint','drop2')]:
                for population in ['positive','null']:
                    part=t[t.scenario.ne('MP') if population=='positive' else t.scenario.eq('MP')]
                    v = part[part.method==method].set_index('label')
                    b = part[part.method==reference].set_index('label').loc[v.index]
                    assert v.seed.equals(b.seed)
                    same=v.grid_center==b.grid_center
                    fields=['resolved','test_KS','test_AD']
                    if population=='positive':fields+=['hit','triple_hit','APE','rank_error','alpha_error','factor_2_error']
                    for field in fields:
                        out=contrast(v,b,field)
                        comparisons.append(dict(width=width,stage=stage,method=method,reference=reference,
                                                population=population,same_grid=int(same.sum()),
                                                same_grid_status_flip=int((same & v.status.ne(b.status)).sum()),
                                                same_grid_hit_flip=int((same & v.hit.ne(b.hit)).sum()) if population=='positive' else None,**out))
                    if width!='all' and population=='positive':
                        r=pd.DataFrame(dict(width=width,stage=stage,method=method,reference=reference,seed=v.seed,
                            scenario=v.scenario,status=v.status,reference_status=b.status,onset=v.onset,reference_onset=b.onset,
                            same_grid=same, hit=v.hit,reference_hit=b.hit,delta=v.hit.astype(int)-b.hit.astype(int)))
                        matched.append(r.reset_index())
    return pd.DataFrame(scores),pd.DataFrame(comparisons),pd.concat(matched,ignore_index=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--widths',nargs='+',type=int,default=[128,160,384])
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    scores,pairs,detail=analyze(read(args.widths,args.full))
    if args.full:
        assert pairs.same_grid_status_flip.eq(0).all() and pairs.same_grid_hit_flip.fillna(0).eq(0).all()
    print(pairs[pairs.metric=='hit'].round(3).to_string(index=False),flush=True)
    print(scores[scores.method.isin(['AD','drop2','joint'])].round(3).to_string(index=False),flush=True)
    if set(args.widths)=={128,160,384}:
        prefix='' if args.full else 'rounded_'
        scores.to_csv(HERE/(prefix+'results.csv'),index=False,float_format='%.10g')
        pairs.to_csv(HERE/(prefix+'paired.csv'),index=False,float_format='%.10g')
        detail.to_csv(HERE/(prefix+'matched.csv.gz'),index=False,float_format='%.14g',compression={'method':'gzip','mtime':0})
