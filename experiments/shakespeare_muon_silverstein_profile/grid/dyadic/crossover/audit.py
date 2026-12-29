"""Re-audit archived crossover fits on identical eligible cohorts without refitting.
Use extract.py and traps.py only to replace the compact inputs from the original ZIPs.
"""
from pathlib import Path
import collections, csv, gzip, io, math
import numpy as np
from extract import D, METHODS, read, save

def asnum(v):return float(v) if v!='' else np.nan
def val(v):return round(float(v),10) if np.isfinite(v) else ''
def med(a):
    a=np.asarray(list(a),float); a=a[np.isfinite(a)]
    return val(np.median(a)) if len(a) else ''
def pct(n,d):return round(100*int(n)/int(d),4) if d else ''
def eligible(r):
    return r['status']=='ok' and np.isfinite(asnum(r['rank_alpha'])) and asnum(r['tested_k'])>=10 and r['at_bound']=='False'
def complete(r):
    return eligible(r) and np.isfinite(asnum(r['gap'])) and np.isfinite(asnum(r['old_gap']))
def family(r):
    return 'Muon' if r['group'].startswith('Muon-') else r['group']
def group_label(r):
    return ('square' if r['m']==r['n'] else 'rectangular')
def indexed(path,field='case'):
    rows=read(path); out={r[field]:r for r in rows}
    assert len(rows)==len(out)
    return out
def load():
    cases=indexed('cases.csv')
    fits={m:indexed('fit_'+m+'.csv') for m in METHODS}
    assert len(cases)==1362 and all(set(x)==set(cases) for x in fits.values())
    matched={c for c in cases if all(eligible(fits[m][c]) for m in METHODS)}
    paired={c for c in matched if all(complete(fits[m][c]) for m in METHODS)}
    assert len(matched)==866 and len(paired)==832
    return cases,fits,matched,paired

def identity(r):
    return r['group'],r['role'],int(float(r['block'])),r['seed'],int(float(r['step']))
def mapping(cases):
    atlas=read('../atlas.csv')
    by_key={identity(r):r for r in atlas}
    assert len(atlas)==len(by_key)==392
    mlp=indexed('additional/crosswalk.csv')
    base={r['label']:r for r in atlas+read('../extra.csv')}
    assert len(base)==1768 and len(mlp)==810
    rows={}
    for c,r in cases.items():
        if c in mlp:
            t=mlp[c]
            assert r['shard']==t['shard'] and r['digest']==t['reference_digest']
            assert r['checkpoint_sha256']==t['checkpoint_sha256']
            label=t['label'];status=t['status']
        elif r['group'].endswith('-null'):
            status='control';label=c
        else:
            v=by_key[identity(r)]
            status='existing';label=v['label']
            if r['atlas_digest']: assert r['atlas_digest']==v['digest']
            if r['group']=='Modern29M':assert r['digest']==v['digest']
        assert (label in base)==(status=='existing'),label
        if label in base:
            assert all(r[f]==base[label][f] for f in ('m','n'))
        rows[c]=dict(case=c,label=label,status=status,canonical_digest=base[label]['digest'] if label in base else '')
    assert len({r['label'] for r in rows.values()})==len(cases)
    assert collections.Counter(r['status'] for r in rows.values())=={'existing':668,'new':534,'control':160}
    return rows

def erg_summary(f,selected):
    old=np.array([asnum(f[k]['old_gap']) for k in selected],float)
    new=np.array([asnum(f[k]['gap']) for k in selected],float)
    common=np.isfinite(old)&np.isfinite(new)
    delta=np.abs(new[common])-np.abs(old[common])
    return dict(cases=len(selected),old_n=np.isfinite(old).sum(),new_n=np.isfinite(new).sum(),
                paired_n=common.sum(),old_median_abs=med(abs(old)),new_median_abs=med(abs(new)),
                paired_old_median_abs=med(abs(old[common])),paired_new_median_abs=med(abs(new[common])),
                paired_median_delta_abs=med(delta),improved=int((delta<0).sum()),tied=int((delta==0).sum()),
                worse=int((delta>0).sum()),improved_pct=pct((delta<0).sum(),len(delta)))
def crossover(cases):
    spans=collections.defaultdict(dict)
    for r in read('curvature.csv'):
        c=r['case'];bw=r['bandwidth'];assert bw not in spans[c]
        spans[c][bw]=r
    out={}
    for c,v in spans.items():
        assert set(v)=={'0.12','0.24','0.48'}
        d={}
        for a in ('pdf','ccdf','integrated_ccdf'):
            ranks=[asnum(p[a+'_cross_rank']) for p in v.values()]
            d[a]=np.ptp(ranks)/float(cases[c]['m'])
        out[c]=d
    return out

def traps(cases):
    t=indexed('trap_calls.csv')
    with gzip.open(D/'trap_matches.csv.gz','rt') as fp:directed=list(csv.DictReader(fp))
    assert len(t)==1338 and len(directed)==6768
    assert set(t)=={k for k,r in cases.items() if r['group']!='Modern29M'}
    calls={c:[int(j) for k,j in t[c].items() if k.startswith('seed_')] for c in t}
    assert all(len(v)==5 for v in calls.values())
    assert sum(sum(v) for v in calls.values())*4==len(directed)
    return calls,directed

def report():
    cases,fits,matched,paired=load()
    ids=mapping(cases);curv=crossover(cases);calls,directed=traps(cases)
    assert matched<=set(curv)
    groups={'all':set(cases)}
    for c,r in cases.items():
        for g in (family(r),group_label(r)):groups.setdefault(g,set()).add(c)
    matrix=[]
    for c,r in sorted(cases.items()):
        v=dict(**ids[c],family=family(r),geometry=group_label(r),matched=int(c in matched),
               complete=int(c in paired),trap_positive_calls=sum(i>0 for i in calls[c]) if c in calls else '',
               candidates=sum(calls[c]) if c in calls else '')
        for name in ('pdf','ccdf','integrated_ccdf'):
            v[name+'_span']=val(curv[c][name]) if c in curv else ''
        for m,s in [('MLE','mle'),('Slope-MP','slope'),('Silverstein','silver')]:
            f=fits[m][c]
            for old,new in [('old_gap','old'),('gap','new')]:
                v[s+'_'+new]=int(float(f[old])) if f[old] else ''
        matrix.append(v)
    save('cohorts.csv',matrix)
    summ=[];erg=[];coverage=[];tr=[];loc=[];sensitivity=[]
    for g,keys in groups.items():
        a=sorted(keys);b=sorted(keys&matched);d=sorted(keys&paired)
        shared=[c for c in a if ids[c]['status']=='existing']
        new=[c for c in a if ids[c]['status']=='new']
        coverage.append(dict(group=g,n=len(a),shared=len(shared),additional_trained=len(new),controls=len(a)-len(shared)-len(new),
                             matched=len(b),complete=len(d),matched_shared=len(matched&set(shared)),matched_additional=len(matched&set(new))))
        for m in METHODS:
            f=fits[m]
            ok=[c for c in a if f[c]['status']=='ok']
            eligible_rows=[c for c in ok if eligible(f[c])]
            summ.append(dict(group=g,method=m,cases=len(a),ok=len(ok),ok_pct=pct(len(ok),len(a)),
                    eligible=len(eligible_rows),matched=len(b),complete=len(d),
                    median_matched_alpha=med(f[c]['alpha'] for c in b),
                    median_matched_rank_alpha=med(f[c]['rank_alpha'] for c in b)))
            for sample,keys2 in [('all_successes',ok),('matched',b),('complete',d)]:
                erg.append(dict(group=g,sample=sample,method=m,**erg_summary(f,keys2)))
            avail=[f[c] for c in b if f[c]['left_low_count']!='']
            local=dict(group=g,method=m,matrices=len(avail),median_native_rank_fraction=med(asnum(f[c]['k'])/int(cases[c]['m']) for c in b if f[c]['left_low_count']))
            for side in ('left','right'):
                total=sum(int(float(x[side+'_low_count'])) for x in avail)
                hit=sum(int(float(x[side+'_low_selected'])) for x in avail)
                local.update({side+'_low':total,side+'_selected':hit,side+'_recall_pct':pct(hit,total)})
            loc.append(local)
        slope=fits['Slope-MP'];ss=fits['Silverstein']
        sub2=[c for c in b if asnum(slope[c]['alpha'])<2]
        crossed=[c for c in sub2 if asnum(slope[c]['rank_alpha'])>=2]
        moved=[c for c in b if abs(asnum(ss[c]['init_raw'])-asnum(ss[c]['alpha']))>=.5]
        assert all(ss[c]['init_raw']!='' for c in b)
        v=dict(group=g,matched=len(b),slope_below2=len(sub2),rank_at_least2=len(crossed),
               crossed_pct=pct(len(crossed),len(sub2)),silver_init_median=med(ss[c]['init_raw'] for c in b),
               silver_final_median=med(ss[c]['alpha'] for c in b),silver_spread_median=med(ss[c]['alpha_spread'] for c in b),
               silver_delta_ge_half=len(moved),silver_delta_pct=pct(len(moved),len(b)))
        for stat in ('pdf','ccdf','integrated_ccdf'):
            values=[curv[c][stat] for c in b]
            v[stat+'_valid']=int(np.isfinite(values).sum());v[stat+'_median_span']=med(values)
        sensitivity.append(v)
        available=[c for c in a if c in calls]
        run=[j for c in available for j in calls[c]]
        comp=[r for r in directed if r['case'] in keys]
        detected={c for c in available if sum(calls[c])}
        t=dict(group=g,matrices=len(available),any_detection=len(detected),calls=len(run),
               calls_positive=sum(j>0 for j in run),candidates=sum(run),comparisons=len(comp),
               absent_partner=sum(not r['other_mode'] for r in comp),
               same_mode=sum(r['same_original_mode']=='True' for r in comp),
               median_left=med(r['left_overlap'] for r in comp),median_right=med(r['right_overlap'] for r in comp),
               median_leading_energy=med(r['trap_leading_energy'] for r in comp))
        for threshold in (.5,.9):
            t['both_at_least_'+str(threshold)]=sum(min(float(r['left_overlap']),float(r['right_overlap']))>=threshold for r in comp)
        for name,part in [('slope',slope),('silver',ss)]:
            for category,subset in [('sub2',{c for c in available if c in matched and asnum(part[c]['alpha'])<2}),
                                    ('ge2',{c for c in available if c in matched and asnum(part[c]['alpha'])>=2}),
                                    ('failed',{c for c in available if part[c]['status']!='ok'})]:
                t[name+'_'+category]=len(subset);t[name+'_'+category+'_detected']=len(subset&detected)
        tr.append(t)
    for name,rows in [('coverage',coverage),('fits',summ),('erg',erg),('sensitivity',sensitivity),('localization',loc),('traps',tr)]:
        save(name+'.csv',rows)
    assert tr[0]['calls_positive']==1685 and tr[0]['candidates']==1692 and tr[0]['both_at_least_0.5']==8
    print('Verified',len(cases),'original observations,',len(matched),'matched and',len(paired),'complete')
if __name__=='__main__':report()
