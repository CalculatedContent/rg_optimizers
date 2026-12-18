"""Audit downloaded GitHub archives. See the adjacent README and manifest.
Usage: python audit.py DATA_DIRECTORY [small sim paired real motion controls boot]
"""
from pathlib import Path
import sys
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd

PIN = '8a82ea0e8c9e46c3f347499b74e16080ef19e474'
SS = 'Silverstein'
ROOT = Path(sys.argv[1])
OUT = ROOT/'audit'
OUT.mkdir(exist_ok=True)


def read(folder, name):
    hits = list((ROOT/folder).rglob(name))
    assert len(hits) == 1, (folder, name, hits)
    return pd.read_csv(hits[0], low_memory=False, float_precision="round_trip")


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/(name+'.csv'), index=False)
    print(name, len(frame))


def pair(old, new, keys, hashes=()):
    keys = list(keys) + list(hashes)
    d = old.merge(new, how='outer', on=keys, indicator=True,
                  validate='1:1', suffixes=('_old', '_ad'))
    assert d._merge.eq('both').all(), d._merge.value_counts()
    return d.drop(columns='_merge')


def checked_seeds(d, prefix='', active='init_source'):
    assert len(d)
    assert d[prefix + active].eq('full_ad').all()
    assert d[prefix + 'grid_candidates'].eq(13300).all()
    assert np.isfinite(d[[prefix+'grid_ad', prefix+'grid_null_ad']]).all().all()
    if prefix+'n_starts' in d:
        assert d[prefix+'n_starts'].eq(1).all()


def compare(d, groups, metrics, status='status'):
    for key, f in [('all', d), *d.groupby(groups)]:
        old = f[status+'_old'].eq('ok')
        ad = f[status+'_ad'].eq('ok')
        m = f[old & ad]
        out = dict(group=key if isinstance(key,str) else '/'.join(map(str,key)),
                   attempted=len(f), eligible_old=old.sum(), eligible_ad=ad.sum(),
                   gained=(ad & ~old).sum(), lost=(old & ~ad).sum(), paired=len(m))
        for col, agg in metrics:
            a, b = m[col+'_old'], m[col+'_ad']
            good = np.isfinite(a) & np.isfinite(b)
            a, b = a[good], b[good]
            name = agg+'_'+col
            out[name+'_n'] = len(a)
            out[name+'_old'] = a.agg(agg) if len(a) else None
            out[name+'_ad'] = b.agg(agg) if len(a) else None
            out[name+'_decreased'] = int((b<a-1e-9).sum())
        yield out


def small():
    s = read('stages', 'stage_results.csv')
    assert s.revision.eq(PIN).all() and len(s)==48 and s.matrix.nunique()==12
    assert s.status.eq('ok').all()
    checked_seeds(s[s.variant.isin(['default','fixed'])], active='source')
    c = read('cases','results.csv')
    assert len(c)==6 and c.matrix.nunique()==2
    checked_seeds(c[c.method.eq(SS)])
    i = read('illustrations','illustrations.csv')
    assert len(i)==3
    checked_seeds(i)
    a = read('checkpoints','observed.csv')
    assert len(a)==360 and a.id.nunique()==120 and a.revision.eq(PIN).all()
    checked_seeds(a[a.method.eq(SS)])
    save('checkpoint_coverage',a.groupby(['group','method','status']).size().reset_index(name='n'))
    x, y = [read(k,'fits.csv') for k in ['premodern','modern']]
    z = pair(x,y,['source','step','matrix','method'],['spectrum_sha256'])
    assert len(z)==676 and len(y[y.source.eq('validation')])==172
    checked_seeds(y[y.method.eq(SS) & y.fit_status.eq('ok')],'fit_')
    orig, new = [read(k,'matched_validation.csv') for k in ['premodern','modern']]
    keys = sorted(set(orig.matrix) & set(new.matrix))
    rows=[]
    for label, frame in [('old',orig),('full_ad',new)]:
        for method,d in frame[frame.matrix.isin(keys)].groupby('method'):
            assert len(d)==len(keys)
            m = d[['rows','cols']].min(axis=1)
            w = d.k_test/m/(d.ks+.02)
            rows.append(dict(initializer=label, method=method, matrices=len(keys),
                             modes=m.sum(), kept=d.k_keep.sum(), alpha_weighted=np.average(d.alpha,weights=w),
                             median_KS=d.ks.median(), median_loglog_RMSE=d.loglog_rmse.median()))
    save('modern_same_projections',rows)
    r = z[z.method.eq(SS) & z.source.eq('validation')].copy()
    r['matched_old']=r.matrix.isin(orig.matrix)
    r['matched_ad']=r.matrix.isin(new.matrix)
    save('modern_validation',r[['matrix','matched_old','matched_ad','fit_status_old','fit_status_ad',
                                'alpha_old','alpha_ad','k_keep_old','k_keep_ad','ks_old','ks_ad','error_ad']])

def sim():
    x, y = [read(k,'fits.csv.gz') for k in ['presim','sim']]
    assert y.ww_sha.eq(PIN).all() and len(y)==25440 and y.matrix_id.nunique()==5820
    z = pair(x,y,['panel','model','case','matrix_id','method'])
    for part in ['spectrum','holdout']:
        z[part+'_same'] = z[part+'_sha256_old'].fillna('').eq(z[part+'_sha256_ad'].fillna(''))
    z['exact'] = z.spectrum_same & z.holdout_same
    assert z[z.panel.isin(['scaling','ablation'])].exact.all()
    save('simulation_digest_check',z[z.method.eq(SS)].groupby(['panel','model','case']).agg(
        inputs=('exact','size'), training_exact=('spectrum_same','sum'),
        training_and_any_holdout_exact=('exact','sum')).reset_index())
    ss = y[y.method.eq(SS)]
    assert len(ss)==5820
    checked_seeds(ss[ss.status.eq('ok')])
    score = [('abs_alpha_error','mean'),('heldout_ks','mean'),('onset_ape','median'),
             ('k','mean'),('projector_precision','mean'),('projector_recall','mean'),
             ('precision','mean'),('recall','mean')]
    ss_pairs = z[z.method.eq(SS)]
    save('simulation_same_seed',compare(ss_pairs,['panel','model','case'],score))
    save('simulation_bitwise',compare(ss_pairs[ss_pairs.exact],['panel','model','case'],score))
    save('simulation_controls',compare(z[~z.method.eq(SS)],'method',score))
    # Keep the AD grid candidate, the refined alpha and the known generating
    # alpha separate. Compare only like quantities for the population onset.
    good = ss[ss.status.eq('ok') & ss.truth.notna()].copy()
    rows=[]
    for key,g in [('all',good),*good.groupby(['panel','model','case'])]:
        grid_err=(g.init_raw-g.truth).abs()
        final_err=(g.alpha-g.truth).abs()
        labels=g[g.true_rank.notna()]
        pop=g[g.onset_ape.notna()]
        rows.append(dict(group=key if isinstance(key,str) else '/'.join(key),
            n=len(g), grid_mae=grid_err.mean(), refined_mae=final_err.mean(),
            refined_closer=(final_err<grid_err).sum(), improved_from_grid=(grid_err-final_err).mean(),
            null_at_least_as_good=(g.grid_null_ad<=g.grid_ad).sum(),
            labeled=len(labels),selection_precision=labels.precision.mean(),
            selection_recall=labels.recall.mean(),n_with_population_onset=len(pop),
            grid_median_relative_onset_error=(pop.grid_onset/pop.t0-1).abs().median() if len(pop) else None,
            refined_median_relative_onset_error=pop.onset_ape.median() if len(pop) else None))
    save('grid_and_refinement',rows)
    # Alternate common cohort: require all four main methods, on both runs.
    methods=['WW_original','MLE_KS10','Slope_MP',SS]
    c = z[z.method.isin(methods) & z.status_old.eq('ok') & z.status_ad.eq('ok')]
    c = c[c.groupby('matrix_id').method.transform('nunique')==4]
    save('simulation_four_way',compare(c,['panel','model','case','method'],score))


def paired():
    d = read('paired','initializer_pairs.csv.gz')
    assert d.ww_sha.eq(PIN).all() and len(d)==11640
    a, b = (d[d.initializer.eq(init)] for init in ['sharp_mp','full_ad'])
    z=pair(a,b,['panel','model','case','matrix_id','method'],['spectrum_sha256','holdout_sha256'])
    assert len(z)==5820
    checked_seeds(b)
    score = [('abs_alpha_error','mean'),('heldout_ks','mean'),('onset_ape','median'),
             ('k','mean'),('projector_precision','mean'),('projector_recall','mean'),
             ('precision','mean'),('recall','mean')]
    save('simulation_identical_inputs',compare(z,['panel','model','case'],score))
    # Report recovery only when truth exists. No common exponent for lognormal controls.
    rows=[]
    for panel,f in [('all',z),*z.groupby('panel')]:
        g=f[f.status_old.eq('ok') & f.status_ad.eq('ok') & f.truth_ad.notna()]
        e=g.abs_alpha_error_ad-g.abs_alpha_error_old
        rows.append(dict(panel=panel, attempted=len(f), paired_known_alpha=len(g),
                         mae_old=g.abs_alpha_error_old.mean(), mae_ad=g.abs_alpha_error_ad.mean(),
                         median_absolute_error_old=g.abs_alpha_error_old.median(),
                         median_absolute_error_ad=g.abs_alpha_error_ad.median(),
                         closer_ad=(e<0).sum(), closer_old=(e>0).sum()))
    save('simulation_alpha',rows)


def real():
    assert (ROOT/'real'/'ww_sha.txt').read_text().strip()==PIN
    x, y = [read(k,'fits.csv') for k in ['prereal','real']]
    z = pair(x,y,['family','cohort','checkpoint','layer','method'],['checkpoint_sha256'])
    z['exact'] = z.spectrum_sha256_ad.eq(z.spectrum_sha256_old)
    save('real_digest_check',z[z.method.eq(SS)].groupby('family').agg(
        checkpoint_exact=('exact','size'),spectrum_exact=('exact','sum')).reset_index())
    s = y[y.method.eq(SS)]
    assert len(s)==964 and s.checkpoint_sha256.nunique()==290
    checked_seeds(s)
    save('real_same_checkpoint',compare(z[z.method.eq(SS)],'family',
        [('k','median'),('alpha','median'),('ks_test','median'),('svd_relative_frobenius_error','median')]))
    save('real_bitwise',compare(z[z.method.eq(SS) & z.exact],'family',
        [('k','median'),('alpha','median'),('ks_test','median'),('svd_relative_frobenius_error','median')]))
    sw = read('real','sweeps.csv')
    assert len(sw)==15087 and sw.cohort.str.startswith('setol').sum()==12060
    trajectory=read('real','muon_queries_keys.csv')
    assert len(trajectory)==289*8*3
    checked_seeds(trajectory[trajectory.method.eq(SS) & trajectory.status.eq('ok')])
    a,b=[read(k,'paired_interventions.csv') for k in ['prereal','real']]
    keys=['cohort','checkpoint','layer','role','family','method']
    p = a.merge(b,on=keys,suffixes=('_old','_ad'),validate='1:1')
    assert len(p)==648*4 and len(b)==653*4
    groups = []
    for (family,method),g in list(p.groupby(['family','method'])) + [
            (('all',label),d) for label,d in p.groupby('method')]:
        passed=g.validation_pass_ad & ~g.validation_pass_old
        lost=g.validation_pass_old & ~g.validation_pass_ad
        groups.append(dict(family=family,method=method,n=len(g),
                           passed_old=g.validation_pass_old.sum(),passed_ad=g.validation_pass_ad.sum(),
                           gained=passed.sum(),lost=lost.sum(),
                           gained_higher_rank=(passed & (g.rank_ad>g.rank_old)).sum(),
                           lost_lower_rank=(lost & (g.rank_ad<g.rank_old)).sum(),
                           mean_rank_old=g.rank_old.mean(),mean_rank_ad=g.rank_ad.mean()))
    save('interventions_identical_cases',groups)
    p = p[p.role.isin(['fixed_endpoint','latest_saved']) & p.family.isin(['AdamW','SGDM','Muon'])]
    assert p.groupby(keys[:-1]).method.nunique().eq(4).all()
    rows=[]
    for (family,method),g in p.groupby(['family','method']):
        rows.append(dict(family=family,method=method,n=len(g),modes_old=g.rank_old.mean(),
                         modes_ad=g.rank_ad.mean(),ppl_old=g.test_ppl_old.mean(),
                         ppl_ad=g.test_ppl_ad.mean(),paired_delta_ppl=(g.test_ppl_ad-g.test_ppl_old).mean()))
    save('late_ppl_same_interventions',rows)


def motion():
    keep='arm step layer kind depth method status alpha ks_test k init_source grid_candidates n_starts grid_ad grid_null_ad spectrum_sha256'.split()
    rows=[]
    for path in sorted((ROOT/'models').glob('trajectory093-*.zip')):
        with ZipFile(path) as z:
            assert z.read('ww_sha.txt').decode().strip()==PIN
            for line in z.open('trajectory/diagnostics.jsonl'):
                r=json.loads(line)
                rows.append({k:r.get(k) for k in keep})
    d=pd.DataFrame(rows)
    assert len(d)==26010 and d.arm.nunique()==5
    assert not d.duplicated(['arm','step','layer','kind','method']).any()
    assert d.groupby(['arm','step','method']).size().eq(30).all()
    assert d.groupby(['arm','step','layer','kind']).spectrum_sha256.nunique().eq(1).all()
    checked_seeds(d[d.method.eq(SS) & d.status.eq('ok')])
    save('trajectory_coverage',d.groupby(['arm','method','status']).size().reset_index(name='n'))
    d.to_csv(OUT/'trajectory_fits.csv.gz',index=False,compression={'method':'gzip','mtime':0})


def controls():
    d=read('paired','real_initializer_pairs.csv.gz')
    assert len(d)==964 and not d.duplicated(['cohort','checkpoint','layer']).any()
    save('real_identical_inputs',compare(d,'family',[('k','median'),('alpha','median'),
        ('ks_test','median'),('cdf_ks','median'),('population_onset','median')]))
    diffs=d[['family','layer','cohort','checkpoint']].copy()
    diffs['status_changed']=d.status_actions.ne(d.status_ad)
    for key in ['k','ks_test','alpha']:
        diffs[key+'_absolute_delta']=(d[key+'_actions']-d[key+'_ad']).abs()
    save('real_repeatability',diffs)


def boot():
    x,y = [read(k,'summary.csv') for k in ['preboot','boot']]
    assert len(y)==2699 and y.id.nunique()==884 and y.revision.eq(PIN).all()
    z = pair(x,y,['id','group','method','seed'],['input_sha256'])
    assert y.requested.eq(y.status.eq('ok')*360).all()
    assert y[y.method.eq('Thamm_MLE')].requested.sum()==318240
    ss=y[y.method.eq(SS)]
    assert len(ss)==884
    checked_seeds(ss[ss.status.eq('ok')])
    q=y[y.status.eq('ok')].copy()
    assert (q.valid+q.failed).eq(360).all()
    assert np.allclose(q.p_lower,(1+q.exceed)/361)
    assert np.allclose(q.p_upper,(1+q.exceed+q.failed)/361)
    assert q.decision.eq(np.where(q.p_lower>=.05,'pass',np.where(q.p_upper<.05,'fail','unresolved'))).all()
    save('bootstrap_paired',compare(z[z.method.eq(SS)],'group',
       [('k_test','median'),('alpha','median'),('ks','median'),('loglog_rmse','median'),
        ('cdf_rmse','median'),('failed','sum')]))
    counts = q.groupby(['method','decision']).size().unstack(fill_value=0)
    totals = q.groupby('method')[['requested','valid','failed']].sum()
    save('bootstrap_counts',totals.join(counts).reset_index())
    p=read('compare_boot','sample_hashes.csv')
    assert len(p)==7072 and p.paired.eq('both').all()
    t=read('sensitivity','vgg_sensitivity.csv')
    assert len(t)==72 and t.requested.eq(2520).all()


if __name__=='__main__':
    tests={'small':small, 'sim':sim, 'paired':paired, 'real':real, 'motion':motion, 'controls':controls, 'boot':boot}
    for name in sys.argv[2:] or tests:
        tests[name]()
