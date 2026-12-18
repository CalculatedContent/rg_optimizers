"""Adapt the pinned paper panels in the runner checkout only, after pin_replay.py.

The primary Silverstein estimate uses one full-AD start. Explicit fixed
exponents and single Slope-MP controls remain identifiable as controls.
Original variant keys are preserved for one-to-one archive comparisons.
"""
from pathlib import Path
import sys

A = Path(__file__).resolve().parent
R = Path('experiments/estimator_paper_093')
WW = '8a82ea0e8c9e46c3f347499b74e16080ef19e474'
BLOB = 'd3f1869095d1113961cf95d34598ab5e036eb5d3'


def edit(path, changes):
    text = path.read_text()
    for src, dst in changes:
        if text.count(src) != 1:
            raise RuntimeError(f"Expected one matching source fragment in {path}: {src}")
        text = text.replace(src, dst)
    compile(text, str(path), 'exec')
    path.write_text(text)


def stages():
    path = R/'stages/replay.py'
    edit(path, [
        ("configs={'default':{}", "configs={'default':dict(init='full_ad')"),
        ("'fixed':dict(fix_alpha=True)", "'fixed':dict(init='full_ad',fix_alpha=True)"),
        ("if mode=='fixed':assert np.isclose(r['alpha'],fit['alpha'])",
         "if mode=='fixed':assert np.isclose(r['alpha'],r['alpha_center'])"),
        ("    assert np.isclose(r['init_raw'],2.4 if mode=='center_2.4' else fit['alpha'])",
         """    if mode in ('default','fixed'):
        assert r['init_source']=='full_ad' and r['n_starts']==1
        assert r['grid_candidates']==13300 and np.isfinite(r['grid_ad'])
        assert np.isclose(r['init_raw'],r['alpha_center'])
    else:
        assert np.isclose(r['init_raw'],2.4 if mode=='center_2.4' else fit['alpha'])
    row.update(revision=SHA,source=r['init_source'],fixed_alpha=mode=='fixed')
    for key in ('grid_ad','grid_candidates','grid_null_model','grid_null_ad'):
        row[key]=r.get(key)"""),
        ("rows=list(pool.map(run,tasks))",
         """rows=list(pool.map(run,tasks))
    assert len(rows)==len({(r['matrix'],r['variant']) for r in rows})==48
    assert sum(r['source']=='full_ad' for r in rows)==24"""),
    ])


def cases():
    edit(R/'cases/replay.py', [
        ("h=ss.fit_silverstein(x,shape,backend='cpu')",
         "h=ss.fit_silverstein(x,shape,backend='cpu',init='full_ad')"),
        ("assert h['init_source']=='sharp_mp' and np.isclose(h['init_raw'],s['alpha'])",
         """assert h['init_source']=='full_ad' and h['grid_candidates']==13300
        assert h['n_starts']==1 and np.isfinite(h['grid_ad'])"""),
        ("allrows.append(row); print(row,flush=True)",
         """if method=='Silverstein':
                row.update({k:h[k] for k in ('init_source','init_raw','grid_ad','grid_candidates',
                          'grid_null_model','grid_null_ad','fraction_center','scale_center','onset_ratio_center')})
            allrows.append(row); print(row,flush=True)"""),
        ("    pd.DataFrame(counts,columns=", """    assert len(allrows)==6 and len(checks)==6 and len(fixed)==6 and len(profile)==18
    pd.DataFrame(counts,columns="""),
    ])


def modern():
    edit(R/'modern/analysis.py', [
        ('from weightwatcher.WW_silverstein import fit_silverstein',
         '''from weightwatcher import WW_silverstein as ss
from functools import lru_cache
# Reuse dimensionless tables for the recurring matrix shapes in this worker.
ss._ad_bank = lru_cache(maxsize=8)(ss._ad_bank.__wrapped__)'''),
        ('z = fit_silverstein(x, shape, backend="cpu")',
         'z = ss.fit_silverstein(x, shape, backend="cpu", init="full_ad")'),
    ])
    edit(R/'modern/rerun.py', [
        ("""        assert np.isclose(m['Silverstein']['fit_init_raw'],m['Slope_MP']['alpha'])
        assert m['Silverstein']['fit_init_source']=='sharp_mp'""",
         """        assert m['Silverstein']['fit_init_source']=='full_ad'
        assert m['Silverstein']['fit_n_starts']==1
        assert m['Silverstein']['fit_grid_candidates']==13300
        assert np.isfinite(m['Silverstein']['fit_grid_ad'])
    elif 'fit_init_source' in m['Silverstein']:
        assert m['Silverstein']['fit_init_source']=='full_ad'"""),
        ('dict(ww=PIN,git_blobs=SHAS,partial=opts.partial',
         "dict(ww=PIN,silverstein_init='full_ad',git_blobs=SHAS,partial=opts.partial"),
    ])
    edit(R/'modern/summary.py', [
        ("t.fit_init_source=='sharp_mp'", "t.fit_init_source=='full_ad'"),
    ])


def checkpoints():
    edit(R/'boot/runner.py', [
        ('BOUND = ("init_source","init_raw","alpha_center","n_starts","n_valid_starts",',
         '''BOUND = ("init_source","init_raw","alpha_center","n_starts","n_valid_starts",
         "grid_ad","grid_candidates","grid_null_ad","grid_null_model",
         "fraction_center","scale_center","onset_ratio_center",'''),
        ('z=fit_silverstein(x,shape,backend="cpu")',
         'z=fit_silverstein(x,shape,backend="cpu",init="full_ad")'),
        ('assert z["init_source"]=="sharp_mp" and z["objective"]=="cdf"',
         'assert z["init_source"]=="full_ad" and z["objective"]=="cdf"'),
        ('''    if ss.get("init_raw") is not None:
        # Silverstein runs its initializer on the numerically resolved subspace.
        y=x[x>x[-1]*1.e-12]
        check=sl if len(x)==len(y) else fit_sharp_mp(y,(len(y),shape[1]),backend="cpu")
        assert np.isclose(check["alpha"],ss["init_raw"],rtol=1e-8),r["id"]''',
         '''    assert ss.get("init_source")=="full_ad", (r["id"],ss)
    assert ss["grid_candidates"]==13300 and ss["n_starts"]==1, r["id"]
    assert np.isfinite(ss["grid_ad"]) and np.isfinite(ss["grid_null_ad"]),r["id"]'''),
    ])
    edit(A/'summarize_shakespeare.py', [
        ("""    assert d.revision.nunique()==1 and d.revision.isin([PIN,BASE]).all()
    assert np.isclose(d[d.method=='Silverstein'].set_index('id').init_raw.sort_index().dropna(),
                      d[d.method=='Slope_MP'].set_index('id').alpha.reindex(
                          d[d.method=='Silverstein'].set_index('id').init_raw.sort_index().dropna().index),
                      rtol=1e-8,atol=1e-10).all()""",
         f"""    assert d.revision.eq('{WW}').all()
    s=d[d.method=='Silverstein']
    assert s.init_source.eq('full_ad').all() and s.grid_candidates.eq(13300).all()
    assert s.n_starts.eq(1).all() and np.isfinite(s.grid_ad).all()"""),
    ])
    edit(A/'agreement.py', [
        ('on the same 108 common spectra','on the matched spectra'),
        ("        ax.fill_between([.001,.1]", """        minimum=min(.001,max(1e-12,z.abs_alpha.min()))
        maximum=max(8.,z.abs_alpha.max()*1.05)
        ax.fill_between([minimum,.1]"""),
        ("ax.scatter(subset.abs_alpha,", "ax.scatter(subset.abs_alpha.clip(lower=minimum),"),
        ("ax.set_xlim(.001,8)", "ax.set_xlim(minimum,maximum)"),
        ("    assert z.abs_alpha.min()>=.001 and z.abs_alpha.max()<=8",
         "    assert np.isfinite(z.abs_alpha).all()"),
    ])


def illustrations():
    edit(A/'illustrations.py', [
        ("z=ss.fit_silverstein(x,shape)", "z=ss.fit_silverstein(x,shape,init='full_ad')"),
        ("assert np.isclose(z['init_raw'],s['alpha'])",
         """assert z['init_source']=='full_ad' and z['grid_candidates']==13300
        assert z['n_starts']==1 and np.isfinite(z['grid_ad'])
        row.update({k:z[k] for k in ('init_source','grid_ad','grid_candidates','grid_null_model',
                                     'grid_null_ad','fraction_center','scale_center','onset_ratio_center')})"""),
        ("row['error']=str(exc)", """row['error']=str(exc)
        row.update(getattr(exc,'diagnostics',{}))"""),
    ])


if __name__ == '__main__':
    panel = sys.argv[1]
    entry = dict(cases='cases/replay.py', stages='stages/replay.py', modern='modern/rerun.py',
                 checkpoints='boot/prepare.py', illustrations='sim/run.py')[panel]
    pinned = (R/entry).read_text()
    assert WW in pinned and BLOB in pinned, "Run pin_replay.py first"
    dict(stages=stages,cases=cases,modern=modern,checkpoints=checkpoints,
         illustrations=illustrations)[panel]()
    print("Verified benchmark source pins and enabled Silverstein full AD", panel, WW)
