"""Independent rank, provenance and aggregation checks for a completed analysis."""
import pandas as pd,numpy as np, json
from scipy.stats import spearmanr
from pathlib import Path
def read(f):return pd.read_csv(f,float_precision='round_trip')
x=read('points.csv.gz'); d=read('by_layer.csv.gz')
a=read('means_by_run.csv');l=read('layer_trends.csv')
p=read('paired_layers.csv')
z=read('long_sensitivity.csv')
meta=read('long_checkpoint.csv')
orig=read('old_inventory.csv.gz')
plan=read('long_plan.csv')
m=read('KQ_tail.csv')
lid=set(zip(plan.model,plan.step,plan.revision))
got=set(zip(meta.model,meta.step,meta.revision))
assert got.issubset(lid) and len(got)==len(meta)
assert d.valid.sum()==d.alpha.count()
assert d.groupby('uid').ppl.nunique().eq(1).all()
assert d.groupby('run').step.min().min()>0
assert d.groupby(['uid','role','block']).size().eq(2).all()
assert x.groupby(['run','step','role','estimator']).method.nunique().eq(20).all()
assert len(x)==120*d.uid.nunique()
assert len(a)==120*d.run.nunique()
assert len(p)==len(l)
assert len(m)==2*d.run.nunique()
assert meta.groupby('model').target_sha.nunique().eq(1).all()
assert meta.groupby('model').bos.nunique().eq(1).all()
assert meta[meta.family.isin(['Ettin','OpenELM'])].bos.eq(1).all()
assert z[['model','scope','estimator']].duplicated().sum()==0
comp=z.merge(a[a.method=='Tail k/N'],left_on=['model','scope','estimator'],right_on=['run','role','estimator'],validate='1:1')
assert len(comp)==len(z)
np.testing.assert_allclose(comp.rho_used,comp.rho,atol=1e-9)
if Path('Pico_rank_stats.csv').exists():
    r=read('Pico_rank_stats.csv')
    r['run']=r['size'].map({'tiny':'Pico-11M','small':'Pico-65M','medium':'Pico-181M'})
    r['method']=r.method.map({'tail':'Tail k/N','erwam':'ERWAM','direct':'Effective rank'})
    b=r.merge(a[a.role.eq('KQ')],on=['run','method','estimator'],validate='1:1')
    assert len(b)==18
    np.testing.assert_allclose(b.rho_all,b.rho,atol=1e-8)
    np.testing.assert_allclose(b.rho_dist_all,b.rho_distance,atol=1e-8)
    np.testing.assert_allclose(b.alpha_best,b.best_alpha,atol=1e-8)
for tab,ref,spec in [(x,a,'method'),(d,l,'block')]:
    ks=['run','estimator','role',spec]
    g=tab.groupby(ks)
    for row in ref.dropna(subset=['rho','rho_distance']).sample(n=240,random_state=812).to_dict(orient='records'):
        u=g.get_group(tuple(row[k] for k in ks)).dropna(subset='alpha')
        for key,q in [('rho',u.alpha),('rho_distance',abs(u.alpha-2))]:
            np.testing.assert_allclose(spearmanr(u.ppl,q).statistic,row[key],atol=1e-9)
c=d.query('valid==1')
out=dict(runs=int(d.run.nunique()),families=int(d.family.nunique()),trained_steps=int(d.uid.nunique()),layer_series=len(l),matrix_estimator_rows=len(d),valid_rows=len(c),valid_pairs=int(p.n.sum()/2),paired_series=int(p.eligible.sum()/2),capped_fits=int(((c.estimator=='slope_mp')&(abs(c.alpha-6.5)<1e-6)).sum()),mean_series=len(a),mean_rows=len(x),pilot_steps=len(got),pilot_planned=len(lid),missing=sorted(lid-got),checks='Passed 960 randomly sampled Spearman coefficients against scipy.stats, all available long-run tail series and structural checks.')
print(out)
Path('audit.json').write_text(json.dumps(out,indent=2)+'\n')

