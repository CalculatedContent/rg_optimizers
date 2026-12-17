import pandas as pd,numpy as np
d=pd.read_csv('JEPA-rank.csv').merge(pd.read_csv('slope.csv'),on='digest',validate='one_to_one')
old=pd.read_csv('JEPA-KQ-rank-results.csv')
d=d.merge(old[['digest','baseline_status','baseline_alpha']],on='digest',validate='one_to_one')
assert len(d)==128
ok=d.status.eq('ok')
assert np.allclose(d.loc[ok,'slope_alpha'],d.loc[ok,'init_raw'])
assert (d.excluded_modes+d.fit_rank==1280).all()
same=d.baseline_status.eq('ok')&ok
print('max change',abs(d.loc[same,'alpha']-d.loc[same,'baseline_alpha']).max())
print(pd.crosstab(d.baseline_status,d.status).to_string())
print('collapse/deficient',pd.crosstab(d.rank_collapse,d.rank_deficient))
print(d.groupby(['model','role']).agg({'rank_deficient':'sum','rank_collapse':'sum','alpha':['count','median'],'energy_effective_rank':'median'}))
for name,g in [('all',d),*d.groupby('model'),*d.groupby('role'),('first8',d[d.block<8]),('last8',d[d.block>=24]),('recovered',d[d.rank_deficient]),('flag',d[d.rank_collapse])]:
 a=g[g.status.eq('ok')]
 b=a.dropna(subset=['gap','slope_gap'])
 print(name,len(g),sum(g.baseline_status=='ok'),len(a),sum(g.rank_collapse),sum(g.rank_deficient),g.excluded_modes.sum(), 'paired alpha',a.slope_alpha.median(),a.alpha.median(),'closer',((a.alpha-2).abs()<(a.slope_alpha-2).abs()).mean(),'gap',len(b),b.slope_gap.abs().median()/1280,b.gap.abs().median()/1280,(b.gap.abs()<b.slope_gap.abs()).mean(), 'spread>1',sum(a.alpha_spread>1))
d.to_csv('JEPA-KQ-rank-results.csv',index=False)
