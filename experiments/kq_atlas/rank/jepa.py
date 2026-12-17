import json,glob,numpy as np,pandas as pd,hashlib
from concurrent.futures import ProcessPoolExecutor
from weightwatcher.WW_silverstein import fit_silverstein,_rank_profile
from weightwatcher.WW_sharp_mp import sharp_mp_erg
def one(r):
 x=np.array(r['x']); y,profile=_rank_profile(x)
 d=dict(model=r['group'],block=r['block'],role=r['role'],digest=hashlib.sha256(x.astype('<f8').tobytes()).hexdigest(),**profile)
 try:
  f=fit_silverstein(x,(r['m'],r['n']))
  d.update({k:f[k] for k in ['init_raw','alpha','k','q','alpha_spread','tail_ks','cdf_ks','population_onset','n_valid_starts']})
  d['gap']=sharp_mp_erg(y,f['alpha'],f['population_onset'],f['k'])['ERG_gap']
  d['status']='ok'
 except ValueError as exc:d['status']=str(exc)
 return d
if __name__=='__main__':
 rows=[json.loads(l) for p in sorted(glob.glob('../results/JEPA*.jsonl')) for l in open(p)]
 with ProcessPoolExecutor(8) as pool, open('jepa.log','w') as out:
  results=[]
  for r in pool.map(one,rows):
   results.append(r)
   print(json.dumps(r),file=out,flush=True)
 pd.DataFrame(results).to_csv('JEPA-rank.csv',index=False)
