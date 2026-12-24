import glob,json,hashlib,re,zipfile,os
import pandas as pd,numpy as np
os.makedirs('raw',exist_ok=True)
for z in glob.glob('[0-9]*.zip'):
 with zipfile.ZipFile(z) as x:x.extractall('raw')
rows=[]; mats=[]
for f in sorted(glob.glob('raw/*.json')):
 d=json.load(open(f));assert not d['errors']
 key=f[4:-5]; job=int(key[:2]);m=re.search('step_?(\\d+)',d['path']);step=int(m[1]) if m else None
 for fit,v in d['frames'].items():
  file='raw/'+v['file'];assert hashlib.sha256(open(file,'rb').read()).hexdigest()==v['sha256']
  x=pd.read_csv(file);assert len(x)==v['rows'] and x.name.is_unique
  x['role']=np.select([x.name.str.endswith(('_key','_c_k')),x.name.str.endswith(('_query','_c_q'))],['K','Q'],'other')
  x['block']=x.name.str.extract(r'_(\d+)_').astype(int)
  x['erank']=x.matrix_rank**x.entropy
  info=dict(id=key,job=job,repo=d['repo'],path=d['path'],step=step,revision=d['revision'],sha256=d['sha256'],fit='MLE' if fit=='ww' else 'Slope-MP')
  mats.append(x.assign(**info))
  for scope,t in [('K',x[x.role=='K']),('Q',x[x.role=='Q']),('KQ',x[x.role!='other']),('All',x)]:
   t=t.sort_values('erank',ascending=False);y=t[np.isfinite(t.alpha)&(t.alpha>0)&(t.status=='success')];a=y.alpha;k=y.num_pl_spikes
   def avg(w):
    return np.average(a,weights=w) if w.sum()>0 else np.nan
   rows.append(dict(**info,scope=scope,n=len(t),valid=len(y),tail=avg(k/y.num_evals),arithmetic=a.mean(),harmonic=1/(1/a).mean(),sqrt_k=avg(np.sqrt(k)),effective_rank=avg(y.erank),traps=t.num_traps.sum(min_count=1),trap_matrices=(t.num_traps>0).sum(),erg_median=t.ERG_gap.median(),bound=t.sharp_mp_alpha_at_bound.sum() if fit!='ww' else None))
s=pd.DataFrame(rows);s.to_csv('GPT77.csv',index=False);x=pd.concat(mats);x.to_csv('matrices.csv.gz',index=False)
x.loc[x.num_traps<0,'num_traps']=np.nan
x['ok']=x.status.eq('success')&x.alpha.gt(0)&np.isfinite(x.alpha)
x['paired']=x.groupby(['id','name']).ok.transform('all')
x.to_csv('matrices.csv.gz',index=False)
out=[]
for (key,fit),u in x.groupby(['id','fit']):
 for scope,t in [('K',u[u.role=='K']),('Q',u[u.role=='Q']),('KQ',u[u.role!='other']),('All',u)]:
  z=t[t.paired];w=z.num_pl_spikes/z.num_evals
  out.append(dict(id=key,fit=fit,scope=scope,paired=len(z),paired_tail=np.average(z.alpha,weights=w) if w.sum()>0 else np.nan,trap_n=t.num_traps.count(),traps=t.num_traps.sum(min_count=1),erg_median=t.loc[t.ok,'ERG_gap'].median()))
s=s.drop(columns=['traps','erg_median']).merge(pd.DataFrame(out))
s.to_csv('GPT77.csv',index=False)
print(s.query("scope=='KQ' and fit=='Slope-MP' and job in [3,4,10,12]")[['job','step','paired','paired_tail','traps']].round(3).to_string(index=False))
print(s.query("scope=='All' and fit=='MLE'").groupby('job').traps.sum())
print(x.query('fit=="Slope-MP" and paired').shape)
