"""Use with OPENBLAS_NUM_THREADS=1 etc. Input tensors read directly from safetensors, no execution of model code."""
import os,sys,math,json,hashlib,time,traceback,glob,struct,re
from pathlib import Path
from ww.WW_sharp_mp import fit_sharp_mp
import numpy as np
from scipy.special import expit,ndtr,roots_legendre,roots_hermitenorm
from concurrent.futures import ProcessPoolExecutor,as_completed
def header(path):
 with open(path,'rb') as f:
  l=int.from_bytes(f.read(8),'little')
  assert 0<l<10**7
  return json.loads(f.read(l)),l+8
def keys(model,i):
 if model=='pico':return [f'pico_decoder.layers.{i}.swiglu.w_{j}' for j in (1,0,2)]
 return [f'model.layers.{i}.mlp.{p}_proj' for p in ['up','gate','down']]
def getblock(path,model,i):
 h,b=header(path)
 hasher=hashlib.sha256()
 def read(n):
  t=h[n]; a,e=t['data_offsets']
  with open(path,'rb') as f:
   f.seek(a+b);raw=f.read(e-a)
  assert len(raw)==e-a
  hasher.update(raw)
  d=t['dtype']
  if d=='BF16':x=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4')
  else:x=np.frombuffer(raw,{'F32':'<f4','F16':'<f2'}[d])
  return x.reshape(t['shape']).astype('float64')
 names=keys(model,i)
 U,G,O=[read(n+'.weight') for n in names] # (hidden,n),(hidden,n),(n,hidden)
 assert U.shape==G.shape==O.T.shape
 a,bias,d=[read(n+'.bias') if n+'.bias' in h else np.zeros(h[n+'.weight']['shape'][0]) for n in names]
 return U,G,O,a,bias,d,hasher.hexdigest()
def ev(m):
 v=np.linalg.eigvalsh((m+m.T)*.5)
 assert v[0]>-1e-7*v[-1]
 return np.maximum(v,0)
def coef(G,c,a,b,order=128):
 # First two Gaussian projections of (u'x+a) SiLU(g'x+b); use scalar quadrature.
 x,w=roots_hermitenorm(order)
 w=w/np.sqrt(2*np.pi)
 z=np.linalg.norm(G,axis=1)[:,None]*x+b[:,None]
 s=expit(z);p=s*(1-s);q=p*(1-2*s);r=p*((1-2*s)**2-2*p)
 f0=(z*s)@w;f1=(s+z*p)@w;f2=(2*p+z*q)@w;f3=(3*q+z*r)@w
 # For larger norms integrate SiLU-ReLU over z, differentiate via Gaussian density
 sd=np.linalg.norm(G,axis=1);ix=sd>1.5
 if np.any(ix):
  nodes,weights=roots_legendre(order//2)
  pos=20*(nodes+1)
  grid=np.r_[pos,-pos]
  w=-np.abs(grid)*expit(-np.abs(grid))*np.tile(weights*20,2)
  sdev=sd[ix];bias=b[ix];q0=bias/sdev;pdf=np.exp(-q0**2/2)/np.sqrt(2*np.pi)
  v=(grid[None,:]-bias[:,None])/sdev[:,None]
  dens=np.exp(-.5*v**2)/np.sqrt(2*np.pi)/sdev[:,None]
  f0[ix]=bias*ndtr(q0)+sdev*pdf+dens@w
  f1[ix]=ndtr(q0)+(dens*v)@w/sdev
  f2[ix]=pdf/sdev+(dens*(v**2-1))@w/sdev**2
  f3[ix]=-q0*pdf/sdev**2+(dens*(v**3-3*v))@w/sdev**3
 return f0,a*f1+c*f2,f1,.5*(a*f2+c*f3),a*f0+c*f1
def joint(path,m,i):
 U,G,O,a,b,_,sha=getblock(path,m,i)
 c=(U*G).sum(1)
 f,g,u,v,_=coef(G,c,a,b)
 L=O@(f[:,None]*U+g[:,None]*G)
 V=u[:,None]*U+v[:,None]*G
 R=V@G.T
 Q=(V@V.T)*(G@G.T)+R*R.T
 return L@L.T+O@Q@O.T,sha

import csv, subprocess, tempfile

def check_block(path, model, i):
 cov,sha=joint(path,model,i)
 assert np.isfinite(cov).all()
 assert np.allclose(cov,cov.T,rtol=1e-7,atol=1e-9*abs(cov).max())
 vals=ev(cov)/len(cov)
 np.testing.assert_allclose(vals.sum(),np.trace(cov)/len(cov),rtol=1e-8)
 np.testing.assert_allclose(vals@vals,(cov*cov).sum()/cov.size,rtol=1e-8)
 f=fit_sharp_mp(vals,cov.shape)
 p=vals[vals>0]/vals.sum()
 rank=float(np.exp(-p@np.log(p)))
 assert 1-1e-8<=rank<=len(vals)+1e-8 and 0<=f['k']<=len(vals)
 ok=bool(f['converged'] and not f['alpha_at_bound'] and np.isfinite(f['alpha']) and np.isfinite(f['tail_ks']) and f['k']>=2)
 return dict(block=i,alpha=float(f['alpha']),k=int(f['k']),posterior_k=int(f['posterior_k']),tail_ks=float(f['tail_ks']),converged=bool(f['converged']),alpha_at_bound=bool(f['alpha_at_bound']),eligible=ok,effrank=rank,n=len(vals),source_tensor_sha256=sha)

def resume_block(name,path,model,i):
 key=(name,i)
 if key in saved:
  item=saved[key]
  if getblock(path,model,i)[-1]==item['source_tensor_sha256']:
   print('MLP_REUSED',name,i,flush=True)
   return item
 return check_block(path,model,i)

def test_one(row):
 name=row['name']
 url=row['url']
 assert re.fullmatch(r'https://huggingface\.co/(open-sci|pico-lm|HuggingFaceTB)/[\w.\-]+/resolve/[a-f0-9]{40}/model.safetensors',url)
 model='pico' if row['run'].startswith('Pico') else 'other'
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp)/'model'
  subprocess.run(['curl','--fail','-sSL','--retry','2','--retry-max-time','480','--max-time','900','--proto','=https','--proto-redir','=https','-o',str(path),url],check=True)
  if row['digest']:
   with path.open('rb') as src: assert hashlib.file_digest(src,'sha256').hexdigest()==row['digest']
  h,start=header(path)
  assert start+max(v['data_offsets'][1] for k,v in h.items() if k!='__metadata__')==path.stat().st_size
  n=int(row['blocks'])
  assert sum(('.swiglu.w_0.weight' if model=='pico' else 'mlp.up_proj.weight') in k for k in h)==n
  for i in range(n):
   result=resume_block(name,path,model,i)
   print('MLP_RESULT',json.dumps(dict(result,name=name)),flush=True)
  print('MLP_COMPLETE',name,n,flush=True)

if __name__=='__main__':
 with open('resume.json') as f:
  saved={(z['name'],z['block']):z for z in json.load(f)}
 shard=int(sys.argv[1])
 rows=[r for r in csv.DictReader(open('pending.csv')) if int(r['shard'])==shard]
 if sys.argv[2:]==['--resume-only']:
  rows=[r for r in rows if (r['name'],0) in saved]
  assert len(rows)==1
 assert rows and not sys.flags.optimize
 failures=[]
 for row in rows:
  print('Checking',row['name'],flush=True)
  try:test_one(row)
  except Exception:
   traceback.print_exc()
   failures.append(row['name'])
   if len(failures)>=2: break
 if failures: sys.exit('Failed '+str(failures))
