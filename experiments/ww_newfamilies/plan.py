"""Pin up to eight step-stratified checkpoints per release before accessing validation scores."""
from show import *
import csv,math
rows=[]
def add(family,model,repo,pattern,*,kind='refs',unit='step',bos='',context=1024,group='pretraining',size=0,token='',end=None,n=8):
 d=read(repo);assert d and d['main'] and not d.get('gated'),repo
 tok,ref,sf=('', '', '')
 if token:
    tok=token;ref=read(token)['main']
 choices=[]
 for tag in (d['refs'] if kind=='refs' else d['files']):
    m=re.fullmatch(pattern,tag)
    if not m:continue
    step=int(round(float(m[1])*({'M':1,'B':1000,'T':1000000}.get(m[2],1) if unit=='million tokens' and len(m.groups())>1 else 1)))
    if step<=0:continue
    sub=tag[:tag.rfind('/')+1] if kind=='folder' else ''
    raw=tag if kind=='raw' else ''
    sha=d['refs'][tag] if kind=='refs' else d['main']
    choices.append((step,tag,sha,sub,raw))
 if end:choices.append((end[0],end[1],d['main'],'',end[1] if kind=='raw' else ''))
 choices=sorted(choices);assert len(choices)>=5 and len(set(x[0] for x in choices))==len(choices),(repo,len(choices))
 k=min(n,len(choices)); chosen=[choices[round(i*(len(choices)-1)/(k-1))] for i in range(k)]
 for step,tag,sha,sub,raw in chosen:
    rows.append(dict(family=family,model=model,nominal_M=size,group=group,repo=repo,main=d['main'],sha=sha,step=step,tag=tag,unit=unit,available=len(choices),subdir=sub,raw=raw,revision=sha+(':'+sub if sub else ':'+raw if raw else ''),token_repo=tok,token_sha=ref,token_dir=sf,bos=bos,bosspec='cls' if bos==50000 else '',context=context))
def save(name):
 assert len({(x['model'],x['step']) for x in rows})==len(rows)
 assert len({(x['repo'],x['revision']) for x in rows})==len(rows)
 with open(name+'.csv','w') as f:
    z=csv.DictWriter(f,list(rows[0]));z.writeheader();z.writerows(rows)
 print(name,len(rows),[(m,len([x for x in rows if x['model']==m])) for m in dict.fromkeys(x['model'] for x in rows)])
if __name__=='__main__':
 for size in (32,67):
    add('Dodecahedron','dodeca-'+str(size)+'m','timaeus/dodecahedron-'+str(size)+'m',r'step(\d+)',size=size,bos=1)
 add('StepCredit','stepcredit-70m','comfortxyz/lm70m-stepcredit-s2',r'snapshots/step_(\d+)\.pt',kind='raw',context=512,group='short controlled study',size=70)
 add('LLaMmlein','llammlein-120m','LSX-UniWue/LLaMmlein_120M',r'iter-(\d+)-ckpt',bos=1,size=120,group='German transfer')
 add('Seedling','seedling-124m','psychometrics-ai/seedling-124m-llama',r'(\d+)([MB])',unit='million tokens',size=124)
 add('Mission Impossible','mission-control','mission-impossible-lms/no-shuffle-gpt2',r'checkpoint-(\d+)',end=(3000,'main'),size=124,group='short controlled study')
 add('AG News','ag-news','cglez/gpt2-ag_news',r'step-(\d+)',size=124,group='repeated small corpus')
 add('GPT2 FineWeb reproduction','fineweb-repro','submarat/gpt2-small-fineweb-edu-10b-checkpoints',r'ckpt_(\d+)\.pt',end=(19073,'ckpt_final.pt'),kind='raw',size=124,group='reproduction')
 save('small')
