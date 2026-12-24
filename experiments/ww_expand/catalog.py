"""Index release metadata for additional small causal LM families."""
import json,os,requests,concurrent.futures,time
from pathlib import Path
out=Path('catalog');out.mkdir(exist_ok=True)
def get(path):
    for i in range(3):
        try:
            r=requests.get('https://huggingface.co/'+path,timeout=25)
            if r.status_code in (401,403,404):return {}
            r.raise_for_status();return r.json()
        except Exception:time.sleep(1+i)
    return {}
def lookup(repo):
    uri='api/models/'+repo
    refs=get(uri+'/refs')
    tags={a['name']:a['targetCommit'] for a in refs.get('branches',[])+refs.get('tags',[])}
    m=get(uri)
    if not m:return
    def inspect(c):
        info=get(uri+'/revision/'+c)
        files=[x['rfilename'] for x in info.get('siblings',[])]
        return dict(files=files,config=get(repo+'/raw/'+c+'/config.json'))
    r=dict(repo=repo,main=m.get('sha'),refs=tags,**inspect(m['sha']))
    more=[v for n,v in sorted(tags.items()) if n!='main']
    if more:r['sample']=inspect(more[len(more)//2])
    print(repo,len(tags),str(list(tags)[:2]),len(r['files']),str(r['files'][:4]),flush=True)
    (out/(repo.replace('/','__')+'.json')).write_text(json.dumps(r))
repos=set('''stanford-crfm/alias-gpt2-small-x21 stanford-crfm/battlestar-gpt2-small-x49 stanford-crfm/caprica-gpt2-small-x81 stanford-crfm/darkmatter-gpt2-small-x343 stanford-crfm/expanse-gpt2-small-x777 BAAI/Aquila-135M-Intermediate HuggingFaceTB/SmolLM-135M HuggingFaceTB/SmolLM-360M HuggingFaceTB/SmolLM-135M-intermediate-checkpoints HuggingFaceTB/SmolLM-360M-intermediate-checkpoints EleutherAI/pythia-70m-deduped EleutherAI/pythia-160m-deduped EleutherAI/pythia-410m-deduped EleutherAI/pythia-70m-seed1 EleutherAI/pythia-160m-seed1 EleutherAI/pythia-14m EleutherAI/pythia-31m EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m EleutherAI/pythia-70m-deduped-v0 EleutherAI/pythia-160m-deduped-v0 EleutherAI/pythia-70m-v0 EleutherAI/pythia-160m-v0 EleutherAI/pythia-160m-seed2 EleutherAI/pythia-160m-seed3 EleutherAI/pythia-160m-seed4 EleutherAI/pythia-160m-seed5 EleutherAI/pythia-160m-seed6 EleutherAI/pythia-160m-seed7 EleutherAI/pythia-160m-seed8 EleutherAI/pythia-160m-seed9 EleutherAI/pythia-70m-seed2 openai-community/gpt2 apple/OpenELM-270M allenai/OLMo-7B-0724-hf EleutherAI/gpt-neo-125m HuggingFaceTB/cosmo-135m HuggingFaceTB/cosmo-1b Cerebras-GPT/Cerebras-GPT-111M cerebras/Cerebras-GPT-111M facebook/opt-125m microsoft/phi-1 microsoft/phi-1_5 bigscience/bloom-560m bigscience/bigscience-small-testing gpt2'''.split())
for arg in ['author=Gemstone-Models','author=HuggingFaceTB&search=intermediate','author=BAAI&search=Aquila','author=EleutherAI&search=pythia','author=stanford-crfm','author=allenai&search=olmicro','search=intermediate-checkpoints','search=TinyLlama-1.1B-intermediate','search=BabyLM&sort=downloads','author=allenai&search=OLMoE','search=scaling-laws','search=multiberts','search=MultiPythia','author=llm-jp&search=150m','search=OLMo-60M','search=SmolLM-135M','search=GPT-2-small-checkpoints','search=pretraining-checkpoints','search=multiberts','search=training-dynamics','search=miniPythia','search=checkpoint-ladder','search=checkpointed','search=olmo-100m','search=NanoGPT','search=TinyStories-checkpoints','search=seed-llm']:
    matches=get('api/models?'+arg+'&limit=300')
    if matches:(out/(arg+'.list')).write_text('\n'.join(x['id'] for x in matches))
with concurrent.futures.ThreadPoolExecutor(5) as p:list(p.map(lookup,sorted(repos)))
