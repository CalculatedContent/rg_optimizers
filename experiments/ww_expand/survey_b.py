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
    if repo.startswith(('BAAI','mcxfrank')):
        for file in r['files']:
            if file.endswith('/config.json'):
                r['sample_config']=get(repo+'/raw/'+m['sha']+'/'+file);break
    if repo.startswith("BAAI"):
        r["tok"] = requests.get("https://huggingface.co/"+repo+"/raw/"+m['sha']+"/pretrain/iter_0250000_hf/tokenization_qwen.py",timeout=15).text[:8000]
    print(repo,len(tags),str(list(tags)[:2]),len(r['files']),str(r['files'][:4]),flush=True)
    (out/(repo.replace('/','__')+'.json')).write_text(json.dumps(r))
repos=['BAAI/Aquila-135M-Intermediate', 'BabyLM-community/babylm-baseline-100m-gpt2', 'BabyLM-community/babylm-baseline-10m-gpt2', 'BigTMiami/amazon_pretraining_500k_checkpoints', 'EleutherAI/pythia-14m-deduped', 'EleutherAI/pythia-14m-seed1', 'EleutherAI/pythia-14m-seed2', 'EleutherAI/pythia-14m-seed3', 'EleutherAI/pythia-14m-seed4', 'EleutherAI/pythia-14m-seed5', 'EleutherAI/pythia-14m-seed6', 'EleutherAI/pythia-14m-seed7', 'EleutherAI/pythia-14m-seed8', 'EleutherAI/pythia-14m-seed9', 'EleutherAI/pythia-31m-deduped', 'EleutherAI/pythia-31m-seed1', 'EleutherAI/pythia-31m-seed2', 'EleutherAI/pythia-31m-seed3', 'EleutherAI/pythia-31m-seed4', 'EleutherAI/pythia-31m-seed5', 'EleutherAI/pythia-31m-seed6', 'EleutherAI/pythia-31m-seed7', 'EleutherAI/pythia-31m-seed8', 'EleutherAI/pythia-31m-seed9', 'EleutherAI/pythia-70m-deduped', 'EleutherAI/pythia-70m-seed1', 'EleutherAI/pythia-70m-seed2', 'EleutherAI/pythia-70m-seed3', 'EleutherAI/pythia-70m-seed4', 'EleutherAI/pythia-70m-seed5', 'EleutherAI/pythia-70m-seed6', 'EleutherAI/pythia-70m-seed7', 'EleutherAI/pythia-70m-seed8', 'EleutherAI/pythia-70m-seed9', 'Gemstone-Models/Gemstone-256x23', 'Gemstone-Models/Gemstone-256x27', 'Gemstone-Models/Gemstone-256x71', 'Gemstone-Models/Gemstone-256x80', 'Gemstone-Models/Gemstone-384x13', 'Gemstone-Models/Gemstone-384x36', 'Gemstone-Models/Gemstone-512x11', 'Gemstone-Models/Gemstone-512x12', 'Gemstone-Models/Gemstone-512x13', 'Gemstone-Models/Gemstone-512x14', 'Gemstone-Models/Gemstone-512x16', 'Gemstone-Models/Gemstone-768x3', 'Gemstone-Models/Gemstone-768x45', 'Mostafa8Mehrabi/qwen3-30m-tinystories-checkpoints', 'Shamima/babylm-2026-multilingual-uniform-100M', 'Shamima/babylm-2026-multilingual-uniform-100M-v2', 'Shamima/babylm-2026-multilingual-v3-quality-filter', 'Tiiao/pretraining-spectral-regime-checkpoints', 'VenkataRamanaKurumallajaddangi/350m-tinystories-checkpoints', 'WattsIshaan/OLMo-60m-192B-adamw-cosine', 'WattsIshaan/OLMo-60m-192B-adamw-cosine-10percent', 'WattsIshaan/OLMo-60m-192B-adamw-cosine-lr1e-3', 'WattsIshaan/OLMo-60m-192B-adamw-cosine-lr3e-3', 'WattsIshaan/OLMo-60m-192B-adamw-cosine-lr6e-4', 'WattsIshaan/OLMo-60m-192B-adamw-wsd-10percent', 'WattsIshaan/OLMo-60m-192B-sam-cosine', 'amosluna/babylm-2026-b0-seed1337', 'amosluna/babylm-2026-p1-seed42', 'amosluna/babylm-2026-pstar-seed42', 'amosluna/babylm-2026-taam-seed42', 'credible-ai/olmo2-60M-288domains-dirichlet', 'credible-ai/olmo2-60M-288domains-vertex', 'hagora-30/Building-LLM-Pretraining-Checkpoints', 'lilywchen/batch-concentration-pretraining-checkpoints', 'llm-slice/blm-gpt2s-90M-s42', 'mcxfrank/childes-gpt2-ladder', 'qyxu1994/babylm-2026-strict-small-baseline', 'qyxu1994/babylm-2026-strict-small-dialogue-heavy', 'rustikkabirov/chinchilla-pretraining-checkpoints', 'submarat/gpt2-small-fineweb-edu-10b-checkpoints', 'szang18/video-pretraining-checkpoints']
with concurrent.futures.ThreadPoolExecutor(5) as p:list(p.map(lookup,sorted(repos)))
