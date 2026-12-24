from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
import json, os, re,time
api=HfApi()
plan={}
for size in ('tiny','small','medium'):
    repo='pico-lm/pico-decoder-'+size
    branch=repo.split('/')[1]+'-1'
    snaps={}
    def digest(sha):
        for i in range(5):
            try: return get_hf_file_metadata(hf_hub_url(repo,'model.safetensors',revision=sha)).etag
            except Exception:
                if i==4: raise
                time.sleep(2**i)
    for ref in sorted(api.list_repo_refs(repo).branches,key=lambda b:b.name!=branch):
        history=api.list_repo_commits(repo,revision=ref.target_commit)
        for c in history:
            if 'Saving HF Model' in c.title:
                step=int(re.search(r'Step (\d+)',c.title)[1])
            elif 'trained to 125k steps' in c.title: step=125000
            else: continue
            row=dict(size=size,repo=repo,step=step,revision=c.commit_id,tip=ref.target_commit,branch=ref.name,aliases=[])
            group=snaps.setdefault(step,[])
            for old in group:
                if old['revision']==c.commit_id or digest(old['revision'])==digest(c.commit_id):
                    old['aliases'].append(c.commit_id)
                    break
            else: group.append(row)
    assert set(range(0,max(snaps)+1,1000))<=set(snaps)
    print(size,len(snaps),max(snaps),'extras',[(k,len(v)) for k,v in snaps.items() if len(v)>1 or k%1000])
    for i,row in enumerate(x for k in sorted(snaps) for x in snaps[k]):
        plan.setdefault(f'{size}-{i//10:02d}',[]).append(row)
json.dump(plan,open('plan.json','w'),indent=1)
with open(os.environ['GITHUB_OUTPUT'],'a') as out:
    print('shards='+json.dumps(list(plan)),file=out)
