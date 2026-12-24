"""Synchronize checkpoints of one model before the next is allowed to start."""
import os,sys,time,requests
count=int(sys.argv[2])
url=os.environ['GITHUB_API_URL']+'/repos/'+os.environ['GITHUB_REPOSITORY']+'/actions/runs/'+os.environ['GITHUB_RUN_ID']+'/artifacts'
expected={sys.argv[1]+'-'+str(i) for i in range(count)}
for i in range(200):
    try:
        r=requests.get(url,params={'per_page':100},headers={'Authorization':'Bearer '+os.environ['GH_TOKEN']},timeout=22)
        r.raise_for_status()
        names={a['name'] for a in r.json()['artifacts']}
        if not (expected-names):break
        if i%10==0:print('WAITING',sorted(expected-names),flush=True)
    except requests.RequestException as e:print('Retry listing artifact names',str(e)[:100],flush=True)
    time.sleep(8)
else:raise RuntimeError('Did not receive all checkpoint shards before timeout')
