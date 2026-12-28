"""Check the shape and weight identities of all 300B C4 runs near the 1.3B rung."""
from refs import read, one, ThreadPoolExecutor, json, Path

models = read('/api/models?author=open-sci&limit=1000')
repos = sorted(m['id'] for m in models if m['id'].startswith('open-sci/open-sci-ref-v0.01-')
               and '-c4-300B-4096' in m['id'] and any(x in m['id'] for x in ('-1.3b-', '-1.7b-')))
details = {}
for repo in repos:
    refs = read('/api/models/'+repo+'/refs')
    tasks = [(repo,x['targetCommit'],[x['name']]) for k in ('tags','branches') for x in refs[k]]
    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(one,tasks))
    main, = [v for v in data if 'main' in v['tags']]
    cfg = read('/'+repo+'/resolve/'+main['sha']+'/config.json')
    print('LAYOUT', repo, cfg['intermediate_size'], cfg['_name_or_path'], main['weight'], sorted(set(x['size'] or 0 for x in data)))
    for other, prior in details.items():
        common = {x['weight'] for x in data} & {x['weight'] for x in prior['rows']}
        print('OVERLAP',repo,other,len(common-{None}))
    details[repo] = {'rows':data, 'config':cfg}
Path('layouts.json').write_text(json.dumps(details,indent=2)+'\n')
