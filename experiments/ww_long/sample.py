"""Choose time strata before looking at any scores. Inventory files come from survey.py."""
import json,re,csv,sys
from pathlib import Path
from openelm import rows as apple
def pick(a,k):
    if len(a)<=k:return a
    return [a[round(i*(len(a)-1)/(k-1))] for i in range(k)]
def plan(name):
    if name.startswith('OpenELM'):return apple(name)
    a=json.load(open('survey/'+name+'.json'))
    tags={}
    for ref,sha in a['refs'].items():
        m=re.fullmatch(r'(?:stage1-)?step[-_]?(\d+)(?:-tokens\d+B)?',ref)
        if m and int(m[1])>0:
            tags[int(m[1])]=(ref,sha)
    steps=sorted(tags)
    assert len(steps)>=5, name
    if name.startswith('Gemstone'):
        early=pick([x for x in steps if x<=49*477],8)
        late=pick([x for x in steps if x>49*477],8)
        use=early+late
    elif name.startswith('hubble'):
        early=pick([x for x in steps if 2000<=x<=48000],8)
        late=pick([x for x in steps if x>48000],8)
        use=early+late
    elif name=='OLMo-1B':
        use=pick([x for x in steps if x<330000],3)+pick([x for x in steps if x>=330000],5)
    else:use=pick(steps,8 if name.endswith(('-1b','1B','400m')) else 16)
    assert len(use)>=5 and len(set(tags[x][1] for x in use))==len(use)
    return [dict(model=name,repo=a['repo'],main=a['main'],tag=tags[x][0],step=x,revision=tags[x][1],available=len(steps)) for x in use]
if __name__=='__main__':
    names=list(json.load(open('repos.json')))+['OpenELM-270M','OpenELM-450M']
    lines=[q for n in names for q in plan(n)]
    with open('plan.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(lines[0]));w.writeheader();w.writerows(lines)
    print([(k,len(plan(k))) for k in names])
