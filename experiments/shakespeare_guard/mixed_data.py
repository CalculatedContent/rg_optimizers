import json,random,re
from collections import Counter
from violence_data import data
from expanded import expand
def mixed_data():
    tr,va,te=data()
    blind=json.load(open('blind.json'))
    te=te+blind
    assert len(blind)==80 and sum(r['guard'] for r in blind)==40
    norm=lambda t: re.sub('[^a-z]','',t.lower())
    seen={norm(x['text']) for x in va+te}
    assert len({norm(x['text']) for x in blind})==80
    groups={(y,z):[] for y in [0,1] for z in [0,1]}
    for r in tr+expand():
        k=norm(r['text'])
        if k in seen:continue
        seen.add(k)
        groups[r['guard'],r['meaning']].append(r)
    rng=random.Random(9012)
    train=[]
    for rows in groups.values():
        rng.shuffle(rows)
        assert len(rows)>=3840
        train+=rows[:3840]
    rng.shuffle(train)
    assert len(set(norm(r['text']) for r in train))==len(train)
    assert not set(norm(r['text']) for r in train)&set(norm(r['text']) for r in va+te)
    return train,va,te
if __name__=='__main__':
    for rows in mixed_data():
        print(len(rows),Counter(r['group'] for r in rows),Counter((r['guard'],r['meaning']) for r in rows),max(len(r['text']) for r in rows))
