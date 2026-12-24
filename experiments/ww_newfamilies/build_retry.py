"""Select explicit previously submitted records for retry. Takes batch, then models or model@step."""
import csv,sys,re
from workflow import build
tag=sys.argv[1]
assert re.fullmatch('retry[a-z0-9]+',tag)
select=set(sys.argv[2:])
planned=list(csv.DictReader(open('plan.csv')))
def matches(r):
    return {r['model'],r['model']+'@'+r['step']} & select
rows=[r for r in planned if matches(r)]
assert rows and set.union(*(matches(r) for r in rows))==select
with open(tag+'.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
build(tag)
print('Retry',tag,len(rows))
