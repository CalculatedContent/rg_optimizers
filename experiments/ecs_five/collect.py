import json,math,pathlib,sys,csv
def collect(name):
    path=pathlib.Path('out')/name
    rows={f.stem:json.loads(f.read_text()) for f in path.glob('*.json')}
    base=rows.pop('baseline'); joint=rows.pop('joint')
    assert all(r['targets']==16384 and math.isclose(math.exp(r['nll']),r['ppl']) for r in [base,joint,*rows.values()])
    b=base['nll']
    delta=joint['nll']-b
    singles=[r for k,r in rows.items() if not k.startswith('block_')]
    blocks=[r for k,r in rows.items() if k.startswith('block_')]
    assert len(blocks)==dict(gpt2=12,llama=16,gemma=26,smol=30,tiny=22)[name]
    assert len(singles)==len(blocks)*(6 if name=='gpt2' else 7)
    for group in (singles,blocks):
        rr={k:v for row in group for k,v in row['ranks'].items()}
        assert rr.keys()==joint['ranks'].keys()
        assert all(rr[k][:2]==v[:2] for k,v in joint['ranks'].items())
    with open(name+'.csv','w') as f:
        w=csv.writer(f);w.writerow(['variant','loss','perplexity','delta','ranks'])
        for r in [base,joint,*sorted(rows.values(),key=lambda x:-x['nll'])]:
            w.writerow([r['tag'],r['nll'],r['ppl'],r['nll']-b,json.dumps(r['ranks'])])
    print(name,'baseline',b,base['ppl'],'joint',joint['nll'],joint['ppl'],'delta',delta)
    for label,group in [('matrix',singles),('block',blocks)]:
        s=math.fsum(r['nll']-b for r in group)
        print(label,len(group),'sum',s,'predicted PPL',math.exp(b+s),'ratio',delta/s if s else None,'excess',delta-s)
for name in sys.argv[1:]:collect(name)
