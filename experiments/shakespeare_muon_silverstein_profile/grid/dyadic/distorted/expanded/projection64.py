"""Compare truncated-SVD projection of the known synthetic subspace on the expanded panel."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import tables, HERE, BASE
sys.path.insert(0,str(BASE))
import vectors

def main():
    studies=tables([128,160,384],True)
    data=pd.concat([x.assign(stage=name) for name,x in studies.items()],ignore_index=True)
    records=[]
    refs=vectors.profile(data,records)
    rows=pd.DataFrame(records)
    assert len(rows)==((data.scenario!='MP')&data.resolved).sum()
    out=pd.concat([rows,refs[refs.scenario!='MP']],ignore_index=True)
    keys=['width','seed','scenario','stage','method']
    assert not out.duplicated(keys).any()
    fields=[c for c in out if c not in keys]
    results=[]
    for stage,g in out.groupby('stage'):
        for width,block in [('all',g),*g.groupby('width')]:
            for method,q in block.groupby('method'):
                results.append(dict(stage=stage,width=width,method=method,N=len(q),**q[fields].mean().to_dict()))
            if width=='all':continue
            for i,part in enumerate([block[block.seed<32],block[block.seed>=32]]):
                file=HERE/f'vectors_{stage}_{width}_{i}.csv.gz'
                part.to_csv(file,index=False,float_format='%.8g',compression={'method':'gzip','mtime':0})
                assert file.stat().st_size<425000
    output=pd.DataFrame(results)
    output.to_csv(HERE/'projection.csv',index=False,float_format='%.10g')
    print(output[output.width=='all'][['stage','method','N','rank','projection_f1','relative_F_error','left_entropy','left_PR','rotated_entropy']].round(4).to_string(index=False))

if __name__=='__main__':main()
