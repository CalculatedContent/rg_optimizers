"""Check digest-verified modal records, dimensions, bounds and table joins offline."""
import csv
import numpy as np
from load import D,load
def rows(p):
    with p.open() as fp:
        return list(csv.DictReader(fp))
def main():
    meta={r['label']:r for block in ('atlas','extra') for r in rows(D.parent/(block+'.csv'))}
    data=load()
    manifests={}
    for name in ('matches','language','mlp','sg1344','jepa1k','jepa22k'):
        file=D/(name+'.csv')
        if not file.exists():continue
        for r in rows(file):
            k=r['label']
            assert k not in manifests and 0<=float(r['relative_l2'])<=1e-10
            manifests[k]=r
    matrix={r['label']:r for r in rows(D/'per_matrix.csv')}
    perf={r['label']:r for r in rows(D/'performance.csv')}
    assert len(meta)==1768 and data.keys()==manifests.keys()==matrix.keys()<=meta.keys()==perf.keys()
    pairs=0
    for k,t in data.items():
        m,n=[int(meta[k][f]) for f in ('m','n')]
        d=t['dimension'][:,None]
        assert sorted(d[:,0])==[m,n] and t['entropy'].shape==(2,m)
        mask=np.isfinite(t['entropy'])
        assert np.array_equal(mask[0],mask[1])
        for field in ('ipr','pr_normalized','ww_localization','max_mass'):
            assert np.array_equal(mask,np.isfinite(t[field]))
        count=int(mask[0].sum())
        assert count==int(matrix[k]['valid'])==int(manifests[k]['valid_modes'])
        pairs+=count
        assert ((t['ipr']<=t['max_mass']+1e-12) | ~mask).all()
        assert ((t['max_mass']**2<=t['ipr']+1e-12) | ~mask).all()
        assert np.allclose(t['ww_participation'][mask]**4,t['pr'][mask])
        for a in (t['entropy'],t['pr_normalized'],t['ww_localization']/d,t['max_mass']):
            assert np.all((a[mask]>0)&(a[mask]<=1+1e-12))
        for flag in ('H','P','L','peak','three','four'):
            r=matrix[k];both,either,top=[int(r[flag+'_'+kind]) for kind in ('both','either','in_top_count')]
            assert 0<=max(both,top)<=either<=count
    table=rows(D/'coverage.csv')
    for field,expected in [('valid_pairs',pairs),('vectors_available',len(data)),('matrices',len(meta)),
                           ('both_available',sum(bool(perf[k]['source']) for k in data)),
                           ('performance_available',sum(bool(r['source']) for r in perf.values()))]:
        assert sum(int(r[field]) for r in table)==expected
    if 'K1' in matrix:
        assert [int(matrix['K1'][k]) for k in ('H_either','H_both','three_either','three_both','three_in_top_count')]==[17,0,27,2,7]
    print('Verified',len(data),'of',len(meta),'labels with',pairs,'valid U/V pairs')
if __name__=='__main__':main()
