"""Verify archived TinyStories matrices, estimator pairing and weighted means."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from run import models

def audit(root=Path(__file__).resolve().parent):
    summary=pd.read_csv(root/'alpha_vs_perplexity.csv').set_index(['uid','estimator','scope'],verify_integrity=True)
    assert len(summary)==112 and set(summary.index.get_level_values('uid'))==set(models)
    stats=[]
    for uid,repo in models.items():
        folder=root/'results'/uid
        meta=pd.read_csv(folder/'checkpoint.csv')
        assert len(meta)==1 and meta.uid.item()==uid and meta.repo.item()==repo
        for split in ('train','validation','test'):
            assert meta[split+'_targets'].item()==16384 and 1<=meta[split+'_ppl'].item()<math.inf
        df=pd.read_csv(folder/'matrices.csv.xz')
        assert meta.ww.item()=='8fcfe6d1b358b790921ea4e2d8050686bf1963d6'
        assert meta.revision.str.fullmatch('[a-f0-9]{40}').all()
        assert df.weight_sha256.str.fullmatch('[a-f0-9]{64}').all()
        assert set(df.uid)=={uid} and set(df.kind)=={'raw'}
        assert set(df.estimator)=={'mle','slope_mp'} and not df.duplicated(['estimator','matrix_id']).any()
        assert (df.groupby('matrix_id').size()==2).all()
        for col in ('weight_sha256','role','N','M','num_traps'):
            assert (df.groupby('matrix_id')[col].nunique()==1).all(),(uid,col)
        layers=int(df.block.max())+1
        label=uid.split('-',1)[1]
        assert layers=={'1Layer-21M':1,'2Layers-33M':2,'33M':4}.get(label,8)
        assert set(df.loc[df.role=='K','matrix_id'])==set(df.loc[df.matrix_id.str.endswith('k_proj.weight'),'matrix_id'])
        assert set(df.loc[df.role=='Q','matrix_id'])==set(df.loc[df.matrix_id.str.endswith('q_proj.weight'),'matrix_id'])
        expected={'transformer.wte.weight','transformer.wpe.weight','lm_head.weight'}
        for i in range(layers):
            expected.update(f'transformer.h.{i}.{x}.weight' for x in ('attn.attention.k_proj','attn.attention.q_proj','attn.attention.v_proj','attn.attention.out_proj','mlp.c_fc','mlp.c_proj'))
        assert expected==set(df.matrix_id),(uid,expected.symmetric_difference(df.matrix_id))
        for est,g in df.groupby('estimator'):
            stats.append([uid,est,len(g),sum(~g.analysis_complete),sum(~g.fit_ok),sum(g.fit_ok & ~g.erg_ok),sum(g.num_traps)])
            assert g.analysis_complete.all(),(uid,est,g.loc[~g.analysis_complete,'matrix_id'])
            for scope,roles in [('Keys',['K']),('Queries',['Q']),('K + Q',['K','Q']),('Whole model',None)]:
                part=g if roles is None else g[g.role.isin(roles)]
                if roles:
                    assert len(part)==layers*len(roles)
                fits=list(part[part.fit_ok].itertuples())
                row=summary.loc[(uid,est,scope)]
                assert row.total==len(part) and row.valid==len(fits)
                assert math.isclose(row.test_ppl,meta.test_ppl.item(),rel_tol=1e-11)
                if fits:
                    assert all(0<r.num_pl_spikes<=r.M<=r.N and r.alpha>1 for r in fits)
                    expected_a=math.fsum(r.alpha*r.num_pl_spikes/r.N for r in fits)/math.fsum(r.num_pl_spikes/r.N for r in fits)
                    assert math.isclose(expected_a,row.weighted_alpha,rel_tol=1e-11),(uid,est,scope)
                else:
                    assert pd.isna(row.weighted_alpha)
    print(pd.DataFrame(stats,columns=['model','estimator','matrices','incomplete','invalid','missing_erg','traps']).to_string(index=False))
    print(summary.groupby(['estimator','scope'])[['valid','total']].sum())
    print('Verified all 112 summaries.',sum(summary.weighted_alpha.isna()),'undefined means.')
if __name__=='__main__':
    audit()
