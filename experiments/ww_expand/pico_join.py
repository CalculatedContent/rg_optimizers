"""Complete archived Pico rows while retaining the original K and Q measurements."""
import numpy as np
import pandas as pd

def augment(old,index,all_fits,files):
    assert set(files.uid)==set(index[index.family.eq('Pico')].uid)
    assert len(files)==376 and files.uid.is_unique
    assert len(all_fits)==376*12*7*2
    assert files.set_index('uid').weights_sha256.eq(index.set_index('uid').loc[files.uid,'weights_sha256']).all()
    np.testing.assert_allclose(files.ppl,index.set_index('uid').loc[files.uid,'ppl'],atol=0,rtol=1e-14)
    keys=['uid','role','block','estimator']
    kq=all_fits.role.isin(['K','Q'])
    pairs=old[old.family.eq('Pico')].merge(all_fits[kq],on=keys,suffixes=('_old','_repeat'),validate='1:1')
    assert len(pairs)==376*12*2*2
    for key in ['M','N','model','step']:assert pairs[key+'_old'].equals(pairs[key+'_repeat'])
    pairs['mask_diff']=pairs.valid_old.ne(pairs.valid_repeat)
    pairs['abs_difference']=abs(pairs.alpha_old-pairs.alpha_repeat)
    pairs['rank_rel_difference']=abs(pairs.er_old/pairs.er_repeat-1)
    pairs['lambda_rel_difference']=abs(pairs.lambda_max_old/pairs.lambda_max_repeat-1)
    # Tolerate the numerical epsilon used by the original WW entropy diagnostic.
    assert pairs.rank_rel_difference.max()<1e-4 and pairs.lambda_rel_difference.max()<1e-4
    print('Pico check',pairs.groupby('estimator').agg(paired=('uid','size'),changed=('mask_diff','sum'),max_alpha_diff=('abs_difference','max'),max_er_diff=('rank_rel_difference','max'),max_lmax_diff=('lambda_rel_difference','max')).to_string(),flush=True)
    # Historical K/Q results are retained, so that all earlier curves can be reproduced.
    old=pd.concat([old,all_fits.loc[~kq,old.columns]],ignore_index=True)
    pico=index.family.eq('Pico')
    index.loc[pico,'scope']='block'
    index.loc[pico,'roles']='K,Q,V,O,up,gate,down'
    for col in ['source','run_id','raw_file','raw_pack','raw_sha256']:
        index.loc[pico,'pico_'+col]=index.loc[pico,'uid'].map(files.set_index('uid')[col])
    return old,index,pairs[keys+['model_old','step_old','valid_old','valid_repeat','alpha_old','alpha_repeat','mask_diff','abs_difference','rank_rel_difference','lambda_rel_difference']]
