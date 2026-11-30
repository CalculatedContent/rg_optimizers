"""Match replayed spectra to archived fits, then compare competing tail lengths on untrimmed spectra."""
import argparse
import json
import os
from pathlib import Path
import sys
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pandas as pd
import torch
from weightwatcher.constants import EVALS_THRESH
from weightwatcher.WW_powerlaw import WWFit

HERE=Path(__file__).resolve().parent
QKV="transformer.h.0.attn.c_attn.weight"
ANCHOR=[20000,20500,21000,21500]


def characterize(step,ev):
    valid=ev[ev>EVALS_THRESH];fit=WWFit(valid); n=len(valid)
    support=n-np.arange(len(fit.xmins))
    small=np.where((support>=10)&(support<=32))[0]
    broad=np.where(support>=n/2)[0]
    ismall=small[np.argmin(fit.Ds[small])]; ibroad=broad[np.argmin(fit.Ds[broad])]
    win=np.argmin(fit.Ds); row=dict(step=step,N=len(ev),n_eligible=n,k=support[win],alpha=fit.alpha,
                                    D=fit.D,xmin=fit.xmin,xmax=ev[-1],rank_one_ratio=ev[-1]/ev[-2])
    for name,i in (('small_best',ismall),('broad_best',ibroad),('fixed_19',n-19),('fixed_124',n-124)):
        row[name+'_k']=support[i];row[name+'_xmin']=fit.xmins[i];row[name+'_D']=fit.Ds[i];row[name+'_alpha']=fit.alphas[i]
    row['D_short_minus_broad']=fit.Ds[ismall]-fit.Ds[ibroad]
    row['D_19_minus_124']=fit.Ds[n-19]-fit.Ds[n-124]
    return row, pd.DataFrame(dict(step=step,k=support,xmin=fit.xmins,alpha=fit.alphas,D=fit.Ds))


def compare(i,j,weights,spectra):
    wi,wj=weights[str(i)].astype(float),weights[str(j)].astype(float)
    def gram(w): return w.T@w if w.shape[1]<=w.shape[0] else w@w.T
    ge,gj=gram(wi),gram(wj);a,b=spectra[str(i)],spectra[str(j)]
    assert np.min(a)>0 and np.min(b)>0
    lr=np.log(b/a); ordered_both=np.sort(np.r_[a,b])
    sumdiff=np.sort(abs(lr))
    return dict(step_before=i,step_after=j,
                relative_weight_frob=np.linalg.norm(wj-wi)/np.linalg.norm(wi),
                relative_gram_frob=np.linalg.norm(gj-ge)/np.linalg.norm(ge),
                relative_gram_op=np.linalg.norm(gj-ge,ord=2)/np.linalg.norm(ge,ord=2),
                eigenvalue_empirical_D=np.max(np.abs(np.searchsorted(a,ordered_both,side='right')-np.searchsorted(b,ordered_both,side='right')))/len(a),
                median_abs_rank_eigenvalue_pct=100*np.median(abs(b/a-1)),
                p90_abs_rank_eigenvalue_pct=100*np.quantile(abs(b/a-1),.90),
                max_abs_rank_eigenvalue_pct=100*np.max(abs(b/a-1)), eigen_rank_max_movement=1+np.argmax(abs(b/a-1)),
                median_abs_delta_log=np.median(sumdiff),p90_abs_delta_log=np.quantile(sumdiff,.9),max_abs_delta_log=sumdiff[-1],
                trace_change_pct=100*(np.sum(b)/np.sum(a)-1),lambda_max_change_pct=100*(b[-1]/a[-1]-1),
                top_six_max_abs_eigen_pct=100*np.max(abs(b[-6:]/a[-6:]-1)),
                top_six_gap_ratio_max_abs_pct=100*np.max(abs((b[-6:]/b[-7:-1])/(a[-6:]/a[-7:-1])-1)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--references',type=Path,default=HERE/'original_layer_reference.csv')
    p.add_argument('--metrics',type=Path,default=HERE/'original_loss_reference.csv')
    p.add_argument('--extractor-dir',type=Path,default=HERE)
    p.add_argument('--adapter-dir',type=Path,default=HERE)
    a=p.parse_args();sys.path[:0]=[str(a.extractor_dir.resolve()),str(a.adapter_dir.resolve())]
    from extract_matrix import extract_matrix
    from adapter import fit_spectrum
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ref=pd.read_csv(a.references).query("arm=='sgdm' and seed==1342").set_index(['step','layer'])
    checked=[]; all_spec={}
    for step in ANCHOR:
        with np.load(a.root/f'matrices_{step}.npz') as pack:
            assert len(pack.files)==18
            for key in pack.files:
                ev,fit=extract_matrix(torch.from_numpy(pack[key]))
                old=ref.loc[(step,key)]
                row=dict(step=step,layer=key,N=fit['num_evals'],raw_N=old.N,k=fit['num_pl_spikes'],raw_k=old.k,
                         alpha=fit['alpha'],raw_alpha=old.alpha,D=fit['D'],raw_D=old.D)
                checked.append(row);all_spec[f'{step}__{key}']=ev
    checks=pd.DataFrame(checked);checks.to_csv(a.root/'archived_fit_checks.csv',index=False,float_format='%.12g')
    assert len(checks)==72 and checks.k.eq(checks.raw_k).all() and checks.N.eq(checks.raw_N).all()
    assert (checks.alpha-checks.raw_alpha).abs().max()<1e-4 and (checks.D-checks.raw_D).abs().max()<1e-5
    np.savez_compressed(a.root/'anchor_spectra.npz',**all_spec)
    metric_ref=pd.read_csv(a.metrics).query('seed==1342').set_index('step')
    comparisons=pd.DataFrame(json.loads((a.root/'metrics.json').read_text())).set_index('step').join(
        metric_ref[['test_ce_nats_per_character','validation_ce_nats_per_character']])
    comparisons['test_ce_delta']=comparisons.test_loss-comparisons.test_ce_nats_per_character
    comparisons['validation_ce_delta']=comparisons.validation_loss-comparisons.validation_ce_nats_per_character
    assert comparisons.test_ce_delta.abs().max()<1e-5 and comparisons.validation_ce_delta.abs().max()<1e-5
    comparisons.to_csv(a.root/'archived_loss_checks.csv',float_format='%.12g')
    spectra={}; profiles=[]; details=[]; fits=[]
    with np.load(a.root/'qkv_weights_50.npz') as weights:
        for step in range(20000,21501,50):
            ev=all_spec.get(f'{step}__{QKV}')
            if ev is None: ev=extract_matrix(torch.from_numpy(weights[str(step)]))[0]
            spectra[str(step)]=ev
            row,candidates=characterize(step,ev);profiles.append(row);details.append(candidates)
            if step in ANCHOR:
                raw,_,clipped=fit_spectrum(ev)
                candidates['distance_to_min']=candidates.D-candidates.D.min()
                raw_alt=candidates.iloc[np.argmin(abs(candidates.xmin-clipped['xmin']))]
                fits.append(dict(step=step,raw_alpha=raw['alpha'],raw_k=raw['k_retained'],raw_D=raw['D'],
                    clipped_alpha=clipped['alpha'],clipped_k=clipped['k_retained'],clipped_D=clipped['D'],
                    removed=clipped['actual_removed'],full_D_at_clipped_xmin=raw_alt.D,full_alpha_at_clipped_xmin=raw_alt.alpha))
        pairs=[(i,i+50) for i in range(20000,21500,50)]+[(i,i+500) for i in ANCHOR[:-1]]
        pd.DataFrame([compare(i,j,weights,spectra) for i,j in pairs]).to_csv(a.root/'spectrum_changes.csv',index=False,float_format='%.12g')
    np.savez_compressed(a.root/'qkv_spectra_50.npz',**spectra)
    pd.DataFrame(profiles).to_csv(a.root/'qkv_profiles.csv',index=False,float_format='%.12g')
    pd.concat(details).drop(columns=['distance_to_min'],errors='ignore').to_csv(a.root/'qkv_cutoff_candidates.csv.gz',index=False,float_format='%.12g')
    pd.DataFrame(fits).to_csv(a.root/'anchor_clipping.csv',index=False,float_format='%.12g')
    print('72 original ranks and counts reproduced; max abs deviations',
          float((checks.alpha-checks.raw_alpha).abs().max()),float((checks.D-checks.raw_D).abs().max()))
    print(pd.DataFrame(profiles).query('step in @ANCHOR')[['step','k','alpha','small_best_k','small_best_D','broad_best_k','broad_best_D','D_short_minus_broad','rank_one_ratio']].to_string(index=False))


if __name__=='__main__': main()
