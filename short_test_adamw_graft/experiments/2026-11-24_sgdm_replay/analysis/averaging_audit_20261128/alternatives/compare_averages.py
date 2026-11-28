#!/usr/bin/env python3
"""Retrospective sensitivity audit of existing Shakespeare PL fits.

No optimizer updates, spectral refits, or hyperparameter selection are performed.
Every estimator is applied to all three optimizer cohorts and all 41 checkpoints.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT.parent / 'downloaded_inputs'
METHODS = {
 'confidence_arithmetic': 'Original: normalized sqrt(n_tail)/(D+0.02), arithmetic mean of ordinary fitted alpha.',
 'equal_arithmetic': 'Equal weight per unique matrix; ordinary arithmetic mean.',
 'equal_median': 'Median of 18 ordinary alpha values; average middle two values for an even count.',
 'confidence_median': 'Left-continuous empirical inverse-CDF median: smallest alpha with cumulative normalized confidence weight >=0.5; no interpolation.',
 'tail_count_arithmetic': 'Arithmetic mean weighted by n_tail, without the KS term.',
 'confidence_geometric': 'exp(sum normalized original confidence weight * log(alpha)); changes estimand to geometric mean.',
 'confidence_harmonic_excess': '1+1/sum(p/(alpha-1)); only defined when every included alpha>1. Model-dependent diagnostic, not a proven pooled spectral MLE.',
 'confidence_trimmed_10pct': 'Trim exactly 10% of normalized original weight from each alpha tail; fractionally retain boundary observations and renormalize the remaining 80%.',
 'equal_family_confidence': 'Original confidence weighting within each of six matrix families, followed by equal family weights 1/6; embeddings therefore receive one-third total weight.',
 'family_count_locked_confidence': 'Original confidence weighting within each family, followed by fixed architecture-count family weights n_family/18.',
 'fixed_2000_confidence': 'Freeze each seed/arm matrix normalized confidence weights at the prespecified 2000-update budget and use those weights at every time. Diagnostic only; earlier-than-2000 values use future weights.',
}


def blob_sha(data):
 return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()


def family(name):
 if name=='transformer.wte.weight':return 'Token embedding'
 if name=='transformer.wpe.weight':return 'Position embedding'
 if '.attn.c_attn.' in name:return 'QKV'
 if '.attn.c_proj.' in name:return 'Attention output'
 if '.mlp.c_fc.' in name:return 'MLP expansion'
 if '.mlp.c_proj.' in name:return 'MLP projection'
 raise ValueError(name)


def raw_results(source):
 manifest=json.loads((source/'data/source_manifest.json').read_text())
 manifest_by_local={m['local_path']:m for m in manifest}
 cohorts=json.loads((source/'data/cohorts.json').read_text())
 inventory=[];groups={}
 for cohort in cohorts:
  arm=cohort['arm']
  for seed in range(1340,1345):
   candidates=list((source/f'data/raw/{arm}/runs/seed_{seed}').rglob('result.json'))
   assert len(candidates)==1,(arm,seed,candidates)
   file=candidates[0];raw=file.read_bytes();local=str(file.relative_to(source))
   expected=manifest_by_local[local]
   assert blob_sha(raw)==expected['git_blob_sha']
   assert hashlib.sha256(raw).hexdigest()==expected['sha256']
   data=json.loads(raw);assert data['completed'] and data['seed']==seed
   assert len(data['history'])==41
   inventory.append(dict(arm=arm,seed=seed,source_file=local,repository_path=expected['repository_path'],
                         commit=cohort['commit'],git_blob_sha=expected['git_blob_sha'],sha256=expected['sha256']))
   for h in data['history']:
    matrices=h['alpha']['matrices'];assert len(matrices)==18
    names=[m['matrix'] for m in matrices]
    assert len(set(names))==18 and 'lm_head.weight' not in names
    rows=[]
    for m in matrices:
     assert len(m['fits'])==1
     f=m['fits'][0];assert f['status']=='success'
     a,d,n=float(f['alpha']),float(f['D']),int(f['num_pl_spikes'])
     assert math.isfinite(a) and math.isfinite(d) and d>=0 and n>0
     rows.append(dict(matrix=m['matrix'],family=family(m['matrix']),alpha=a,D=d,n_tail=n,
                      weight=math.sqrt(n)/(d+.02)))
    rows=sorted(rows,key=lambda r:r['matrix'])
    weights=np.array([r['weight'] for r in rows]);weights/=weights.sum()
    groups[(arm,seed,h['step'])]=dict(rows=rows,alpha=np.array([r['alpha'] for r in rows]),
                                     weights=weights,validation_accuracy=h['validation']['next_character_accuracy'],
                                     validation_ce=h['validation']['loss_nats_per_character'])
 return groups,inventory


def weighted_median(a,p):
 idx=np.argsort(a,kind='stable');cum=np.cumsum(p[idx])
 return float(a[idx[min(np.searchsorted(cum,.5,side='left'),len(a)-1)]])


def trimmed_mean(a,p):
 idx=np.argsort(a,kind='stable');b=a[idx];q=p[idx]
 upper=np.cumsum(q);lower=upper-q
 kept=np.maximum(0.,np.minimum(upper,.9)-np.maximum(lower,.1))
 assert abs(kept.sum()-.8)<1e-10
 return float(np.dot(b,kept)/kept.sum())


def compute(g,fixed):
 a,p=g['alpha'],g['weights'];n=np.array([r['n_tail'] for r in g['rows']])
 by_family=defaultdict(list)
 for i,r in enumerate(g['rows']):by_family[r['family']].append(i)
 family_means={f:float(np.dot(a[ix],p[ix])/p[ix].sum()) for f,ix in by_family.items()}
 result=dict(confidence_arithmetic=float(np.dot(a,p)),equal_arithmetic=float(a.mean()),
             equal_median=float(np.median(a)),confidence_median=weighted_median(a,p),
             tail_count_arithmetic=float(np.average(a,weights=n)),
             confidence_geometric=float(np.exp(np.dot(np.log(a),p))) if np.all(a>0) else None,
             confidence_harmonic_excess=float(1+1/np.dot(p,1/(a-1))) if np.all(a>1) else None,
             confidence_trimmed_10pct=trimmed_mean(a,p),
             equal_family_confidence=float(np.mean(list(family_means.values()))),
             family_count_locked_confidence=float(sum(len(by_family[f])/18*v for f,v in family_means.items())),
             fixed_2000_confidence=float(np.dot(a,fixed)))
 assert set(result)==set(METHODS)
 leave={f:float(np.average([r['alpha'] for r in g['rows'] if r['family']!=f],
                          weights=[r['weight'] for r in g['rows'] if r['family']!=f])) for f in by_family}
 return result,leave


def summary(values):
 x=np.array([v for v in values if v is not None],dtype=float)
 out=dict(n_valid=len(x),mean=float(x.mean()) if len(x) else None,sample_sd=None,ci95_half=None,ci95_low=None,ci95_high=None)
 if len(x)>1:
  sd=float(x.std(ddof=1));half=float(t.ppf(.975,len(x)-1)*sd/math.sqrt(len(x)))
  out.update(sample_sd=sd,ci95_half=half,ci95_low=out['mean']-half,ci95_high=out['mean']+half)
 return out


def write_csv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=DEFAULT_SOURCE);args=p.parse_args()
 ROOT.mkdir(parents=True,exist_ok=True)
 # Finite alternatives are defined before any numeric summaries are computed.
 spec=dict(methods=METHODS,trim_fraction_each_tail=.10,ks_regularizer=.02,seeds=list(range(1340,1345)),
           checkpoints=list(range(0,20001,500)),primary_comparison_steps=[2000,8000,20000],
           estimator_selection_performed=False,hyperparameter_search_performed=False,
           note='Exploratory sensitivity analysis after seeing confirmation results; no candidate becomes a new confirmed primary estimator.')
 spec_bytes=(json.dumps(spec,indent=2,sort_keys=True)+'\n').encode();(ROOT/'method_specification.json').write_bytes(spec_bytes)
 groups,inventory=raw_results(args.source)
 seed_rows=[];leave_rows=[];diagnostics=[]
 for (arm,seed,step),g in sorted(groups.items()):
  fixed=groups[(arm,seed,2000)]['weights']
  assert [r['matrix'] for r in g['rows']]==[r['matrix'] for r in groups[(arm,seed,2000)]['rows']]
  methods,leave=compute(g,fixed)
  for method,value in methods.items():
   seed_rows.append(dict(arm=arm,seed=seed,step=step,method=method,value=value))
  for fam,value in leave.items():leave_rows.append(dict(arm=arm,seed=seed,step=step,excluded_family=fam,value=value))
  diagnostics.append(dict(arm=arm,seed=seed,step=step,min_alpha=float(g['alpha'].min()),max_alpha=float(g['alpha'].max()),
                          effective_n_layers=float(1/np.dot(g['weights'],g['weights'])),
                          n_alpha_below_two=int((g['alpha']<2).sum()),n_alpha_above_six=int((g['alpha']>6).sum()),
                          fraction_weight_alpha_below_two=float(g['weights'][g['alpha']<2].sum()),
                          fraction_weight_alpha_above_six=float(g['weights'][g['alpha']>6].sum())))
 write_csv(ROOT/'seed_estimates.csv',seed_rows);write_csv(ROOT/'leave_family_out_seed_values.csv',leave_rows)
 write_csv(ROOT/'fit_diagnostics.csv',diagnostics)
 grouped=defaultdict(list)
 for r in seed_rows:grouped[(r['arm'],r['step'],r['method'])].append(r['value'])
 summary_rows=[dict(arm=k[0],step=k[1],method=k[2],**summary(v)) for k,v in sorted(grouped.items())]
 write_csv(ROOT/'all_trajectory_estimator_summary.csv',summary_rows)
 endpoints=[r for r in summary_rows if r['step'] in [2000,8000,20000]]
 write_csv(ROOT/'estimator_comparison_2k_8k_20k.csv',endpoints)
 leave_groups=defaultdict(list)
 for r in leave_rows:
  if r['step'] in [2000,8000,20000]:leave_groups[(r['arm'],r['step'],r['excluded_family'])].append(r['value'])
 write_csv(ROOT/'leave_family_out_summary.csv',[dict(arm=k[0],step=k[1],excluded_family=k[2],**summary(v)) for k,v in sorted(leave_groups.items())])
 indexed={(r['arm'],r['seed'],r['step'],r['method']):r['value'] for r in seed_rows}
 changes=[]
 for arm in ['sgdm','native','modified']:
  for method in METHODS:
   differences=[];d=[]
   for seed in range(1340,1345):
    a=indexed[(arm,seed,8000,method)];b=indexed[(arm,seed,20000,method)]
    delta=b-a if a is not None and b is not None else None
    differences.append(delta);d.append(dict(seed=seed,change=delta))
   changes.append(dict(arm=arm,method=method,from_step=8000,to_step=20000,**summary(differences),
                       n_increasing=sum(x>0 for x in differences if x is not None),n_decreasing=sum(x<0 for x in differences if x is not None)))
 write_csv(ROOT/'paired_changes_8k_to_20k.csv',changes)
 # Independent match to the paper archive's existing confidence-weighted means.
 with (args.source/'data/per_seed.csv').open() as f:original=list(csv.DictReader(f))
 max_diff=max(abs(float(r['alpha'])-indexed[(r['arm'],int(r['seed']),int(r['step']),'confidence_arithmetic')]) for r in original)
 assert max_diff<1e-12,max_diff
 audit=dict(method_spec_sha256=hashlib.sha256(spec_bytes).hexdigest(),source_records=inventory,
            n_groups=len(groups),n_matrix_fits=sum(len(g['rows']) for g in groups.values()),n_estimators=len(METHODS),
            n_seed_estimates=len(seed_rows),max_difference_from_original_primary_alpha=max_diff,
            invalid_estimates=[r for r in seed_rows if r['value'] is None],
            uncertainty='Equal seed means, sample SD,95% Student-t CI across seeds. These intervals do not quantify within-model layer dispersion.',
            training_updates=0,spectral_refits=0,selection_by_distance_to_two=False,selection_by_accuracy=False,
            semantics='All alternatives change the functional being summarized. None is assumed to be a true effective power-law exponent of the whole network.')
 (ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print(json.dumps(dict(audit={k:audit[k] for k in ['n_groups','n_matrix_fits','n_estimators','n_seed_estimates','max_difference_from_original_primary_alpha']},
                       sgdm_endpoints=[r for r in endpoints if r['arm']=='sgdm'],
                       sgdm_changes=[r for r in changes if r['arm']=='sgdm']),indent=2))


if __name__=='__main__':main()
