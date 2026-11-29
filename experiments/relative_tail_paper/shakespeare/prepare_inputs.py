"""Extract compact Shakespeare inputs from three archived study packages.

Usage: python prepare_inputs.py --archives /path/to/workspace
Expected inputs are listed below. The paper's regenerate command only needs
the compact tables distributed under data/ and never needs this extractor.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
KEY=['optimizer','seed','step']
INIT='https://github.com/CalculatedContent/rg_optimizers/tree/'
def write(tab,file):
    tab.to_csv(ROOT/'data'/file,index=False,compression={'method':'gzip','mtime':0})

def extract(base):
    (ROOT/'data').mkdir(exist_ok=True)
    long_path=base/'cohorts/Shakespeare_100k_Plots_and_Data.zip'
    adam_path=base/'studies/AdamW_layer_averaging_study.zip'
    short_path=base/'studies/SGDM_layer_averaging_study.zip'
    with ZipFile(long_path) as z:
        get=lambda n:pd.read_csv(z.open('shakespeare_100k_final/'+n))
        m=get('per_seed.csv').rename(columns={'alpha':'sqrt_reference','validation_ce_nats_per_character':'validation_loss','validation_accuracy_percent':'validation_accuracy_pct','test_ce_nats_per_character':'test_loss','test_accuracy_percent':'test_accuracy_pct','training_sampled_ce_nats_per_character':'sampled_train_loss'}).assign(optimizer='SGDM')
        f=get('per_matrix.csv').rename(columns={'matrix':'layer','fit_num_evals':'N','fit_num_pl_spikes':'k','fit_alpha':'alpha','fit_D':'D'}).assign(optimizer='SGDM')
        rec=json.loads(z.read('shakespeare_confidence_tail_mean/calculation_record.json'))
        for name,sha in rec['input_sha256'].items():
            assert hashlib.sha256(z.read('shakespeare_100k_final/'+name)).hexdigest()==sha
        ref=INIT+rec['source_commit']+'/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k'
    with ZipFile(short_path) as z:
        early=pd.read_csv(z.open('data/shakespeare_early_test.csv')).rename(columns={'test_ce_nats_per_character':'early_loss','test_accuracy_percent':'early_acc'})
        m=m.merge(early[['seed','step','early_loss','early_acc']],on=['seed','step'],how='left',validate='one_to_one')
        for new,old in [('test_loss','early_loss'),('test_accuracy_pct','early_acc')]:
            both=m.dropna(subset=[new,old])
            assert np.allclose(both[new],both[old],atol=1e-6,rtol=0)
            m[new]=m[new].fillna(m[old])
    metric_cols=KEY+['validation_loss','validation_accuracy_pct','test_loss','test_accuracy_pct','sampled_train_loss','sqrt_reference']
    fits_cols=KEY+['layer','alpha','k','N','D']
    ns=f.groupby('layer').N.unique();assert ns.map(len).eq(1).all()
    nmap=ns.map(lambda x:x[0]).rename('N')
    with ZipFile(adam_path) as z:
        def read(n):return pd.read_csv(z.open(n),compression='gzip' if n.endswith('gz') else None)
        q=read('data/metrics.csv.gz').query('dataset=="Shakespeare"').rename(columns={'arm':'optimizer','archive_mean':'sqrt_reference'})
        a=read('data/fits.csv.gz').query('dataset=="Shakespeare"').rename(columns={'arm':'optimizer','num_pl_spikes':'k'}).merge(nmap,on='layer',validate='many_to_one')
        cohorts=json.loads(z.read('sources.json'))['shakespeare_cohorts']
        rm=read('results/all_scored_checkpoints.csv').query('dataset=="Shakespeare"').rename(columns={'arm':'optimizer','original':'sqrt_reference'})
        rr=read('data/shakespeare_replica_fits.csv.gz').replace({'arm':{'native':'AdamW','modified':'Modified AdamW'}}).rename(columns={'arm':'optimizer','num_pl_spikes':'k'}).merge(nmap,on='layer',validate='many_to_one')
        r0=a.merge(rm.query('origin=="exact archive replay"')[KEY],on=KEY,validate='many_to_one')
        r1=rr.merge(rm.query('origin=="same-seed numerical reproduction"')[KEY],on=KEY,validate='many_to_one')
    original_metrics=pd.concat([m,q],ignore_index=True)[metric_cols].sort_values(KEY)
    original_fits=pd.concat([f,a],ignore_index=True)[fits_cols].sort_values(KEY+['layer'])
    replay_metrics=rm[[*metric_cols[:-2],'sqrt_reference','origin']].sort_values(KEY)
    replay_fits=pd.concat([r0,r1],ignore_index=True)[fits_cols].sort_values(KEY+['layer'])
    write(original_metrics,'original_metrics.csv.gz')
    write(original_fits,'original_fits.csv.gz')
    write(replay_metrics,'replay_metrics.csv.gz')
    write(replay_fits,'replay_fits.csv.gz')
    sources={'original_sgdm':ref, 'original_sgdm_sha256':rec['input_sha256'],
             'original_adamw_pilots':{p['arm']: INIT+p['commit']+'/'+p['exp'] for p in cohorts},
             'source_archives_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [long_path,adam_path,short_path]},
             'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'data').glob('*.gz'))}}
    (ROOT/'data'/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--archives',type=Path,required=True);extract(parser.parse_args().archives)
