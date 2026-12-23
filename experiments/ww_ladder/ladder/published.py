"""Attach AI2's 11 published validation perplexities by exact revision, never interpolation."""
import hashlib
import io
import sys
from pathlib import Path
import pandas as pd
import requests
from .plan import RECORDS, describe

SHA = 'c4a9fa360a0c8351e71f3ede04dd165995fab68c'
DIGEST = 'dda83054c20f9a378db63d48baf094b1d73ad5fa4b3af5e30768bff0ccd00886'
URL = f'https://huggingface.co/datasets/allenai/DataDecide-ppl-results/resolve/{SHA}/data/train-00000-of-00001.parquet'


def align(output, cached=None):
    if cached:
        raw=Path(cached).read_bytes()
    else:
        r=requests.get(URL,timeout=90)
        r.raise_for_status()
        raw=r.content
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError('Unexpected loss table')
    published=pd.read_parquet(io.BytesIO(raw))
    published=published[published.data=='FineWeb-Pro'].copy()
    published['seed']=published.seed.str.replace(' ','-',regex=False)
    published['size_label_m']=published.params.str.removesuffix('M')
    planned=pd.DataFrame([describe(r) for r in RECORDS if r['repo'].startswith('allenai/')])
    published=published[published.size_label_m.isin(planned.size_label_m.astype(str))].copy()
    published['size_label_m']=published.size_label_m.astype(int)
    keys=['size_label_m','seed','step']
    metrics=[k for k in published if k.startswith('eval/')]
    assert len(metrics)==11
    result=planned.merge(published[keys+metrics],how='left',on=keys,validate='one_to_one',indicator=True)
    assert len(result)==465
    result['has_ai2_validation']=result.pop('_merge')=='both'
    result['ai2_source_sha']=SHA
    result.to_csv(output,index=False)
    print(int(result.has_ai2_validation.sum()),'exact matches among',len(result),'checkpoints')


if __name__=='__main__':
    align(*sys.argv[1:])
