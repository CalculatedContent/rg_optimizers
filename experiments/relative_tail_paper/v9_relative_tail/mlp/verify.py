"""Independently check the regenerated coordinates and preserved v9 plates."""
import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pymupdf

HERE=Path(__file__).resolve().parent
KEY=('cohort','seed','batch','rate','arm','epoch')


def key(row):
    return tuple(row[k] for k in KEY)


def grouped_fits():
    fits=defaultdict(list)
    with gzip.open(HERE/'data/layers.csv.gz','rt',newline='') as src:
        for row in csv.DictReader(src):
            fits[key(row)].append(row)
    return fits


def check_outputs(original_records):
    fits=grouped_fits()
    if original_records:
        with original_records.open(newline='') as src:
            old={(*key(row),row['layer']):row for row in csv.DictReader(src)}
        assert len(old)==3510
    with (HERE/'results/checkpoints.csv').open(newline='') as src:
        results=list(csv.DictReader(src))
    assert len(results)==len(fits)==1170
    observed=[]
    for checkpoint in results:
        layers=fits[key(checkpoint)]
        assert {row['layer'] for row in layers}=={'fc1','fc2','fc3'}
        slopes=np.array([float(row['alpha_layer']) for row in layers])
        d=np.array([float(row['D']) for row in layers])
        n=np.array([int(row['M']) for row in layers])
        k=np.array([int(row['k_pl']) for row in layers])
        value=np.average(slopes,weights=(k/n)/(d+.02))
        np.testing.assert_allclose(value,float(checkpoint['alpha']),atol=1e-12,rtol=0)
        if original_records:
            for row in layers:
                original=old[(*key(row),row['layer'])]
                for field in ['alpha_layer','M','k_pl','k_erg','D','test_accuracy_pct']:
                    np.testing.assert_allclose(float(original[field]),float(row[field]),atol=4e-14,rtol=0)
            v9=np.average(slopes,weights=np.sqrt(k)/(d+.02))
            np.testing.assert_allclose(v9,float(original['alpha_model']),atol=1e-12,rtol=0)
        if checkpoint['collapsed']=='False':
            observed.append(value)
    assert len(observed)==1153
    with (HERE/'results/figure15_seed_means.csv').open(newline='') as src:
        centers=list(csv.DictReader(src))
    expected=defaultdict(list)
    for row in results:
        if row['collapsed']=='False':
            grouped=tuple(row[f] for f in KEY if f!='seed')
            expected[grouped].append(row)
    assert len(expected)==len(centers)==273
    for row in centers:
        members=expected[tuple(row[f] for f in KEY if f!='seed')]
        assert len(set(x['seed'] for x in members))==len(members)==int(row['n_seeds'])
        for field in ('test_accuracy_pct','alpha'):
            vals=[float(x[field]) for x in members]
            np.testing.assert_allclose([float(row[field]),float(row[field+'_se'])],
                                      [np.mean(vals),np.std(vals,ddof=1)/np.sqrt(len(vals))],
                                      rtol=0,atol=1e-12)
    return len(centers),min(observed),max(observed)


def check_plates(original_zip):
    with pymupdf.open(HERE/'figures/optimizer_figures.pdf') as new:
        assert len(new)==4
        compare=pymupdf.open(HERE/'data/v9_figures16_18.pdf')
        offset=0
        if original_zip:
            compare.close()
            with ZipFile(original_zip) as z:
                original=z.read('optimizer_figures.pdf')
            compare=pymupdf.open(stream=original,filetype='pdf')
            assert new[0].rect==compare[0].rect
            offset=1
        with compare:
            for j in range(3):
                a,b=compare[j+offset],new[j+1]
                assert a.rect==b.rect and a.get_text()==b.get_text()
                np.testing.assert_array_equal(
                    np.frombuffer(a.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).samples,dtype='uint8'),
                    np.frombuffer(b.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).samples,dtype='uint8'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-rows',type=Path,help='Optional pinned v9 optimizer_checkpoints.csv')
    parser.add_argument('--original-zip',type=Path,help='Optional original RG-Paper-iPhone.zip')
    args=parser.parse_args()
    if args.original_rows:
        assert hashlib.sha256(args.original_rows.read_bytes()).hexdigest()=='c61b593342c0da5e0f60755eb60077230ff62bf5623489196859fdf4c2f7a25f'
    n,lo,hi=check_outputs(args.original_rows)
    check_plates(args.original_zip)
    print(f'Checked 1,170 model means, {n} plotted means and their seed SEMs, and three unchanged plates. '
          f'The 1,153 noncollapsed points cover {lo:.6f} to {hi:.6f}.')
