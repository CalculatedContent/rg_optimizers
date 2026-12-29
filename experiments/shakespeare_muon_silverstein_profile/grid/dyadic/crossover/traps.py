"""Extract the corrected, successful permutation replay only. Never treat failed calls as zero detections."""
import argparse, collections, csv, gzip, io, hashlib, zipfile
from pathlib import Path
from extract import D, read, save
PIN='b762cda80f57f31416cdd107d01623482c0a63d5be35b581290ffd7806cd77af'
def extract(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN:raise ValueError('unexpected crossover-durable-results SHA-256')
    cases={r['case']:r for r in read('cases.csv')}
    with zipfile.ZipFile(path) as z:
        # The per-shard files in spectral/ are the superseded failed replay.
        runs=list(csv.DictReader(io.TextIOWrapper(z.open('trap_runs.csv'))))
        directed=list(csv.DictReader(io.TextIOWrapper(z.open('trap_matches.csv'))))
    assert len(runs)==6690 and len(directed)==6768
    counts=collections.defaultdict(dict); fingerprints=collections.defaultdict(set)
    for r in runs:
        c,s=r['case'],int(r['seed'])
        assert r['status']=='ok' and c in cases and s not in counts[c]
        assert cases[c]['shard'].replace('precision-','trap-full-')==r['shard']
        counts[c][s]=int(r['traps'])
        fingerprints[c].add(r['permutation_fingerprint'])
    seeds=[19,37,59,83,107]
    assert set(counts)=={c for c,r in cases.items() if r['group']!='Modern29M'}
    assert all(sorted(v)==seeds and len(fingerprints[c])==5 for c,v in counts.items())
    save('trap_calls.csv',[dict(case=c,**{f'seed_{s}':counts[c][s] for s in seeds}) for c in sorted(counts)])
    short=[]; keys=set()
    for r in directed:
        c,s,o=r['case'],int(r['seed']),int(r['other_seed'])
        key=(c,s,int(r['trap_index']),o)
        assert s!=o and key not in keys and counts[c][s]>0
        keys.add(key)
        assert (r['other_mode']=='')==(counts[c][o]==0)
        assert (r['same_original_mode']=='True')==(bool(r['other_mode']) and int(r['mode'])==int(float(r['other_mode'])))
        short.append({k:v for k,v in r.items() if k!='shard'})
    assert len(directed)==sum(sum(t.values()) for t in counts.values())*4
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=short[0],lineterminator='\n');w.writeheader();w.writerows(short)
    blob=gzip.compress(stream.getvalue().encode(),mtime=0)
    assert len(blob)<430000
    (D/'trap_matches.csv.gz').write_bytes(blob)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path)
    extract(ap.parse_args().archive)
