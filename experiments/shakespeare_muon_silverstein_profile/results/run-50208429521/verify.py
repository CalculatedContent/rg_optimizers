"""Reconstruct all original Actions ZIPs and verify completeness and identities."""
import argparse, base64, csv, hashlib, io, json, math, pathlib, zipfile
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent
RGSHA = '5535c3c0a148d6069adefbf99cbf807a8f246435'
WWSHA = 'a1672e7d831eb473f03b016faa554cee8cbd3a55'
MATRICES = [f'{role}{i}' for i in range(4) for role in 'KQ']
ALPHAS = [1.5,1.75,2,2.25,2.5,2.75,3,3.25,3.5,3.75,4,4.25,4.5,5,6,6.5,8,12,20,50,'two_atom','mp']
def records(z,name):
    return [json.loads(s) for s in z.read(name).decode().splitlines()]
def scores(rs):
    for r in rs:
        if r.get('joint_ad') is None:
            continue
        assert np.isfinite(r['joint_ad'])
        assert np.isclose(r['joint_ad'],r['full_ad']+r['mean_tail_ad'])
        assert np.isclose(r['mean_tail_ad'],np.mean([w['ad'] for w in r['tail_windows']]))
        assert r['k']==round(128*r['f'])
        assert all(w['strict_exceedances']==w['k']-1 for w in r['tail_windows'])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=pathlib.Path,help='Optional NPZ from the pinned checkpoint extract.py')
    p.add_argument('--restore',type=pathlib.Path,help='Optional directory to save original ZIPs')
    a=p.parse_args()
    manifest=json.loads((ROOT/'artifacts.json').read_text())
    assert len(manifest)==9
    assert {v['name'] for v in manifest}=={'silverstein-positive-control'}|{f'muon-tail-profile-{m}' for m in MATRICES}
    ref=None
    total=valid=converged=invalid_success=0
    for item in manifest:
        name=item['name']; fn=ROOT/'archives'/f'{name}.zip.b64'
        data=fn.read_bytes() if fn.exists() else b''.join(f.read_bytes() for f in sorted(fn.parent.glob(fn.name+'.part-*')))
        raw=base64.b64decode(data)
        assert len(raw)==item['size_in_bytes']
        assert 'sha256:'+hashlib.sha256(raw).hexdigest()==item['digest']
        assert item['run_id']==50208429521 and item['head_sha']==RGSHA
        if a.restore:
            a.restore.mkdir(parents=True,exist_ok=True);(a.restore/f'{name}.zip').write_bytes(raw)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert z.testzip() is None
            if name=='silverstein-positive-control':
                pos=records(z,'positive_control.jsonl'); scores(pos)
                assert len(pos)==18 and len({(r['alpha'],r['start']) for r in pos})==18
                for start in ('truth','reference'):
                    win=min((r for r in pos if r['start']==start and r.get('joint_ad') is not None),key=lambda r:r['joint_ad'])
                    assert win['alpha']==2.5 and win['k']==32 and win['success']
                continue
            m=name[-2:]
            assert z.read('rg_sha.txt').decode().strip()==RGSHA
            assert z.read('ww_sha.txt').decode().strip()==WWSHA
            cut=json.loads(z.read('cutoffs.json'))
            assert set(cut)==set(MATRICES)
            if ref is None:ref=cut
            for matrix in cut:
                for k,v in cut[matrix].items():
                    q=ref[matrix][k]
                    assert np.isclose(v,q,rtol=1e-12,atol=1e-12) if type(v)==float else v==q
            rows=records(z,'profile.jsonl');scores(rows)
            assert len(rows)==66 and {(r['alpha'],r['start']) for r in rows}=={(alpha,s) for alpha in ALPHAS for s in ('cutoff','low','high')}
            assert all(r['matrix']==m for r in rows)
            k=cut[m]['k_localized']; windows=[19,27,28] if m=='K1' else [max(10,round(.8*k)),k,min(127,round(1.2*k))]
            assert all([w['k'] for w in r['tail_windows']]==windows for r in rows if r.get('joint_ad') is not None)
            total+=len(rows); valid+=sum(r.get('joint_ad') is not None for r in rows)
            converged+=sum(r.get('joint_ad') is not None and r['success'] for r in rows)
            invalid_success+=sum(r.get('joint_ad') is None and r['success'] for r in rows)
            if m=='K1':
                rr=records(z,'refined.jsonl');scores(rr)
                assert len(rr)==39 and len({(r['alpha'],r['mode']) for r in rr})==39
                ff=records(z,'finite_score.jsonl')
                assert len(ff)==28 and len({r['label'] for r in ff})==28
                for r in ff:
                    x=np.array(r['replicates']);assert len(x)==r['draws']==512
                    assert np.isclose(x.mean(),r['mean'])
                    assert np.isclose(x.std(ddof=1)/np.sqrt(len(x)),r['se'])
    if a.weights:
        z=np.load(a.weights)
        for r in csv.DictReader((ROOT/'legacy.csv').open()):
            w=z[r['role']+r['block']].astype(float)
            x=np.sort(np.linalg.svd(w,compute_uv=False)**2)
            assert hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()==r['digest']
        print('Local spectra exactly match all eight atlas hashes on this platform.')
    print(f'9 archives verified; {total} profile attempts, {valid} finite, {converged} finite and optimizer-successful; {invalid_success} invalid despite optimizer success. 39 dense, 28 finite-Wishart cases, 18 positive controls.')
if __name__=='__main__':main()
