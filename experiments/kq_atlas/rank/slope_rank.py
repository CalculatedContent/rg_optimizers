from jepa import _rank_profile, sharp_mp_erg, hashlib, json, glob, np, pd, ProcessPoolExecutor
from weightwatcher.WW_sharp_mp import fit_sharp_mp

def slope(r):
    x=np.array(r['x'])
    y,_=_rank_profile(x)
    f=fit_sharp_mp(y,(len(y),r['n']))
    d={'digest':hashlib.sha256(x.astype('<f8').tobytes()).hexdigest(),'slope_ok':f['converged']}
    if f['converged']:
        d.update(slope_alpha=f['alpha'],slope_k=f['posterior_k'],
                 slope_gap=sharp_mp_erg(y,f['alpha'],f['tail_onset'],f['posterior_k'])['ERG_gap'])
    return d

if __name__=='__main__':
    rows=[json.loads(l) for p in sorted(glob.glob('../results/JEPA*.jsonl')) for l in open(p)]
    with ProcessPoolExecutor(3) as pool:
        pd.DataFrame(list(pool.map(slope,rows))).to_csv('slope.csv',index=False)
