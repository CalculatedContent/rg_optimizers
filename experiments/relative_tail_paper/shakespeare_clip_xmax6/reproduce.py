"""Recompute the three Shakespeare checkpoint studies from full archived eigenvalue arrays."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from adapter import fit_spectrum

ROOT = Path(__file__).resolve().parent
LAYERS = 18
SEEDS = tuple(range(1340, 1345))
ARMS = ('sgdm', 'native', 'modified')
MODES = ('off', 'public_max6', 'strict_six')


def build_fits(inputs, arms):
    reference = pd.read_csv(inputs / 'original_checkpoint_rows.csv')
    reference = reference[reference.arm.isin(arms)]
    manifest = json.loads((inputs/'sources.json').read_text())
    assert hashlib.sha256((inputs/'original_checkpoint_rows.csv').read_bytes()).hexdigest() == manifest['archived_fit_table_sha256']
    fits = []
    for (arm, seed, step), group in reference.groupby(['arm', 'seed', 'step'], sort=True):
        assert len(group) == LAYERS and group.layer.is_unique
        path = inputs/'eigenspectra'/f'{arm}_{seed}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['npz'][path.relative_to(inputs).as_posix()]['sha256']
        with np.load(path, allow_pickle=False) as spectra:
            assert set(spectra.files) == set(group.layer)
            for row in group.itertuples(index=False):
                values = spectra[row.layer]
                assert len(values) == row.N and np.isfinite(values).all()
                results = fit_spectrum(values)
                assert {x['mode'] for x in results} == set(MODES)
                baseline, = (x for x in results if x['mode'] == 'off')
                assert baseline['N'] == row.N
                np.testing.assert_allclose([baseline['alpha'], baseline['D']],
                                           [row.alpha, row.D], rtol=3e-5, atol=1e-6,
                                           err_msg=f'{arm}/{seed}/{row.layer}')
                assert row.k == baseline['k_public'] == baseline['k_retained']
                for result in results:
                    assert 0 < result['k_retained'] <= result['k_public'] <= result['N']
                    if result['mode'] == 'strict_six':
                        assert 0 <= result['actual_removed'] <= 6
                    fits.append(dict(arm=arm, seed=seed, step=step, layer=row.layer,
                                     archived_alpha=row.alpha, archived_D=row.D, archived_k=row.k,
                                     archive_model_alpha=row.archive_model_alpha,
                                     test_ppl=row.test_ppl, **result))
    return pd.DataFrame(fits)


def summarize(fits):
    keys = ['arm', 'seed', 'mode']
    for col in ('k_retained', 'k_public'):
        w = (fits[col]/fits.N)/(fits.D + 0.02)
        share = w / w.groupby([fits[k] for k in keys]).transform('sum')
        fits['share_'+col] = share
        fits['contrib_'+col] = share * fits.alpha
    fits['changed'] = fits.actual_removed.gt(0).astype(int)
    fits['over_six'] = fits.alpha.gt(6).astype(int)
    seeds = fits.groupby(keys, as_index=False).agg(
        step=('step','first'), n_matrices=('layer','size'), test_ppl=('test_ppl','first'),
        archived_alpha=('archive_model_alpha','first'),
        alpha_retained=('contrib_k_retained','sum'), alpha_reported=('contrib_k_public','sum'),
        changed=('changed','sum'), over_six=('over_six','sum'), removed=('actual_removed','sum'),
        max_removed=('actual_removed','max'))
    assert seeds.n_matrices.eq(LAYERS).all()
    off = seeds.query("mode=='off'")[['arm','seed','alpha_retained']].rename(columns={'alpha_retained':'raw'})
    np.testing.assert_allclose(seeds.query("mode=='off'").alpha_retained,
                               seeds.query("mode=='off'").archived_alpha,rtol=3e-5,atol=1e-6)
    seeds = seeds.merge(off,on=['arm','seed'],validate='many_to_one')
    seeds['delta_retained'] = seeds.alpha_retained - seeds.raw
    seeds['delta_reported'] = seeds.alpha_reported - seeds.raw
    group = seeds.groupby(['arm','mode'], as_index=False)
    stats = group.agg(step=('step','first'), n_seeds=('seed','nunique'),
                      test_ppl=('test_ppl','mean'), test_ppl_sem=('test_ppl','sem'),
                      alpha_retained=('alpha_retained','mean'), alpha_retained_sem=('alpha_retained','sem'),
                      alpha_reported=('alpha_reported','mean'), alpha_reported_sem=('alpha_reported','sem'),
                      delta_retained=('delta_retained','mean'), delta_retained_sem=('delta_retained','sem'),
                      changed=('changed','sum'), over_six=('over_six','sum'), removed=('removed','sum'),
                      max_removed=('max_removed','max'))
    assert stats.n_seeds.eq(5).all()
    return seeds,stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--input', type=Path, default=ROOT/'inputs')
    p.add_argument('--output', type=Path, default=ROOT/'results')
    args = p.parse_args()
    fits = build_fits(args.input, args.arms)
    seed,summary = summarize(fits)
    layers = fits.groupby(['arm','mode','layer'], as_index=False).agg(
        alpha=('alpha','mean'), alpha_sem=('alpha','sem'), mean_share=('share_k_retained','mean'),
        changed=('changed','sum'), over_six=('over_six','sum'), removed_total=('actual_removed','sum'),
        mean_D=('D','mean'), mean_k_retained=('k_retained','mean'))
    # Compare the two concrete readings of the six threshold. Recompute all 18
    # normalized weights after updating only fits whose original alpha exceeds six.
    chosen = ((fits['mode'] == 'strict_six') & (fits.raw_alpha > 6)) | ((fits['mode'] == 'off') & (fits.raw_alpha <= 6))
    high_only = fits[chosen].copy()
    high_only['mode'] = 'only_raw_alpha_over_6'
    high_keys = ['arm','seed']
    high_only['w'] = (high_only.k_retained/high_only.N)/(high_only.D+.02)
    high_only['weighted'] = high_only.w * high_only.alpha
    high_seeds = high_only.groupby(high_keys,as_index=False).agg(
        n_matrices=('layer','nunique'), w=('w','sum'), weighted=('weighted','sum'), changed=('changed','sum'))
    assert high_seeds.n_matrices.eq(LAYERS).all()
    high_seeds['alpha'] = high_seeds.weighted/high_seeds.w
    high_summary = high_seeds.groupby('arm',as_index=False).agg(
        alpha=('alpha','mean'), alpha_sem=('alpha','sem'), changed=('changed','sum'))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in [('layer_fits',fits), ('seed_averages',seed), ('summary',summary), ('layer_summary',layers),
                        ('only_raw_over6_seed_averages',high_seeds), ('only_raw_over6_summary',high_summary)]:
        table.to_csv(args.output/f'{name}.csv', index=False, float_format='%.12g')
    print(summary[['arm','mode','alpha_retained','alpha_retained_sem','alpha_reported','changed','over_six','max_removed']].round(5).to_string(index=False))


if __name__ == '__main__':
    main()
