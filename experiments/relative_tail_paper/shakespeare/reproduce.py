"""Rebuild the Shakespeare paper tables and figures from compact per-seed inputs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
KEY = ['optimizer', 'seed', 'step']
ARMS = ['SGDM', 'AdamW', 'Modified AdamW']
FAMILIES = ['Token / output', 'Position', 'QKV', 'Attention output', 'MLP expansion', 'MLP projection']
METRICS = ['alpha', 'test_loss', 'test_ppl', 'test_accuracy_pct', 'validation_loss', 'validation_ppl',
           'validation_accuracy_pct', 'sampled_train_loss']
FAMILY_SUFFIXES = ['wte.weight', 'wpe.weight', 'attn.c_attn.weight', 'attn.c_proj.weight',
                   'mlp.c_fc.weight', 'mlp.c_proj.weight']

def family_name(layer):
    return next(family for family, suffix in zip(FAMILIES, FAMILY_SUFFIXES) if layer.endswith(suffix))

def seed_intervals(frame, keys, metrics):
    """Pointwise marginal 95% t intervals on independent seed observations."""
    grouped = frame.groupby(keys, sort=True, observed=True)
    out = pd.DataFrame(index=grouped.size().index)
    for metric in metrics:
        desc = grouped[metric].agg(['count', 'mean', 'std'])
        out[metric] = desc['mean']
        n = desc['count']
        out[metric+'_n'] = n
        out[metric+'_sem'] = desc['std'] / np.sqrt(n.where(n>0))
        out[metric+'_err95'] = t.ppf(.975, n - 1) * out[metric+'_sem']
    return out.reset_index()

def fit_means(fits, group):
    weighted = fits.groupby(group, observed=True)[['w', 'aw', 'old_w', 'old_aw']].sum()
    return pd.DataFrame({'alpha': weighted.aw/weighted.w,
                         'sqrt_check': weighted.old_aw/weighted.old_w}).reset_index()

def save(table, name):
    table.to_csv(ROOT/'results'/name, index=False, float_format='%.12g')

def summarize(kind):
    fits = pd.read_csv(ROOT/'data'/f'{kind}_fits.csv.gz')
    measures = pd.read_csv(ROOT/'data'/f'{kind}_metrics.csv.gz')
    assert fits.groupby(KEY).layer.nunique().eq(18).all() and not fits.duplicated(KEY+['layer']).any()
    assert np.isfinite(fits[['alpha','D','k','N']]).all().all()
    assert ((fits.k>=1)&(fits.k<=fits.N)&(fits.D>=0)).all()
    fits['w'] = (fits.k/fits.N)/(fits.D + .02)
    fits['aw'] = fits.alpha*fits.w
    fits['old_w'] = np.sqrt(fits.k)/(fits.D + .02)
    fits['old_aw'] = fits.alpha*fits.old_w
    seeds = fit_means(fits, KEY).merge(measures, on=KEY, validate='one_to_one')
    assert len(seeds)==len(measures)
    np.testing.assert_allclose(seeds.sqrt_check, seeds.sqrt_reference, rtol=0, atol=1e-8)
    seeds['test_ppl'] = np.exp(seeds.test_loss)
    seeds['validation_ppl'] = np.exp(seeds.validation_loss)
    metrics = [m for m in METRICS if m in seeds]
    summary = seed_intervals(seeds, ['optimizer','step'], metrics)
    save(seeds.drop(columns=['sqrt_check','sqrt_reference']), kind+'_seeds.csv')
    save(summary, kind+'_summary.csv')
    return fits, seeds, summary

def test_figure_audit(original, replay):
    # One row per measured checkpoint in the three test figures.
    sgdm = original.query('optimizer == "SGDM" and step >= 20000').assign(cohort='SGDM continuation')
    pilots = replay.query('step >= 500').assign(cohort='AdamW pilot replays')
    audit = pd.concat([sgdm,pilots],ignore_index=True)
    for metric in ['test_loss','test_ppl']:
        audit['lowest_'+metric] = audit[metric].eq(audit.groupby('optimizer')[metric].transform('min'))
    assert (audit[['alpha_n','test_loss_n','test_ppl_n']]==5).all().all()
    columns = ['cohort','optimizer','step','alpha_n','alpha','alpha_sem','test_loss','test_loss_sem',
               'test_ppl','test_ppl_sem','lowest_test_loss','lowest_test_ppl']
    save(audit[columns].rename(columns={'alpha_n':'n_seeds','alpha':'mean_alpha','test_loss':'mean_test_loss',
                                        'test_ppl':'mean_test_ppl'}),'test_figure_audit.csv')

def calculate():
    for name, digest in json.loads((ROOT/'data/sources.json').read_text())['input_sha256'].items():
        assert hashlib.sha256((ROOT/'data'/name).read_bytes()).hexdigest()==digest, name
    (ROOT/'results').mkdir(exist_ok=True)
    fits, seeds, summary = summarize('original')
    _, _, replay = summarize('replay')
    test_figure_audit(summary, replay)
    fits['family'] = fits.layer.map(family_name)
    budgets=[2000,20000,33000,97500,100000]
    few = fits[fits.step.isin(budgets)].copy()
    family = fit_means(few, KEY+['family'])
    family_summary = seed_intervals(family, ['optimizer','step','family'], ['alpha'])
    layer_summary = seed_intervals(few, ['optimizer','step','layer','family'], ['alpha','k','D'])
    save(family.drop(columns='sqrt_check'), 'family_seeds.csv')
    save(family_summary,'family_summary.csv')
    save(layer_summary,'layer_summary.csv')
    sg = seeds.query('optimizer=="SGDM" and step>=20000')
    minima = sg.loc[sg.groupby('seed').test_loss.idxmin(), ['seed','step','test_loss','test_ppl','alpha','test_accuracy_pct']]
    save(minima,'sgdm_seed_minima.csv')
    paired=[]
    for a,b in [(20000,33000),(30000,33000),(32500,33000),(33000,33500),(33000,35000),
                (33000,97500),(33000,100000),(97500,100000)]:
        change=(sg.query('step==@b').set_index('seed')[METRICS] - sg.query('step==@a').set_index('seed')[METRICS]).reset_index()
        paired.append(change.assign(first=a,last=b))
    save(seed_intervals(pd.concat(paired),['first','last'],METRICS),'sgdm_paired_changes.csv')
    return summary, replay, family_summary, layer_summary, few

if __name__ == '__main__':
    from plot_shakespeare import figures
    figures(*calculate())
