#!/usr/bin/env python3
"""Plot audited SGDM Shakespeare measurements; never trains or alters source data.

Reproduction:
  python make_diagnostic_figures.py --raw-root /path/to/sgdm/runs
Without --raw-root, downloads the same immutable GitHub raw result files.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable

COMMIT = '23ba932c01d63653985c28ef9df5ef3804ee4297'
REPO = 'CalculatedContent/rg_optimizers'
EXPERIMENT = 'short_test_adamw_graft/experiments/2026-11-24_sgdm_replay'
BLOBS = {
    1340: '72275689247a54d4f3b40ccdfe0f46c4f0d8c506',
    1341: '9b93d0fd17c104602e62427518021c437f097066',
    1342: 'd2293fc626f9143dd8cc307626dcc21cc87d11a9',
    1343: '890ad00ee04fcbcf294878603c82373b71b1f779',
    1344: '575d18989b98862d98e971805a664efcbeedd357',
}
SEEDS = list(BLOBS)


def read_results(raw_root):
    results, provenance = {}, []
    for seed in SEEDS:
        suffix = f'seed_{seed}/sgdm/seed_{seed}/result.json'
        url = f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/{EXPERIMENT}/runs/{suffix}'
        raw = (raw_root / suffix).read_bytes() if raw_root else urlopen(url).read()
        blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
        if blob != BLOBS[seed]:
            raise ValueError(f'Seed {seed}: source differs from immutable verified Git blob')
        results[seed] = json.loads(raw)
        provenance.append({'seed': seed, 'url': url, 'git_blob_sha1': blob,
                           'sha256': hashlib.sha256(raw).hexdigest()})
    return results, provenance


def mean_ci(values):
    a = np.asarray(values, dtype=float)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1))
    half = float(t.ppf(.975, n - 1) * sd / np.sqrt(n))
    return dict(mean=mean, sample_sd=sd, ci95_half=half, ci95_low=mean-half,
                ci95_high=mean+half)


def weighted_alpha(h):
    mats = h['alpha']['matrices']
    assert len(mats) == 18 and len({m['matrix'] for m in mats}) == 18
    assert 'lm_head.weight' not in {m['matrix'] for m in mats}
    assert all(len(m['fits']) == 1 for m in mats)
    f = [m['fits'][0] for m in mats]
    assert all(z['status'] == 'success' for z in f)
    w = np.array([np.sqrt(z['num_pl_spikes']) / (z['D'] + .02) for z in f])
    al = np.array([z['alpha'] for z in f])
    return float(w @ al / w.sum())


def collect(results):
    steps = list(range(0, 20001, 500))
    by_seed = {}
    seed_rows = []
    for seed, result in results.items():
        h_by_step = {h['step']: h for h in result['history']}
        assert sorted(h_by_step) == steps
        by_seed[seed] = h_by_step
        for step in steps:
            h = h_by_step[step]
            v = h['validation']
            assert v['evaluated_targets'] == 55769
            assert np.isclose(v['perplexity'], np.exp(v['loss_nats_per_character']), rtol=1e-12)
            seed_rows.append(dict(seed=seed, step=step, alpha=weighted_alpha(h),
                                  validation_ce_nats_per_character=v['loss_nats_per_character'],
                                  validation_character_perplexity=v['perplexity'],
                                  validation_targets=v['evaluated_targets']))
    summary = []
    for step in steps:
        vals = [r for r in seed_rows if r['step'] == step]
        row = dict(step=step, n_seeds=5, validation_targets_per_seed=55769)
        for name, key in [('alpha', 'alpha'), ('validation_ce', 'validation_ce_nats_per_character'),
                          ('validation_ppl', 'validation_character_perplexity')]:
            row.update({name + '_' + k: v for k,v in mean_ci([r[key] for r in vals]).items()})
        summary.append(row)
    return summary, seed_rows


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def style_axes(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#8693A2')
        ax.spines[side].set_linewidth(.7)
    ax.tick_params(length=3, color='#8693A2', labelcolor='#283441')
    ax.grid(True, color='#E7EBF0', linewidth=.6, zorder=0)


def draw_phase(ax, rows, norm, cmap, *, errorbars=True, size=27, linewidth=.9):
    x = np.array([r['alpha_mean'] for r in rows])
    y = np.array([r['validation_ce_mean'] for r in rows])
    updates = np.array([r['step'] for r in rows])
    points = np.column_stack([x,y])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=linewidth, alpha=.72, zorder=2)
    lc.set_array((updates[:-1]+updates[1:])/2)
    ax.add_collection(lc)
    if errorbars:
        for row in rows:
            ax.errorbar(row['alpha_mean'], row['validation_ce_mean'],
                        xerr=row['alpha_ci95_half'], yerr=row['validation_ce_ci95_half'],
                        fmt='none', ecolor=cmap(norm(row['step'])), elinewidth=.65,
                        alpha=.32, capsize=1.5, capthick=.6, zorder=1)
    ax.scatter(x, y, c=updates, cmap=cmap, norm=norm, s=size,
               edgecolors='white', linewidths=.35, zorder=3)


def phase_figure(summary, outdir):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(8.0, 6.15), facecolor='white')
    ax = fig.add_axes([.13,.22,.82,.64])
    norm = Normalize(0, 20000)
    cmap = plt.get_cmap('viridis')
    main = [r for r in summary if r['step'] > 0]
    draw_phase(ax, main, norm, cmap)
    style_axes(ax)
    ax.axvline(2, color='#7C8999', linestyle=(0,(3,3)), linewidth=.8, alpha=.85, zorder=0)
    ax.set_xlim(1.80,3.20); ax.set_ylim(1.445,2.52)
    ax.set_xticks(np.arange(1.8,3.21,.2))
    ax.set_yticks(np.arange(1.5,2.51,.2))
    ax.set_xlabel(r'Confidence- and tail-weighted model average $\bar{\alpha}$', labelpad=9)
    ax.set_ylabel('Held-out validation cross-entropy\n(nats per character; lower is better)', labelpad=11)
    label_settings = {2000: ((18, 13), 'left'), 8000: ((-8, -24), 'center'),
                      20000: ((35, -16), 'left')}
    for row in main:
        if row['step'] in label_settings:
            xyoff, ha = label_settings[row['step']]
            ax.annotate(f"{row['step']:,} updates", (row['alpha_mean'],row['validation_ce_mean']),
                        xytext=xyoff, textcoords='offset points', ha=ha, va='center',
                        fontsize=8.6, fontweight='bold', color='#24394E',
                        arrowprops=dict(arrowstyle='-', color='#617285', linewidth=.7),
                        bbox=dict(boxstyle='round,pad=.18', facecolor='white',
                                  edgecolor='none', alpha=.88), zorder=5)
    ax.text(.02,.97,'40 recorded points: 500–20,000 updates', transform=ax.transAxes,
            va='top', fontsize=9, color='#566577')
    # Initialization is explicitly retained at its observed location in a full-trajectory inset.
    inset = ax.inset_axes([.56,.28,.415,.32])
    inset.set_facecolor('#FAFBFD')
    draw_phase(inset, summary, norm, cmap, errorbars=False, size=10, linewidth=.65)
    style_axes(inset)
    inset.set_xlim(1.6,6.7); inset.set_ylim(1.35,4.5)
    inset.set_xticks([2,4,6]); inset.set_yticks([2,3,4]); inset.tick_params(labelsize=7)
    inset.set_title('Full trajectory (including initialization)', fontsize=7.4, loc='left', pad=5)
    inset.set_xlabel(r'$\bar{\alpha}$', fontsize=8, labelpad=0)
    inset.set_ylabel('Validation CE', fontsize=8, labelpad=2)
    first=summary[0]
    inset.annotate('0 updates', (first['alpha_mean'], first['validation_ce_mean']),
                   xytext=(-7,-15), textcoords='offset points', ha='right', fontsize=7,
                   color='#344458')
    fig.text(.13,.95,'SGDM Shakespeare: held-out cross-entropy vs average α',
             fontsize=14, fontweight='bold', color='#18497A', ha='left')
    fig.text(.13,.91,'Five-seed means · recorded every 500 updates · original averaging rule',
             fontsize=10, color='#536273', ha='left')
    cbax = fig.add_axes([.24,.101,.60,.022])
    cb = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap), cax=cbax, orientation='horizontal')
    cb.set_ticks([0,5000,10000,15000,20000])
    cb.set_ticklabels(['0','5,000','10,000','15,000','20,000'])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(.4)
    fig.text(.13,.041,'Error bars: marginal 95% Student-t confidence intervals across seeds (n = 5).',
             fontsize=8.4, color='#536273')
    fig.text(.13,.016,'Color: training updates. Lines join recorded points; training ends at 20,000 updates.',
             fontsize=8.4, color='#536273')
    stem=outdir/'sgdm_heldout_cross_entropy_vs_alpha'
    fig.savefig(stem.with_suffix('.png'),dpi=220,facecolor='white')
    fig.savefig(stem.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)
    return stem


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    local_default = Path(__file__).resolve().parent/'downloaded_inputs'/'data'/'raw'/'sgdm'/'runs'
    ap.add_argument('--raw-root',type=Path,default=local_default if local_default.exists() else None)
    ap.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'figures')
    args=ap.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    results, provenance=read_results(args.raw_root)
    summary, seed_rows=collect(results)
    write_csv(args.output_dir/'sgdm_heldout_cross_entropy_vs_alpha_summary.csv',summary)
    write_csv(args.output_dir/'sgdm_heldout_cross_entropy_vs_alpha_seed_points.csv',seed_rows)
    stem=phase_figure(summary,args.output_dir)
    caption={
        'title':'SGDM Shakespeare: held-out cross-entropy versus the original confidence-tail-weighted model average alpha',
        'caption': 'Each point is the equal-weight mean of five seeds (1340–1344). The main panel shows all 40 recorded measurements from 500 through 20,000 updates, spaced every 500 updates; the inset includes initialization, giving all 41 recorded measurements. The vertical coordinate is full held-out validation cross-entropy in nats per character (55,769 evaluated targets per seed); lower values are better. The horizontal coordinate is the original confidence-tail-weighted arithmetic mean of ordinary fitted alpha across all 18 unique weight matrices, counting the tied embedding once, with weights sqrt(num_pl_spikes)/(D+0.02). Horizontal and vertical error bars show marginal pointwise 95% Student-t confidence intervals across the five seed estimates (df=4), not layer dispersion and not joint confidence regions. Color indicates update order; thin lines join recorded consecutive points. The inset omits error bars for readability. No extrapolation beyond 20,000 updates is shown.',
        'estimator':'sum_l [sqrt(num_pl_spikes_l)/(D_l+0.02) * alpha_l] / sum_l [sqrt(num_pl_spikes_l)/(D_l+0.02)]',
        'ci':'mean +/- t_(0.975,4) * sample_sd/sqrt(5)',
        'n_seeds':5,'seeds':SEEDS,'main_points':40,'total_points':41,
        'source_commit':COMMIT,'source_repository':REPO,'provenance':provenance,
        'endpoints':[r for r in summary if r['step'] in (0,2000,8000,20000)],
        'files':[stem.with_suffix('.png').name,stem.with_suffix('.pdf').name,
                 'sgdm_heldout_cross_entropy_vs_alpha_summary.csv',
                 'sgdm_heldout_cross_entropy_vs_alpha_seed_points.csv']}
    (args.output_dir/'sgdm_heldout_cross_entropy_vs_alpha_caption.json').write_text(json.dumps(caption,indent=2)+'\n')
    print(json.dumps({'png':str(stem.with_suffix('.png')),'pdf':str(stem.with_suffix('.pdf')),
                      'main_points':40,'all_points':41,'endpoints':caption['endpoints']},indent=2))

if __name__=='__main__':main()
