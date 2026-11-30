"""Draw the early SGDM validation-accuracy trajectory using the paper's layer mean."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
KEY = ['step', 'seed']


def measurements():
    fits = pd.read_csv(ROOT / 'data/layer_fits.csv.gz')
    metrics = pd.read_csv(ROOT / 'data/validation.csv')
    expected = pd.MultiIndex.from_product([range(0, 20001, 500), range(1340, 1345)], names=KEY)
    assert pd.MultiIndex.from_frame(metrics[KEY]).equals(expected)
    assert not fits.duplicated(KEY + ['matrix']).any()
    assert fits.groupby(KEY).size().eq(18).all()
    n, k, d = fits.fit_num_evals, fits.fit_num_pl_spikes, fits.fit_D
    assert (n >= k).all() and (k > 0).all() and (d >= 0).all()
    for scheme, weight in [('relative', (k / n) / (d + .02)), ('sqrt', np.sqrt(k) / (d + .02))]:
        terms = fits[KEY].assign(numerator=weight * fits.fit_alpha, denominator=weight).groupby(KEY).sum()
        metrics = metrics.merge((terms.numerator / terms.denominator).rename(scheme), on=KEY, validate='one_to_one')
    np.testing.assert_allclose(metrics.sqrt, metrics.alpha, atol=1e-9, rtol=0)
    cols = ['relative', 'sqrt', 'validation_accuracy_percent']
    grouped = metrics.groupby('step')[cols]
    means = grouped.mean()
    margins = grouped.sem() * t.ppf(.975, 4)
    return metrics, means.join(margins.add_suffix('_ci95'))


def draw(summary):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
                         'pdf.fonttype': 42, 'font.size': 8, 'axes.labelsize': 8.2,
                         'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2})
    # Blue, teal, and rust distinguish early, middle and late updates.
    cmap = LinearSegmentedColormap.from_list('training', ['#214f75', '#277d83', '#b75e22'])
    norm = Normalize(0, 20000)
    color = '#223446'
    fig, ax = plt.subplots(figsize=(3.55, 2.77))
    fig.subplots_adjust(left=.159, bottom=.18, top=.915, right=.985)
    ax.set_title('SGD with momentum · early training', loc='left', fontsize=9.8,
                 color=color, fontweight='semibold', pad=4)
    main = summary.iloc[1:]
    for axes in [ax]:
        axes.set_axisbelow(True)
        axes.grid(axis='y', c='#dce3e7', lw=.52)
        axes.spines[['top','right']].set_visible(False)
        axes.spines[['bottom','left']].set(color='#8496a3',linewidth=.65)
        axes.tick_params(colors=color, length=2.6, width=.55, pad=2)
    ax.axvline(2, lw=.74, dashes=(3, 2), color='#677e90', zorder=1)
    ax.errorbar(main.relative, main.validation_accuracy_percent, xerr=main.relative_ci95,
                yerr=main.validation_accuracy_percent_ci95, ls='none', ecolor='#9babb6',
                elinewidth=.57, capsize=0, alpha=.7, zorder=2)
    ax.plot(main.relative, main.validation_accuracy_percent, c='#78909c', lw=.93, zorder=3)
    ax.scatter(main.relative, main.validation_accuracy_percent, c=main.index, norm=norm, cmap=cmap,
               lw=.25, edgecolors='white', s=9, zorder=4)

    def annotate(step, label, pos, ha='left'):
        row = summary.loc[step]
        ink = cmap(norm(step))
        ax.annotate(label, xy=(row.relative, row.validation_accuracy_percent),
                    xytext=pos, textcoords='data', fontsize=7.0, ha=ha, va='center',
                    color=ink, fontweight='semibold', zorder=6,
                    arrowprops=dict(arrowstyle='-', color=ink, lw=.57, shrinkA=1.5, shrinkB=2.4))
    annotate(500, '500', (2.53, 30.4))
    annotate(2000, '2k', (2.25, 39.2))
    annotate(8000, '8k', (1.94, 48.5))
    annotate(20000, '20k', (2.01, 55.8))
    ax.set(xlim=(1.735, 2.82), ylim=(27.2, 57.3),
           xlabel=r'Relative-tail mean $\bar{\alpha}_{\rm w}$',
           ylabel='Validation accuracy (%)',
           xticks=[1.8,2.0,2.2,2.4,2.6,2.8], yticks=[30,35,40,45,50,55])
    ax.xaxis.label.set_color(color)
    ax.yaxis.label.set_color(color)

    ins = ax.inset_axes([.59, .59, .383, .323], facecolor='white', zorder=7)
    ins.set_title('Including initialization',fontsize=6.5,color=color,pad=2)
    ins.axvline(2, lw=.55, ls='--', color='#8098a5')
    ins.plot(summary.relative,summary.validation_accuracy_percent,c='#748894',lw=.63)
    ins.scatter(summary.relative,summary.validation_accuracy_percent,c=summary.index,cmap=cmap,norm=norm,s=3.3,
                edgecolors='none')
    init = summary.iloc[0]
    ins.errorbar(init.relative,init.validation_accuracy_percent,xerr=init.relative_ci95,
                 yerr=init.validation_accuracy_percent_ci95,fmt='o',ms=1.8,elinewidth=.6,c=cmap(0))
    ins.set(xlim=(1.6, 6.2), ylim=(0,59), xticks=[2,4,6], yticks=[0,50])
    ins.tick_params(colors=color,length=1.9,pad=1,width=.45,labelsize=5.6)
    ins.spines[['top','right']].set_visible(False)
    ins.spines[['bottom','left']].set(color='#9aacb6',lw=.55)
    fig.savefig(ROOT/'sgdm_early_accuracy.pdf', metadata={'CreationDate': None, 'ModDate':None})
    fig.savefig(ROOT/'sgdm_early_accuracy.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    seeds, summary = measurements()
    seeds.to_csv(ROOT/'seed_values.csv', index=False, float_format='%.12g')
    summary.to_csv(ROOT/'step_means.csv', float_format='%.12g')
    draw(summary)
