"""Recompute relative-tail MLP averages and redraw Figure 15, and relabel the archived Figure 16."""
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA, RESULTS, FIGURES = (ROOT/name for name in ('data','results','figures'))
KEY = ['cohort','seed','batch','rate','arm','epoch']
SETTING = [field for field in KEY if field != 'seed']
DATASETS = ['Digit MNIST','Fashion-MNIST']
ARMS = {'sgdm':'SGD + momentum','adamw':'AdamW','magnitude_graft':'Corrected AdamW'}
COLORS = {20:'#70aed4',30:'#24649a',60:'#8256a1',90:'#d17a17',120:'#933a28'}

def estimates():
    fits = pd.read_csv(DATA/'layers.csv.gz')
    metric = pd.read_csv(DATA/'metrics.csv.gz')
    assert len(fits) == 3510 and not fits.duplicated(KEY+['layer']).any()
    assert fits.groupby(KEY).layer.nunique().eq(3).all()
    assert fits.groupby(KEY).test_accuracy_pct.nunique().eq(1).all()
    assert fits.k_pl.between(1, fits.M).all() and fits.D.between(0,1).all()
    assert np.isfinite(fits.alpha_layer).all()
    fits['weight'] = (fits.k_pl / fits.M) / (fits.D + .02)
    fits['weight_share'] = fits.weight / fits.groupby(KEY).weight.transform('sum')
    fits['alpha_contribution'] = fits.weight_share * fits.alpha_layer
    fits['gap'] = fits.k_erg - fits.k_pl
    models = fits.groupby(KEY,as_index=False).agg(alpha=('alpha_contribution','sum'),
                                                  test_accuracy_pct=('test_accuracy_pct','first'))
    models = models.merge(metric,on=KEY,validate='one_to_one')
    assert len(models) == 1170
    models['dataset'] = np.where(models.cohort.eq('Digits sweep'),DATASETS[0],DATASETS[1])
    models['test_correct'] = (models.test_accuracy_pct * 100).round().astype(int)
    np.testing.assert_allclose(models.test_accuracy_pct*100,models.test_correct,atol=1e-6)
    models['collapsed'] = (models.cohort.eq('Digits sweep') & models.arm.eq('magnitude_graft') &
                           models.batch.eq(128) & models.rate.eq(2) & models.test_correct.eq(1135))
    assert models.collapsed.sum() == 17
    fits = fits.merge(models[KEY+['dataset','collapsed']],on=KEY,validate='many_to_one')
    return fits, models

def summary(data, measures, groups):
    aggs = {'n_seeds': ('seed','nunique')}
    for field in measures:
        aggs[field] = (field,'mean')
        aggs[field+'_se'] = (field,'sem')
        aggs[field+'_n'] = (field,'count')
    return data.groupby(groups,as_index=False).agg(**aggs)

def best_models(models, by, score):
    # Exact count or recorded validation percentage is the primary ranking.
    ranked = models.assign(distance=(models.alpha-2).abs()).sort_values(
        [score,'distance','epoch','seed','batch','rate'],
        ascending=[False,True,True,True,True,True])
    return ranked.groupby(by,as_index=False).head(1).drop(columns='distance')

def write_tables(fits, models):
    RESULTS.mkdir(exist_ok=True)
    def save(data, name):
        data.to_csv(RESULTS/(name+'.csv'),index=False)
    save(models,'checkpoints')
    save(fits[KEY+['layer','weight','weight_share','alpha_contribution','gap']],'layer_contributions')
    measures=['alpha','test_accuracy_pct','test_loss','validation_loss','validation_accuracy_pct']
    save(summary(models,measures,SETTING),'all_settings')
    selected=models.loc[~models.collapsed]
    accuracy=summary(selected,measures,['dataset']+SETTING)
    save(accuracy,'figure15_seed_means')
    hidden=fits[fits.layer.isin(['fc1','fc2'])]
    gaps=summary(hidden,['alpha_layer','gap'],['dataset']+SETTING+['layer'])
    save(gaps,'figure16_seed_means')
    winners=best_models(models,['dataset','arm'],'test_correct')
    save(winners,'test_selected_checkpoints')
    endpoints=models[models.epoch.eq(120)].copy()
    assert len(endpoints)==268 and endpoints.validation_accuracy_pct.notna().all()
    save(best_models(endpoints,['cohort'],'validation_accuracy_pct'),'validation_selected_checkpoints')
    central=endpoints.query('batch==256 and rate==1').groupby(['cohort','seed']).filter(lambda x:x.arm.nunique()==3)
    assert central.groupby('cohort').seed.nunique().to_dict()=={'Digits sweep':5,'Fashion original':3,'Fashion continuation':2}
    save(central,'central_checkpoints')
    save(summary(central,measures,['cohort','arm']),'central_seed_means')
    central_layers=fits.merge(central[KEY],on=KEY,validate='many_to_one')
    save(summary(central_layers,['alpha_layer','gap','weight_share'],['cohort','arm','layer']),'central_layer_means')
    pairs=endpoints.query("cohort=='Digits sweep' and not (batch==128 and rate==2)").pivot(
        index=['seed','batch','rate'],columns='arm',values=['alpha','test_accuracy_pct'])
    paired=pd.DataFrame({'native_alpha':pairs['alpha','adamw'],'modified_alpha':pairs['alpha','magnitude_graft'],
                         'native_accuracy':pairs['test_accuracy_pct','adamw'],'modified_accuracy':pairs['test_accuracy_pct','magnitude_graft']}).reset_index()
    paired['higher_alpha']=paired.modified_alpha>paired.native_alpha
    paired['closer_to_two']=(paired.modified_alpha-2).abs()<(paired.native_alpha-2).abs()
    paired['higher_accuracy']=paired.modified_accuracy>paired.native_accuracy
    assert len(paired)==40
    save(paired,'stable_digit_pairs')
    ends=hidden[hidden.epoch.eq(120)].copy()
    ends['slope_side']=np.where(ends.alpha_layer>2,'above','below')
    assert not ends.alpha_layer.eq(2).any()
    ends['gap_sign']=np.sign(ends.gap).astype(int)
    save(ends.groupby(['arm','slope_side','gap_sign']).size().rename('layers').reset_index(),'gap_sign_counts')
    return selected,accuracy,hidden,gaps,winners

def draw_figure15(checkpoints, means, winners):
    """Use v9's page, axes, font sizes, epoch palette and winner symbols."""
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#8e9ba6', 'axes.axisbelow': True})
    fig = plt.figure(figsize=(7.9, 6.05))
    for i, dataset in enumerate(DATASETS):
        top = .897 - i*.399
        fig.text(.02, top+.070, dataset, fontsize=12, weight='bold', color='#173e56')
        ylimits, yticks = [((95.7,98.95),[96,97,98]),((85.4,90.55),[86,87,88,89,90])][i]
        for j, (arm, label) in enumerate(ARMS.items()):
            records = checkpoints[(checkpoints.dataset == dataset) & (checkpoints.arm == arm)]
            settings = means[(means.dataset == dataset) & (means.arm == arm)]
            best = winners[(winners.dataset == dataset) & (winners.arm == arm)].squeeze()
            ax = fig.add_axes([.094+j*.308, top-.278, .270, .278])
            # Cover every non-collapsed checkpoint under the new weighting.
            ax.set(xlim=(1.55,3.07), xticks=np.arange(1.6,3.01,.2), ylim=ylimits, yticks=yticks)
            ax.grid(axis='y', linewidth=.5, color='#dde4e8')
            ax.tick_params(length=2.5, pad=2)
            ax.axvline(2, linestyle=':', linewidth=1.2, color='#384551', zorder=0.9)
            ax.set_title(f'{label} · {best.test_accuracy_pct:.2f}%', size=9.5, weight='bold', pad=3)
            for epoch, color in COLORS.items():
                pts = records[records.epoch.eq(epoch)]
                ax.scatter(pts.alpha, pts.test_accuracy_pct, s=17, c=color, alpha=.63,
                           linewidths=.2, edgecolors='white', zorder=2)
                center = settings[settings.epoch.eq(epoch)]
                if center.empty:
                    continue
                assert center.n_seeds.ge(2).all()
                assert (center.alpha-center.alpha_se).ge(1.55).all()
                assert (center.alpha+center.alpha_se).le(3.07).all()
                assert (center.test_accuracy_pct-center.test_accuracy_pct_se).ge(ylimits[0]).all()
                assert (center.test_accuracy_pct+center.test_accuracy_pct_se).le(ylimits[1]).all()
                ax.errorbar(center.alpha, center.test_accuracy_pct, xerr=center.alpha_se,
                            yerr=center.test_accuracy_pct_se, fmt='o', mfc='white', mec=color,
                            markersize=2.4, markeredgewidth=.55, ecolor=color,
                            elinewidth=.55, capsize=1.05, alpha=.94, zorder=3)
            ax.scatter([best.alpha],[best.test_accuracy_pct],s=95,marker='^',c='#127f42',
                       edgecolor='white',lw=.8,zorder=8)
            assert records.alpha.between(1.55,3.07).all()
            assert records.test_accuracy_pct.between(*ylimits).all()
            if j == 0:
                ax.set_ylabel('Test accuracy (%)', fontsize=9)
    fig.text(.51,.143,'Relative-tail weighted average layer α',ha='center',va='bottom',size=10.5)
    handles=[Line2D([],[],label=str(epoch),marker='o',linestyle='none',color=color,markersize=6)
             for epoch,color in COLORS.items()]
    handles.append(Line2D([],[],label='Best accuracy',marker='^',linestyle='none',
                          color='#127f42',markersize=8))
    fig.legend(handles=handles, title='Completed training epochs', loc='lower center',
               bbox_to_anchor=(.51,.003), ncol=6, frameon=False, handlelength=1,
               columnspacing=1.45, handletextpad=.3, fontsize=9)
    fixed_date=datetime(2000,1,1,tzinfo=timezone.utc)
    fig.savefig(FIGURES/'figure15_accuracy.pdf',metadata={'CreationDate':fixed_date,'ModDate':fixed_date})
    fig.savefig(FIGURES/'figure15_accuracy.png',dpi=175)
    plt.close(fig)


def retitle_gap_plate(page):
    """Retitle the archived vector panel in place without redrawing its data."""
    old_title = 'Modified AdamW'
    new_title = ARMS['magnitude_graft']
    spans = [span for block in page.get_text('dict')['blocks'] for line in block.get('lines', [])
             for span in line['spans'] if span['text'] == old_title]
    assert len(spans) == 2 and all(s['font'] == 'DejaVuSans-Bold' for s in spans)
    font_file = findfont(FontProperties(family='DejaVu Sans', weight='bold'))
    font = pymupdf.Font(fontfile=font_file)
    for span in spans:
        page.add_redact_annot(span['bbox'], fill=False)
    page.apply_redactions(images=0, graphics=0)
    for span in spans:
        old_box = pymupdf.Rect(span['bbox'])
        width = font.text_length(new_title, fontsize=span['size'])
        x = (old_box.x0 + old_box.x1 - width) / 2
        page.insert_text((x, span['origin'][1]), new_title, fontsize=span['size'],
                         fontname='OptimizerHeading', fontfile=font_file)


def assemble_plates():
    with pymupdf.open(FIGURES/'figure15_accuracy.pdf') as updated:
        with pymupdf.open(DATA/'v9_figures16_18.pdf') as preserved:
            assert len(updated)==1 and len(preserved)==3
            retitle_gap_plate(preserved[0])
            with pymupdf.open() as gap_figure:
                gap_figure.insert_pdf(preserved, from_page=0, to_page=0)
                gap_figure.save(FIGURES/'figure16_erg_gap.pdf',garbage=4,deflate=True,no_new_id=True)
                gap_page = gap_figure[0]
                # Match the width of the original 175-dpi Matplotlib preview.
                scale = int(gap_page.rect.width * 175 / 72) / gap_page.rect.width
                preview = gap_page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
                preview.set_dpi(175, 175)
                preview.save(FIGURES/'figure16_erg_gap.png')
            updated.insert_pdf(preserved)
        updated.save(FIGURES/'optimizer_figures.pdf',garbage=4,deflate=True,no_new_id=True)


if __name__ == '__main__':
    selected, accuracy, _, _, winners = write_tables(*estimates())
    draw_figure15(selected, accuracy, winners)
    assemble_plates()
    print(f'Rebuilt Figure 15 with {len(selected)} checkpoints and {len(accuracy)} across-seed estimates.')
