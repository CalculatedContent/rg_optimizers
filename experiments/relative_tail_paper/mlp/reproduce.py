"""Rebuild the MLP tables and both original plot designs from saved layer fits."""
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA, RESULTS, FIGURES = (ROOT/name for name in ('data','results','figures'))
KEY = ['cohort','seed','batch','rate','arm','epoch']
SETTING = [field for field in KEY if field != 'seed']
DATASETS = ['Digit MNIST','Fashion-MNIST']
ARMS = {'sgdm':'SGD + momentum','adamw':'AdamW','magnitude_graft':'Modified AdamW'}
COLORS = {20:'#63a6c9',30:'#24649a',60:'#8054a2',90:'#c77b20',120:'#973c2b'}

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

def scatter(ax, individual, means, x, y):
    for epoch,c in COLORS.items():
        s=individual[individual.epoch.eq(epoch)]
        ax.scatter(s[x],s[y],s=8.2,color=c,alpha=.34,linewidths=0,zorder=2)
        v=means[means.epoch.eq(epoch)&means.n_seeds.ge(2)]
        if v.empty:continue
        ax.errorbar(v[x],v[y],xerr=v[x+'_se'],yerr=v[y+'_se'],fmt='o',mfc='white',mec=c,
                    markersize=2.75,mew=.62,ecolor=c,elinewidth=.55,capsize=1.05,alpha=.9,zorder=3)
    ax.axvline(2,color='#3b454e',ls=':',lw=.9,zorder=1)
    ax.grid(axis='y',color='#dce3e7',lw=.42)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=2.5,pad=2)
    ax.set_axisbelow(True)

def best_mark(ax,x,y):
    ax.scatter([x],[y],marker='^',s=46,facecolor='#137a40',edgecolor='white',linewidth=.65,zorder=5)

def finish(fig,name,legend_y):
    epoch_keys=[Line2D([],[],linestyle='none',marker='o',color=c,markersize=4.5,label=str(e)) for e,c in COLORS.items()]
    best=Line2D([],[],linestyle='none',marker='^',color='#137a40',markersize=6,label='Best test accuracy')
    fig.legend(handles=epoch_keys+[best],loc='lower center',bbox_to_anchor=(.51,legend_y),ncol=6,
               columnspacing=1.1,handletextpad=.25,handlelength=1.15,frameon=False,fontsize=7.3)
    fixed=datetime(2000,1,1,tzinfo=timezone.utc)
    fig.savefig(FIGURES/(name+'.pdf'),metadata={'CreationDate':fixed,'ModDate':fixed})
    fig.savefig(FIGURES/(name+'.png'),dpi=230)
    plt.close(fig)

def plots(selected,means,hidden,gaps,winners):
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'axes.edgecolor':'#8797a1',
                         'axes.labelcolor':'#243d4c','axes.titlecolor':'#243d4c','axes.linewidth':.65,
                         'xtick.color':'#344955','ytick.color':'#344955','pdf.fonttype':42})
    fig=plt.figure(figsize=(7.25,4.30))
    for i,dataset in enumerate(DATASETS):
        top=.899-i*.388
        fig.text(.012,top+.065,dataset,weight='bold',color='#173e56',fontsize=10.4)
        for j,(arm,title) in enumerate(ARMS.items()):
            ax=fig.add_axes([.084+j*.304,top-.271,.268,.271])
            s=selected.query('dataset==@dataset and arm==@arm')
            v=means.query('dataset==@dataset and arm==@arm')
            win=winners.query('dataset==@dataset and arm==@arm').iloc[0]
            scatter(ax,s,v,'alpha','test_accuracy_pct')
            best_mark(ax,win.alpha,win.test_accuracy_pct)
            ax.set(xlim=(1.53,3.1),xticks=[1.6,2.0,2.4,2.8],ylim=[(95.82,98.93),(85.0,90.78)][i],
                   yticks=[[96,97,98],[86,88,90]][i])
            ax.set_title(f'{title}  ·  {win.test_accuracy_pct:.2f}%',fontsize=8.1,pad=2.4,weight='bold')
            if not i: ax.tick_params(labelbottom=False)
            if j==0: ax.set_ylabel('Test accuracy (%)')
    fig.text(.52,.131,'Relative-tail weighted mean α',ha='center',size=9)
    fig.text(.52,.074,'Completed epochs',ha='center',size=7.7)
    finish(fig,'figure15_accuracy',.003)

    fig=plt.figure(figsize=(7.25,5.15))
    for i,dataset in enumerate(DATASETS):
        top=.905-i*.389
        fig.text(.012,top+.06,dataset,weight='bold',color='#173e56',fontsize=10.4)
        for j,(arm,title) in enumerate(ARMS.items()):
            win=winners.query('dataset==@dataset and arm==@arm').iloc[0]
            for k,layer in enumerate(['fc1','fc2']):
                ax=fig.add_axes([.084+j*.304,top-.135-k*.148,.268,.135])
                s=hidden.query('dataset==@dataset and arm==@arm and layer==@layer')
                v=gaps.query('dataset==@dataset and arm==@arm and layer==@layer')
                scatter(ax,s,v,'alpha_layer','gap')
                t=s[np.logical_and.reduce([s[col].eq(win[col]) for col in KEY])].iloc[0]
                best_mark(ax,t.alpha_layer,t.gap)
                ax.axhline(0,color='#687984',lw=.65,zorder=1)
                ax.set(xlim=(1.25,4.62),xticks=[1.5,2,3,4],ylim=(-150,150),yticks=[-100,0,100])
                if k==0:
                    ax.set_title(title,fontsize=8.4,weight='bold',pad=2.2)
                if k==0 or i==0:
                    ax.tick_params(labelbottom=False)
                if j==0:
                    ax.set_ylabel(layer.upper()+' gap')
    fig.text(.52,.126,'Individual layer α',ha='center',size=9)
    fig.text(.52,.072,'Completed epochs',ha='center',size=7.7)
    finish(fig,'figure16_erg_gap',.003)

if __name__=='__main__':
    plots(*write_tables(*estimates()))
    print('Rebuilt both figures and all MLP result tables.')
