"""Draw aligned WeightWatcher K/Q and all-matrix comparisons for completed models."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parent
SCALE = json.loads((BASE / 'new.json').read_text())
HYBRID = json.loads((BASE / 'hybrid.json').read_text())
SCALE.update(HYBRID)
NAMES = {
    'transformer-muon':'Transformer++ 1B · Muon', 'transformer-adamw':'Transformer++ 1B · AdamW',
    'gla-muon':'GLA 1B · Muon', 'gla-adamw':'GLA 1B · AdamW', 'pythia-410m':'Pythia 410M',
    'pythia-1p4b':'Pythia 1.4B', 'pythia-6p9b':'Pythia 6.9B', 'pythia-12b':'Pythia 12B',
    'qwen':'Qwen2.5 7B', 'olmo':'OLMo 2 7B', 'moonlight':'Moonlight 16B · base',
    'ijepa':'I-JEPA H/14', 'vjepal':'V-JEPA 2 L', 'vjepah':'V-JEPA 2 H', 'dinov2':'DINOv2 Large',
    'dit256':'DiT XL/2 · 256', 'dit512':'DiT XL/2 · 512', **{k:v[1] for k,v in SCALE.items()}
}
ORDER = ('transformer-muon transformer-adamw gla-muon gla-adamw pythia-410m pythia-1p4b '
         'pythia-6p9b pythia-12b qwen q25-14b q25-32b q25-72b q3-8b q3-32b q35-9b q35-27b q4-35b olmo olmo-32b '
         'moonlight moon-instruct kimi-48b ijepa vjepal vjepah vjepag dinov2 dinog dit256 dit512').split()
INK, SUB, RED, BLUE, TEAL = '#112c42','#405b70','#bb4032','#0464ae','#14715e'
METHODS = [('ww_alpha','s',RED,'WWFit (MLE)'),('slope_alpha','o',BLUE,'Slope MP')]
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'svg.hashsalt':'ww25',
                     'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.bottom':False,'axes.spines.left':False})


def read_batch(path):
    df = pd.read_csv(path/'matrices.csv', low_memory=False)
    if (path/'coverage.csv').exists():
        cov = pd.read_csv(path/'coverage.csv')
        if not (cov['files'].eq(cov['expected']) & cov['issues'].isna()).all():
            raise ValueError('Incomplete checkpoint coverage in ' + str(path))
        if set(df.key) != set(cov.key) or len(df) != cov.matrices.sum():
            raise ValueError('Inconsistent coverage report')
    good = df.ww_status.eq('ok') & df.slope_status.eq('ok') & df.slope_k.ge(1) & df.slope_h.ge(10)
    if not df.paired.eq(good).all() or df.duplicated(['key','matrix']).any():
        raise ValueError('Pairing or identity mismatch')
    if not np.isfinite(df.loc[good,['ww_alpha','slope_alpha']].values).all():
        raise ValueError('Non-finite paired fit')
    df['part'] = df.key
    pred = df.key.str.startswith('vjepa') & df.matrix.str.startswith('predictor.')
    df.loc[pred, 'part'] += '-pred'
    is_delta = df.key.isin(['q35-9b','q35-27b','q4-35b']) & df.matrix.str.contains('.linear_attn.', regex=False)
    is_mla = df.key.eq('kimi-48b') & df.matrix.str.extract(r'layers\.(\d+)\.',expand=False).isin(['3','7','11','15','19','23','26'])
    df.loc[is_delta,'part'] += '-delta'
    df.loc[is_mla,'part'] += '-mla'
    return df


def aggregate(a):
    records = []
    for (key, part, role), sub in a[a.role.isin(['K','Q','KV_A','KV_B'])].groupby(['key','part','role']):
        records.append(summarize(key,part,role,sub))
    for key, sub in a.groupby('key'):
        records.append(summarize(key,key,'all',sub))
    return pd.DataFrame(records)


def summarize(key, part, role, sub):
    b = sub.loc[sub.paired]
    label = NAMES[key]
    if role != 'all' and key.startswith('vjepa'):
        label += ' · ' + ('predictor' if part.endswith('-pred') else 'encoder')
    if role != 'all' and key in ('q35-9b','q35-27b','q4-35b'):
        label = {'q35-9b':'Qwen3.5 9B','q35-27b':'Qwen3.5 27B','q4-35b':'Qwen4 35B'}[key]
        label += ' · ' + ('DeltaNet' if part.endswith('-delta') else 'QSA' if key=='q4-35b' else 'full')
    if role != 'all' and key == 'kimi-48b':
        label = 'Kimi Linear 48B · ' + ('MLA' if part.endswith('-mla') else 'KDA')
    d = dict(key=key, label=label, part=part, role=role, paired=len(b), total=len(sub))
    for col, *_ in METHODS:
        d[col] = b[col].mean()
        d[col+'_sd'] = b[col].std()
        d[col+'_within_0p2'] = b[col].between(1.8,2.2).sum()
    d['slope_at_upper_bound'] = b.slope_alpha.ge(6.5-1e-5).sum()
    d['slope_closer_to_2'] = b.slope_alpha.sub(2).abs().lt(b.ww_alpha.sub(2).abs()).sum()
    d['slope_overlap'] = b.slope_overlap.eq(True).sum()
    common = b.dropna(subset=['ww_common_log_rmse','slope_common_log_rmse'])
    d['common_tail_scored'] = len(common)
    d['slope_lower_log_rmse'] = common.slope_common_log_rmse.lt(common.ww_common_log_rmse).sum()
    return d


def chart(a, summary, out, show_new=True):
    keys = [k for k in ORDER if k in set(a.key)]
    if len(keys) != a.key.nunique():
        raise ValueError('Missing plot labels')
    sections = {k:list(summary.loc[(summary.key==k)&(summary.role=='Q'),'part']) for k in keys}
    for k in sections:
        if k.startswith(('q35-', 'q4-')):
            sections[k]=[k+'-delta',k]
    parts = [part for k in keys for part in sections[k]]
    lookup = summary.set_index(['part','role'])
    kq = a[a.role.isin(['K','Q'])]
    eligible = a[a.paired]
    bound = eligible.slope_alpha.ge(6.5-1e-5)
    nbound = int(bound.sum())
    n_kq_bound = int((bound & eligible.role.isin(['K','Q'])).sum())
    n = len(parts)
    max_alpha = summary[summary.role.isin(['K','Q','all'])][['ww_alpha','slope_alpha']].max().max()
    xmax = max(8,int(np.ceil(max_alpha+.16)))
    fig = plt.figure(figsize=(17.6,4.5+.325*n))
    h = fig.get_figheight()
    def at(inches):
        return 1-inches/h
    def line(y, start=.022, end=.978, lw=1):
        fig.add_artist(Line2D([start,end],[y,y],transform=fig.transFigure,color='#b9cddb',lw=lw))
    title = (f'Power-law exponents across {len(keys)} public checkpoints' if show_new else 'Power-law exponents in Qwen and Kimi Linear')
    fig.text(.022,at(.62),title,weight='bold',size=25.2)
    fig.text(.978,at(.62),'WeightWatcher',weight='bold',color=BLUE,ha='right',size=18)
    fig.text(.022,at(1.14),'Both estimators use the same eligible matrices in each comparison.',size=14.4,color=SUB)
    handles = [Line2D([],[],linestyle='',marker=m,mfc=c,mec='white',markersize=11,label=t)
               for _,m,c,t in METHODS] + [Line2D([],[],ls=(0,(2,2)),color=TEAL,lw=1.9,label='α = 2')]
    fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.978,at(1.08)),ncol=3,frameon=False,
               fontsize=13.8,handlelength=1.3,handletextpad=.38,columnspacing=1.25,borderaxespad=0)
    line(at(1.45))
    fig.text(.22,at(1.89),'Keys and queries',size=17.2,weight='bold')
    fig.text(.685,at(1.89),f'{kq.paired.sum():,} / {len(kq):,} paired',size=13.5,color=SUB,ha='right')
    fig.text(.719,at(1.89),'All matrices',size=17.2,weight='bold')
    fig.text(.977,at(1.89),f'{len(eligible):,} / {len(a):,} paired',size=13.5,color=SUB,ha='right')
    fig.add_artist(Line2D([.702,.702],[1.37/h,at(1.61)],transform=fig.transFigure,color='#b9cddb',lw=1.1))
    specs = [(.22,.164,.434,'K','Keys (K)'),(.470,.164,.685,'Q','Queries (Q)'),(.719,.164,.977,'all','All types')]
    ymin = 1.86/h
    height = .325*n/h
    def yfig(i):
        return ymin+height-(i+.5)*height/n
    def header(x,t,ha='left'):
        fig.text(x,at(2.47),t,ha=ha,size=12.5,weight='bold',color=SUB)
    header(.022,'Checkpoint')
    if show_new:
        fig.text(.207,at(2.47),'New in bold',size=10.75,ha='right',color=SUB)
    for y,part in enumerate(parts):
        key = lookup.loc[(part,'Q'),'key']
        if y%2==0:
            fig.add_artist(Rectangle((.018,yfig(y+.5)),.672,height/n,transform=fig.transFigure,
                                     fc='#eff4f9',lw=0,zorder=-5))
        if part == sections[key][0] and key in ('pythia-410m','qwen','q3-8b','q35-9b','olmo','moonlight','ijepa','dinov2','dit256'):
            line(yfig(y-.5),.018,.690,.75)
            line(yfig(y-.5),.716,.981,.75)
        l = lookup.loc[(part,'Q'),'label']
        fig.text(.022,yfig(y),l,va='center',size=12.15,weight='bold' if show_new and key in SCALE else 'normal')
    for start,w,end,role,title in specs:
        header(start,title)
        header(end,'Paired',ha='right')
        ax = fig.add_axes([start,ymin,w,height],facecolor='none')
        ax.set_xlim(.88,xmax+.12)
        ax.set_ylim(n-.5,-.5)
        ax.set_xticks(np.arange(1,xmax+1,1 if xmax<=10 else 2))
        ax.set_yticks([])
        ax.tick_params(length=0,pad=6,labelsize=11.9)
        ax.grid(axis='x',color='#d6e1ea',lw=.72)
        ax.axvline(2,color=TEAL,lw=1.65,ls=(0,(2,2)))
        ax.set_xlabel('Mean α',fontsize=12.2,labelpad=4,color=SUB)
        for i,k in enumerate(keys if role=='all' else parts):
            span = len(sections[k]) if role=='all' else 1
            y = parts.index(sections[k][0] if role=='all' else k)+(span-1)*.5
            if role=='all' and i%2==0:
                fig.add_artist(Rectangle((.716,yfig(y+span*.5)),.265,span*height/n,
                                         transform=fig.transFigure,fc='#eff4f9',lw=0,zorder=-5))
            missing = (k,role) not in lookup.index
            if missing and not (k in ('moonlight','moon-instruct','kimi-48b-mla') and role=='K'):
                raise ValueError(f'Missing {k} {role}')
            row = None if missing else lookup.loc[(k,role)]
            counts = '—' if missing else f'{row.paired:,} / {row.total:,}'
            fig.text(end,yfig(y),counts,ha='right',va='center',color=SUB,size=11.25)
            if missing or not row.paired:
                ax.text(.5,y,'Compressed KV' if missing else 'No paired fits',ha='center',va='center',
                        transform=ax.get_yaxis_transform(),size=11.2,color=SUB,
                        bbox=dict(facecolor='#eff4f9' if i%2==0 else 'white',edgecolor='none',pad=1.4))
                continue
            for index,(col,m,c,t) in enumerate(METHODS):
                ax.scatter(row[col],y+(.155 if index else -.155),s=77 if index else 69,
                           marker=m,c=c,ec='white',lw=.8,zorder=5)
    line(1.06/h)
    note = ('The left panels separate attention types and V-JEPA 2 components. The right panel includes all eligible weights, including experts.' if show_new else
            'The left panels separate decoder attention types. Kimi MLA uses compressed key/value factors. The right panel includes expert weights.')
    fig.text(.022,.65/h,note,size=12.3,color=SUB)
    fig.text(.022,.27/h,f'Counts show paired fits / total matrices. Slope MP flagged {nbound:,} fits at its upper bound of 6.5, including {n_kq_bound:,} keys or queries.',size=12.2,color=SUB)
    for ext, dpi in [('png',180),('svg',100),('pdf',100)]:
        meta = {'Date':None} if ext == 'svg' else {}
        fig.savefig(out.with_suffix('.'+ext),dpi=dpi,metadata=meta)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('batches',nargs='+',type=Path)
    args = parser.parse_args()
    a = pd.concat([read_batch(batch) for batch in args.batches],ignore_index=True)
    if a.duplicated(['key','matrix']).any():
        raise ValueError('Overlapping batches')
    summary = aggregate(a)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    summary.to_csv(args.output.with_suffix('.csv'),index=False)
    chart(a,summary,args.output,show_new=len(args.batches)>1)
    for title,sel in [('prior',~a.key.isin(SCALE)),('added',a.key.isin(SCALE)),('all',a.key.notna())]:
        d = a[sel]
        if not len(d):
            continue
        b = d[d.paired & d.role.isin(['K','Q'])]
        closer = b.slope_alpha.sub(2).abs().lt(b.ww_alpha.sub(2).abs())
        fitted = summary[summary.key.isin(d.key) & summary.ww_alpha.notna()]
        kq = fitted[fitted.role.isin(['K','Q'])]
        allm = fitted[fitted.role.eq('all')]
        print(title, d.key.nunique(),len(d),d.paired.sum(),len(b),closer.sum(),
              'closer mean',kq.slope_alpha.sub(2).abs().lt(kq.ww_alpha.sub(2).abs()).sum(),len(kq),
              'lower overall',allm.slope_alpha.lt(allm.ww_alpha).sum(),len(allm))
if __name__ == '__main__':
    main()
