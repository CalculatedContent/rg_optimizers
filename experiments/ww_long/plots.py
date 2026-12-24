"""Produce the vector plot book and its cross-run overview.

Run python plots.py results with means.csv and correlations.csv from scores.
Inputs are never reweighted here. Requires matplotlib, pandas, numpy, reportlab
and PyMuPDF. Model order follows plan.csv when available.
"""
from pathlib import Path
import argparse
import math
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

W, H = 1060, 932
INK = '#112F43'
MID = '#455F72'
RULE = '#D9E4E9'
GOLD = '#BB6317'
TEAL = '#007965'
BLUE = '#1F62A2'
PALE = '#F0F5F8'
WHITE = '#FFFFFF'
EST = {'mle': ('MLE', BLUE), 'slope_mp': ('Slope-MP', TEAL)}
SCOPES = {'K':'Keys', 'Q':'Queries', 'KQ':'Keys + queries', 'all':'All block projections'}
METHODS = {'arithmetic':'Arithmetic', 'geometric':'Geometric', 'harmonic':'Harmonic', 'inv_ks':'Inverse KS',
           'tail':'Tail fraction', 'tail_count':'Tail count', 'direct_er':'Effective rank', 'erwam':'Frozen rank weights'}
for name, wt in [('reg','normal'), ('bold','bold')]:
    f = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight=wt))
    fm.registerFont(TTFont(name, f))


def pretty(name):
    if name.startswith('Gemstone-'):
        return name.replace('Gemstone-', 'Gemstone ').replace('_lr_ablation',' · half LR').replace('x','×')
    if name.startswith('OpenELM-'):return name + ' · BOS'
    if name.startswith('ettin-decoder-'):
        return 'Ettin decoder ' + name.rsplit('-',1)[-1].upper() + ' · BOS'
    return (name.replace('hubble-1b-', 'Hubble 1B · ').replace('b_toks-standard-hf','B tokens')
            .replace('OLMo-2-0425-1B','OLMo 2 1B · 0425'))


def value(x, sig=4):
    if not np.isfinite(x):
        return '—'
    if x >= 1e5:
        return f'{x:.2e}'
    return f'{x:.{sig}g}'


def sign(x, places=2):
    if not np.isfinite(x):
        return '—'
    if abs(x)<.5*10**(-places):
        return f'{0:.{places}f}'
    return f'{x:+.{places}f}'.replace('-','−')


def color(x):
    if not np.isfinite(x):
        return '#F1F4F6', MID
    lo = np.asarray([249,249,247])
    hi = np.asarray([7,105,94]) if x >= 0 else np.asarray([168,69,15])
    t = min(abs(x),1.)**1.12
    rgb = (lo*(1-t) + hi*t).round().astype(int)
    return '#%02x%02x%02x'%tuple(rgb), WHITE if t > .68 else INK


def scale(a, ticks):
    # Keep every finite observation. For a large ratio a log axis reveals
    # variation among smaller values without discarding the extreme points.
    a = np.asarray(a, float)
    lo, hi = a.min(), a.max()
    log = lo>0 and hi/lo >= 3
    transform = math.log10 if log else float
    l, h = transform(lo), transform(hi)
    gap = h-l
    pad = .098*gap if gap > 1e-11*max(abs(l),1.) else max(.01,.04*abs(h))
    l, h = l-pad, h+pad
    if log:
        steps = [1,1.5,2,3,4,6,8] if h-l<1 else [1,2,5]
        choices = [math.log10(k)+e for e in range(math.floor(l),math.ceil(h)+1)
                   for k in steps if l < math.log10(k)+e < h]
        if len(choices)>ticks:
            choices = [choices[i] for i in np.linspace(0,len(choices)-1,ticks).round().astype(int)]
        labels = [value(10**t) for t in choices]
    else:
        vals = MaxNLocator(nbins=ticks,steps=[1,2,2.5,5,10]).tick_values(l,h)
        choices = [v for v in vals if l<=v<=h]
        if len(choices)<2:choices=[l,h]
        if len(choices)>ticks:choices=choices[::2]
        for sig in range(4,11):
            labels = [value(v,sig) for v in choices]
            if len(set(labels))==len(labels):break
    return lambda v:(transform(v)-l)/(h-l), [((v-l)/(h-l),label) for v,label in zip(choices,labels)],log


class Book:
    def __init__(self, dest, m, r, plan):
        self.c = Canvas(str(dest), pagesize=(W,H), pageCompression=1)
        self.c.setTitle('WeightWatcher · Mean α and perplexity through pretraining')
        self.c.setAuthor('WeightWatcher analysis')
        self.rho = r.set_index(['model','scope','estimator','method']).rho.to_dict()
        self.groups = {k:g.sort_values('step') for k,g in m.groupby(['model','scope','estimator','method'],sort=False)}
        self.meta = {}
        from makeflow import names as by_size
        order = [n for n in by_size if plan is not None and n in plan.model.values]
        measured = list(m.model.unique())
        self.names = [s for s in dict.fromkeys(order + measured) if s in measured]
        for name in self.names:
            saves = m[m.model==name].drop_duplicates(['step','revision']).sort_values('step')
            i = saves.ppl.idxmin()
            planned = len(plan[plan.model==name]) if name in order else len(saves)
            self.meta[name] = (len(saves), planned, saves.step.min(), saves.step.max(),
                               saves.loc[i,'step'], saves.loc[i,'ppl'], scale(saves.ppl,4))
        self.h = H

    def text(self,x,y,s,size=11,col=INK,b=False,align='left',fit=None):
        s = str(s)
        font = 'bold' if b else 'reg'
        if fit:
            size = min(size,size*fit/max(.01,fm.stringWidth(s,font,size)))
        self.c.setFillColor(HexColor(col))
        self.c.setFont(font,size)
        {'left':self.c.drawString,'right':self.c.drawRightString,'center':self.c.drawCentredString}[align](x,self.h-y,s)

    def line(self,x,y,x1,y1,col=RULE,width=.8):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.line(x,self.h-y,x1,self.h-y1)

    def box(self,x,y,w,h,col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x,self.h-y-h,w,h,fill=1,stroke=0)

    def point(self,x,y,col,full=True,best=False,r=3.75):
        c=self.c
        c.saveState()
        c.setLineWidth(1.05)
        c.setFillColor(HexColor(col))
        c.setStrokeColor(HexColor(col))
        c.setFillAlpha(.84)
        c.circle(x,self.h-y,r,stroke=int(not full),fill=int(full))
        if best:
            c.setStrokeColor(HexColor(GOLD))
            c.setLineWidth(1.4)
            c.circle(x,self.h-y,r+2.35,stroke=1,fill=0)
        c.restoreState()

    def cell(self,x,y,w,h,v,font=11.3):
        bg,fg = color(v)
        self.box(x+.7,y+.7,w-1.4,h-1.4,bg)
        self.text(x+w/2,y+h/2+.32*font,sign(v),font,fg,True,'center')

    def coverage(self,name,est,scope='all',method='erwam'):
        b=self.groups.get((name,scope,est,method))
        if b is None or b.n_total.sum()==0:return '—'
        f = b.n_valid.sum()/b.n_total.sum()
        return '100%' if f==1 else ('>99%' if f>=.995 else f'{f:.0%}')

    def overview(self):
        count = len(self.names)
        rowheight = 27 if count<=25 else 23.5
        self.h=round(266+rowheight*count)
        self.c.setPageSize((W,self.h))
        self.c.bookmarkPage('overview')
        self.c.addOutlineEntry('Model comparison','overview')
        self.text(34,29,'WEIGHTWATCHER     /     LONG TRAINING RUNS',10.2,TEAL,True)
        self.text(W-34,29,f'{count} runs    ·    {sum(self.meta[x][0] for x in self.names):,} measured checkpoints',11,MID,True,'right')
        self.text(33,65,'How mean α tracks perplexity during training',25,INK,True)
        self.text(34,89,'Spearman ρ within each run, using fixed Shakespeare weights assigned in descending effective-rank order.',13,MID)
        self.text(34,115,'Lower α goes with',11.6,INK,True)
        self.text(157,115,'higher perplexity',11.6,GOLD,True)
        for j,v in enumerate(np.linspace(-1,1,21)):self.box(281+6.8*j,104,7.0,12,color(v)[0])
        self.text(437,115,'lower perplexity',11.6,TEAL,True)
        self.text(W-34,115,'K = keys     Q = queries     K+Q = pooled     All = all block projections',11.4,MID,False,'right')
        self.line(34,130,W-34,130)
        sx=360
        gap=10
        cw=72
        self.text(35,169,'Training run',11.2,MID,True)
        self.text(255,169,'N',11.2,MID,True,'center')
        self.text(318,150,'Valid fits',10.8,MID,True,'center')
        self.text(318,169,'MLE / MP',10.3,MID,True,'center')
        for i,(est,(label,col)) in enumerate(EST.items()):
            a=sx+i*(4*cw+gap)
            self.text(a+2*cw,150,label,12.7,col,True,'center')
            for j,v in enumerate(['K','Q','K+Q','All']):
                self.text(a+(j+.5)*cw,169,v,11.4,MID,True,'center')
        self.text(984,150,'Minimum',10.9,MID,True,'center')
        self.text(984,169,'PPL',10.9,MID,True,'center')
        for i,name in enumerate(self.names):
            y=179+i*rowheight
            k=y+rowheight/2+4
            n,planned,_,_,_,ppl,_=self.meta[name]
            if i%2==0:self.box(33,y,993,rowheight,PALE)
            self.text(36,k,pretty(name),11.8,INK,True,'left',192)
            self.text(255,k,str(n) if n==planned else f'{n}/{planned}',11.3,INK,n!=planned,'center')
            self.text(318,k,self.coverage(name,'mle')+' / '+self.coverage(name,'slope_mp'),10.4,MID,False,'center',72)
            for j,est in enumerate(EST):
                for t,scope in enumerate(SCOPES):
                    self.cell(sx+(4*j+t)*cw+gap*j,y,cw,rowheight,self.rho.get((name,scope,est,'erwam'),np.nan))
            self.text(984,k,value(ppl,5),11.6,INK,False,'center',78)
        y=179+rowheight*count
        self.line(34,y+6,W-34,y+6)
        self.text(34,y+27,'N counts the checkpoints sampled in each run. Fit rates cover all block projections and exclude the embedding and output tables.',11.3,MID)
        self.text(34,y+46,'A dash indicates fewer than five usable trained checkpoints or no variation. Checkpoints from the same run are dependent.',11.3,MID)
        self.text(34,y+65,'16,384 WikiText-2 targets per checkpoint. BOS marks a start token. Tokenizers differ, so compare perplexity within a run. MP is Slope-MP.',11.3,MID)
        self.c.showPage()

    def header(self,name,i,all_page):
        self.h=H
        c=self.c
        c.setPageSize((W,H))
        link=f'run-{i}-{int(all_page)}'
        c.bookmarkPage(link)
        title='All block projections · eight averages' if all_page else pretty(name)
        c.addOutlineEntry(title,link,level=int(all_page),closed=False)
        n,planned,low,high,best,ppl,_=self.meta[name]
        self.text(34,27,'WEIGHTWATCHER     /     LONG TRAINING RUNS',10,TEAL,True)
        label='02    AVERAGING METHODS' if all_page else '01    MATRIX GROUPS'
        self.text(W-34,27,f'RUN {i:02d}  /  {len(self.names):02d}         {label}',10,MID,True,'right')
        self.text(33,61,pretty(name),24,INK,True,'left',640)
        self.text(W-34,59,f'Lowest PPL  {value(ppl,5)}     ·     Step {best:,.0f}',13.3,INK,True,'right',320)
        self.text(34,84,f'WikiText-2 validation   /   {n} of {planned} planned checkpoints   /   Steps {low:,.0f} to {high:,.0f}   /   16,384 targets per checkpoint',12,MID)
        self.line(34,99,W-34,99)
        self.text(34,122,'All block projections by averaging method' if all_page else 'Frozen weights by effective rank',14.5,INK,True)
        for x,t,f,b in [(535,'Complete',True,False),(636,'Partial',False,False),(721,'Lowest PPL',True,True)]:
            self.point(x,118,MID,f,b,3.4)
            self.text(x+11,122,t,10.7,MID)
        c.saveState();c.setDash([2,2]);self.line(825,112,825,124,GOLD,1.15);c.restoreState()
        self.text(834,122,'α = 2 when in range',10.7,MID)

    def axis(self,name,est,scope,method,x,y,w,h,show_y):
        key=name,scope,est,method
        grp=self.groups.get(key)
        if grp is None:return
        good=grp[np.isfinite(grp.mean_alpha)]
        label,col=EST[est]
        self.text(x,y-10,label,11.8,col,True)
        self.text(x+w,y-10,'ρ  '+sign(self.rho.get(key,np.nan)),11.8,INK,True,'right')
        self.text(x+w*.54,y-10,self.coverage(name,est,scope,method)+' valid',9.5,MID,False,'center',61)
        fy,yt,ylog=self.meta[name][-1]
        for t,s in yt:
            Y=y+h*(1-t)
            self.line(x,Y,x+w,Y)
            if show_y:self.text(x-7,Y+3.5,s,10.4,MID,False,'right',39)
        if show_y:
            self.c.saveState()
            self.c.translate(23,H-y-h/2)
            self.c.rotate(90)
            self.c.setFillColor(HexColor(INK))
            self.c.setFont('reg',10.6)
            self.c.drawCentredString(0,0,'PPL  (log)' if ylog else 'Perplexity')
            self.c.restoreState()
        self.line(x,y+h,x+w,y+h,'#BDD0DB')
        if good.empty:
            self.text(x+w/2,y+h/2,'No valid fits',11,MID,False,'center')
            return
        fx,xt,xlog=scale(good.mean_alpha,4)
        for t,s in xt:self.text(x+w*t,y+h+14,s,10.1,MID,False,'center',42)
        if xlog:self.text(x+w/2,y+h+27,'log α axis',9.4,MID,False,'center')
        if 0<fx(2)<1:
            X=x+w*fx(2)
            self.c.saveState()
            self.c.setDash([2,2])
            self.line(X,y,X,y+h,GOLD,1.)
            self.c.restoreState()
        for r in good.sort_values('ppl',ascending=False).itertuples():
            self.point(x+w*fx(r.mean_alpha),y+h*(1-fy(r.ppl)),col,r.n_valid==r.n_total,
                       r.ppl==self.meta[name][5],3.75)

    def spread(self,name,i):
        self.header(name,i,False)
        for j,(scope,title) in enumerate(SCOPES.items()):
            x=75+248*j
            self.text(x,151,title,13.1,INK,True,'left',200)
            for k,est in enumerate(EST):
                self.axis(name,est,scope,'erwam',x,181+k*169,198,113,j==0)
        self.text(W/2,510,'Weighted mean α',12,INK,True,'center')
        self.line(34,525,W-34,525)
        self.text(34,550,'Spearman ρ by averaging method',14.4,INK,True)
        self.text(W-34,550,'Positive values pair lower α with lower perplexity. Color strength shows |ρ|.',11,MID,False,'right')
        self.text(37,595,'Average',11.6,MID,True)
        left=219
        cw=98
        for j,(scope,label) in enumerate(SCOPES.items()):
            x=left+j*(2*cw+7)
            self.text(x+cw,576,label,11.4,INK,True,'center')
            for l,(est,(s,col)) in enumerate(EST.items()):
                self.text(x+(l+.5)*cw,594,s,10.5,col,True,'center')
                for t,method in enumerate(METHODS):
                    self.cell(x+l*cw,602+t*25,cw,25,self.rho.get((name,scope,est,method),np.nan),11.6)
        for j,method in enumerate(METHODS):
            self.text(37,619+j*25,METHODS[method],11.2,INK,method=='erwam',fit=174)
        self.line(34,817,W-34,817)
        self.text(34,840,'We sort each group by decreasing effective rank of the Gram matrix, then transfer the 36 frozen Shakespeare weights by rank',11.4,MID)
        self.text(34,857,'percentile and renormalize over successful fits. We pool all key and query matrices before averaging in the combined group.',11.4,MID)
        self.text(34,881,'Valid fit percentages count projections. Open circles use partial fits. Missing means have no point. Axes adjust to each panel.',11.4,MID)
        self.text(34,903,'A dash marks fewer than five valid trained checkpoints or no variation. Training steps are dependent. Compare PPL within a run.',11.4,MID)
        self.c.showPage()
        self.header(name,i,True)
        for j,(method,title) in enumerate(METHODS.items()):
            x=75+248*(j%4)
            y=181+336*(j//4)
            self.text(x,y-30,title,13.1,INK,True,'left',200)
            for k,est in enumerate(EST):
                self.axis(name,est,'all',method,x,y+k*152,198,103,j%4==0)
        self.text(W/2,820,'Mean α across all attention and feed-forward projections',12,INK,True,'center')
        self.line(34,835,W-34,835)
        self.text(34,859,'Arithmetic, geometric and harmonic means give each valid matrix equal weight. Inverse KS weights by the reciprocal of the KS',11.4,MID)
        self.text(34,876,'distance. Tail fraction uses k/M, where k counts fitted tail modes and M is the smaller matrix dimension. Tail count uses k.',11.4,MID)
        self.text(34,893,'Effective rank uses exp(−Σ p log p), with p proportional to squared singular values. Frozen weights follow the previous page.',11.4,MID)
        self.text(34,910,'All methods exclude failed fits. The model average excludes embeddings and output heads.',11.4,MID)
        self.c.showPage()

    def render(self):
        self.overview()
        for i,name in enumerate(self.names,1):self.spread(name,i)
        self.c.save()


def main(dest):
    import fitz
    path=Path(dest)
    m=pd.read_csv(path/'means.csv')
    r=pd.read_csv(path/'correlations.csv')
    if m.empty:raise ValueError('No checkpoint means found')
    if m.duplicated(['model','revision','step','estimator','scope','method']).any():
        raise ValueError('Duplicate checkpoint estimates')
    plan=next((pd.read_csv(x) for x in [path/'plan.csv', Path(__file__).resolve().parent/'plan.csv'] if x.exists()),None)
    pdf=path/'Long_training_plots.pdf'
    png=path/'Long_training_summary.png'
    doc=Book(pdf,m,r,plan)
    doc.render()
    with fitz.open(pdf) as pages:
        assert len(pages)==1+2*len(doc.names)
        for p in pages:
            for b in p.get_text('words'):
                if min(b[:2])<0 or b[2]>p.rect.width or b[3]>p.rect.height:
                    raise ValueError(f'Overflow at page {p.number+1}, {b}')
        pages[0].get_pixmap(matrix=fitz.Matrix(2,2)).save(png)
    print(f'Wrote {pdf} and {png} for {len(doc.names)} runs.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results')
    main(parser.parse_args().results)
