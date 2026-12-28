"""Build the illustrated report after controls.py. Set INTER_DIR to a folder with static Inter TTFs, or use bundled DejaVu Sans."""
import os
from methods import *
u=pd.read_csv('tables/within.csv')
v=pd.read_csv('tables/across.csv')
z=pd.read_csv('tables/model_alpha.csv')
s=pd.read_csv('tables/methods_summary.csv')
F=z[z.step==release]
import io, textwrap
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter,MaxNLocator
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from matplotlib import font_manager as fm
from pathlib import Path
import fitz
from PIL import Image
outdir=Path('output');outdir.mkdir(exist_ok=True)
pdf=outdir/'OpenSci_130M_averages.pdf'
paths=Path(os.environ.get('INTER_DIR','/usr/share/fonts/truetype/artifacts/inter'))
for nm,name,wt in [('R','Inter_400Regular.ttf','normal'),('B','Inter_700Bold.ttf','bold')]:
    p=paths/name
    if not p.is_file():p=Path(fm.findfont(FontProperties(family='DejaVu Sans',weight=wt)))
    pm.registerFont(TTFont(nm,str(p)))
    fm.fontManager.addfont(str(p))
    font=FontProperties(fname=str(p)).get_name()
mpl.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9,'axes.unicode_minus':True})
ink='#122C3F';slate='#445D6D';faint='#D5E0E2';paper='#FDFCF8';teal='#00796B';blue='#215BA6';red='#B4471B';purple='#704699';ice='#EAF3F1';gold='#F9E8DA';gray='#EDF1F0'
cw=612;ch=816;L=37;R=575;PW=R-L
cv=Canvas(str(pdf),pagesize=(cw,ch),pageCompression=1)
cv.setTitle('Open-Sci 130M | Whole-model alpha averages')
cv.setAuthor('Calculated Content | WeightWatcher analysis')
def line(x,y,x1,y1,c=faint,w=.8):
 cv.setStrokeColor(HexColor(c));cv.setLineWidth(w);cv.line(x,ch-y,x1,ch-y1)
def rect(x,y,w,h,c):
 cv.setFillColor(HexColor(c));cv.rect(x,ch-y-h,w,h,fill=1,stroke=0)
def txt(x,y,s,size=11,c=ink,b=False,side='left',maxw=None):
 s=str(s);font='B' if b else 'R';width=pm.stringWidth(s,font,size)
 if maxw and width>maxw:
    size*=maxw/width
    width=maxw
 start=x-({'left':0,'right':1,'center':.5}[side])*width
 if start<10 or start+width>602:print('EDGE',page,s[:58])
 cv.setFillColor(HexColor(c));cv.setFont(font,size);cv.drawString(start,ch-y,s)
def para(y,s,size=11.2,x=L,w=PW,dy=None,c=slate,b=False,bound=None):
 dy=dy or 1.39*size
 lines=simpleSplit(s,'B' if b else 'R',size,w)
 for i,st in enumerate(lines):txt(x,y+i*dy,st,size,c,b)
 if bound and y+(len(lines)-1)*dy>bound:print('overflow',page,y,s[:37],len(lines),round(y+(len(lines)-1)*dy-bound))
 return y+len(lines)*dy
def head(num,section,title,sub):
 global page
 page=num;rect(0,0,cw,ch,paper)
 txt(L,34,'WEIGHTWATCHER    /    OPEN-SCI 130M',9.7,teal,True)
 txt(R,34,section.upper(),9.4,slate,True,'right')
 line(L,46,R,46)
 txt(L,82,title,27,ink,True,maxw=PW)
 para(106,sub,11.8,dy=16.3,bound=139)
def foot(s):
 line(L,765,R,765)
 txt(L,787,s,8.6,slate,maxw=493)
 txt(R,787,f'{page:02d} / 08',9,ink,True,'right')
 cv.showPage()
def section(y,s):txt(L,y,s,15,ink,True,maxw=PW)
def note(y,h,title,s):
 rect(L,y,PW,h,ice);rect(L,y,3,h,teal)
 txt(L+13,y+20,title,11.7,teal,True,maxw=PW-26)
 para(y+39,s,10.6,L+13,PW-26,14.6,ink,bound=y+h-7)
def table(y,widths,headers,rows,rh=24,sz=10,cols={},high=(),align=1):
 assert sum(widths)==PW
 rect(L,y,PW,rh,ink)
 for i,row in enumerate([headers]+rows):
    top=y+i*rh
    if i>0:
        if i-1 in high:rect(L,top,PW,rh,ice)
        elif i%2==0:rect(L,top,PW,rh,gray)
    x=L
    for j,(w,lab) in enumerate(zip(widths,row)):
        pos=x+6 if j<align else x+w-6
        txt(pos,top+.5*rh+.345*sz,lab,sz if i else sz-.5,'#FFFFFF' if not i else cols.get(j,ink),i==0 or j==0 or j in cols,'left' if j<align else 'right',maxw=w-12)
        x+=w
 line(L,y+(len(rows)+1)*rh,R,y+(len(rows)+1)*rh)
def fignew(w,h):
 return plt.figure(figsize=(w/72,h/72),dpi=130,facecolor=paper)
def render(fig,x,y,w,h):
 mem=io.BytesIO();fig.savefig(mem,dpi=260,facecolor=paper,format='png');mem.seek(0)
 cv.drawImage(ImageReader(mem),x,ch-y-h,width=w,height=h,mask='auto')
 plt.close(fig)
def axstyle(ax):
 ax.set_facecolor(paper);ax.set_axisbelow(True);ax.spines[:].set_visible(False)
 ax.grid(axis='y',color=faint,linewidth=.65);ax.tick_params(length=0,pad=4,labelsize=8.7,colors=slate)
 ax.xaxis.label.set_color(slate);ax.yaxis.label.set_color(slate)
stat=s.set_index(['estimator','method'])
ds=F[(F.method=='pooled')&(F.estimator==A)].sort_values('ppl').dataset.tolist()
def rfmt(x):return f'{x:+.3f}'.replace('-','−')
def afmt(x):return f'{x:.3f}'
short={'arithmetic':'Arithmetic','geometric':'Geometric','harmonic':'Harmonic','shifted':'Shifted harmonic','gram':'Gram effective rank','stable':'Stable rank','tail':'k  ·  Arithmetic','sqrt_k':'√k  ·  Arithmetic','sqrt_ratio':'√(k/N)  ·  Arithmetic','confidence':'k/N  ·  Arithmetic','conf_geo':'k/N  ·  Geometric','conf_harm':'k/N  ·  Harmonic','conf_shift':'k/N  ·  Shifted harmonic','pooled':'k  ·  Shifted harmonic','conf_D':'(k/N)(1 − D)  ·  Arithmetic','spectral':'Spectral norm squared','median':'Median','inv_se':'1/σ  ·  Arithmetic','inv_var':'1/σ²  ·  Arithmetic'}
selection=['arithmetic','gram','geometric','harmonic','shifted','tail','confidence','conf_geo','conf_harm','conf_shift','pooled']
def val(e,m,field):
 return stat.loc[(e,m),field]
def val2(m,field,fmt=rfmt):
 return [fmt(val(e,m,field)) if (e,m) in stat.index else '—' for e in (A,B)]
def rho(e,m,window='post_first',test='available'):
 return u[(u.estimator==e)&(u.method==m)&(u.window==window)&(u.test==test)].set_index('dataset').rho
head(1,'Model averages','Which average tracks perplexity?',
     'In all eight runs, lower perplexity went with lower tail-weighted shifted harmonic α. The ordinary arithmetic mean went the other way in all eight.')
section(161,'Whole-model α and its correlation with test perplexity')
para(181,'Final α is the mean of eight release values. Training ρ is the median of eight within-run Spearman correlations. Positive ρ means lower α accompanies lower perplexity.',10.8,bound=205)
rows=[[short[m]]+val2(m,'release_avg',afmt)+val2(m,'post_first_median') for m in selection]
table(216,[198,88,78,94,80],['Matrix average','Final α · MP','Final α · MLE','Training ρ · MP','ρ · MLE'],rows,24.3,10.45,{3:teal,4:blue},high=[9,10])
para(524,'MP denotes Slope-MP. Each checkpoint has 155 native matrices, including the tied token weights once. Each estimator uses its successful fits. The first save in each run is omitted from ρ.',10.5,bound=554)
note(565,81,'The final releases tell a different story.',
     'For the k-weighted shifted harmonic mean, the correlation across the eight releases was −0.071 with Slope-MP and −0.381 with MLE. CommonCorpus had the lowest Slope-MP α and the highest test perplexity.')
section(679,'Two ways to weight the fitted tail')
para(701,'k counts fitted tail modes. The confidence weight k/N divides by the larger matrix dimension N. The shifted harmonic mean averages 1/(α − 1) with those weights, takes the reciprocal, then adds 1. Page 8 checks how missing fits and attention matrices affect the result.',10.8,bound=751)
foot('WeightWatcher 0.9.5    /    284 checkpoints    /    WikiText-2 test, 16,384 identical targets per checkpoint')
head(2,'Final releases','The eight final checkpoints',
     'Each row uses the released weights at step 72,661. The rows follow test perplexity from low to high. Every α column uses the same successful matrix fits within a row.')
for i,e in enumerate([A,B]):
 top=162+291*i
 section(top,e+'    /    Whole-model α')
 a=F[F.estimator==e].pivot(index=['dataset','ppl','valid'],columns='method',values='alpha').reset_index().sort_values('ppl')
 rows=[[j.dataset,f'{j.ppl:.2f}',f'{j.valid}/155']+[afmt(j[k]) for k in ['arithmetic','geometric','confidence','conf_geo','conf_shift','pooled']] for _,j in a.iterrows()]
 table(top+14,[108,45,56,50,48,59,55,61,56],['Dataset','PPL','Fits','Arith.','Geo.','k/N · A','k/N · G','k/N · S','k · S'],rows,25.2,9.45,{7:blue,8:teal})
para(714,'A = arithmetic, G = geometric, S = shifted harmonic. The first two α columns give each matrix equal weight. The remaining columns weight by the confidence weight k/N or the fitted tail count k.',10.4,bound=752)
foot('The final release is evaluated separately from the numbered training checkpoints. Lower PPL is better.')
def grid(fig,i,title,right,color=teal):
 col=i%2;row=i//2
 xx=.077+.493*col;yy=.805-.239*row;ww=.401;hh=.142
 ax=fig.add_axes([xx,yy,ww,hh]);axstyle(ax)
 fig.text(xx-.041,yy+hh+.022,title,color=ink,weight='bold',fontsize=10.25)
 fig.text(xx+ww,yy+hh+.022,right,ha='right',color=color,weight='bold',fontsize=9.7)
 ax.yaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3,steps=[1,1.5,2,2.5,3,4,5,6,8,10]))
 ax.xaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3,steps=[1,1.5,2,2.5,3,4,5,6,8,10]))
 return ax
for i,e in enumerate([A,B]):
 head(3+i,e+'   /   Training',e+'   |   Model α vs. perplexity',
      'One point per training checkpoint, with the first available save omitted. The horizontal axis is the k-weighted shifted harmonic mean of α. Each panel has its own scale.')
 for left,col,lab in [(L,slate,'4k–26k'),(L+115,blue,'28k–58k'),(L+236,red,'60k–72k')]:
    cv.setFillColor(HexColor(col))
    if col==slate:cv.circle(left+4.5,ch-147,4.4,fill=1,stroke=0)
    elif col==blue:rect(left,143,9,9,col)
    else:
        cv.saveState();cv.translate(left+4.5,ch-147.5);cv.rotate(45);cv.rect(-3.8,-3.8,7.6,7.6,fill=1,stroke=0);cv.restoreState()
    txt(left+15,151,lab,10.25,col,True)
 txt(R,151,'Median ρ   '+rfmt(val(e,'pooled','post_first_median')),11,teal,True,'right')
 fig=fignew(PW,536)
 for idx,d in enumerate(ds):
    a=z[(z.estimator==e)&(z.dataset==d)&(z.method=='pooled')&z.shown].sort_values('step')
    ax=grid(fig,idx,d,'ρ  '+rfmt(rho(e,'pooled')[d]))
    for mi,ma,color,mark in [(4000,26000,slate,'o'),(28000,58000,blue,'s'),(60000,72000,red,'D')]:
        b=a[a.step.between(mi,ma)]
        ax.scatter(b.alpha,b.ppl,c=color,marker=mark,s=17 if mark!='D' else 23,lw=.45,edgecolors=paper,alpha=.87)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.margins(x=.085,y=.12)
 fig.text(.006,.51,'WikiText-2 test perplexity',rotation=90,color=slate,fontsize=10,ha='center',va='center')
 fig.text(.51,.002,'Whole-model α',color=ink,fontsize=11,ha='center',va='bottom',weight='bold')
 render(fig,L,171,PW,536)
 para(731,'CommonCorpus has 23 eligible checkpoints starting at 28k. The other seven runs have 35 each starting at 4k. The eight separate releases are shown on page 2.',10.4,bound=752)
 foot('The labels give Spearman ρ across numbered checkpoints within each training run. No smoothing or interpolation.')
for i,e in enumerate([A,B]):
 head(5+i,e+'   /   Time series',e+'   |   How the averages move',
      'Thin lines show the eight datasets. The thick line shows their mean at each shared step. k counts fitted tail modes and N is the larger matrix dimension.')
 rect(L,143,9,9,teal);txt(L+15,151,'Eight-run mean',10.2,teal,True)
 rect(L+146,143,9,9,gold);txt(L+161,151,'Cooldown saves',10.2,red,True)
 txt(R,151,'ρ over these 23 steps',10.1,slate,True,'right')
 fig=fignew(PW,536)
 for idx,m in enumerate(['arithmetic','gram','geometric','confidence','conf_geo','conf_harm','conf_shift','pooled']):
    a=z[(z.estimator==e)&(z.step.between(28000,72000))&(z.method==m)].pivot(index='step',columns='dataset',values='alpha')
    rr=val(e,m,'shared_median')
    ax=grid(fig,idx,short[m],'ρ  '+rfmt(rr),teal if rr>0 else red)
    ax.axvspan(59,72.5,fc=gold,zorder=-2)
    ax.plot(a.index/1000,a.values,color='#97aabb',lw=.79,alpha=.78)
    ax.plot(a.index/1000,a.mean(axis=1),color=teal,lw=1.9)
    ax.set_xlim(27.5,72.5);ax.set_xticks([28,40,50,60,72])
    ax.margins(y=.1)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 fig.text(.006,.51,'Whole-model α',rotation=90,color=slate,fontsize=10,ha='center',va='center')
 fig.text(.51,.002,'Training step (thousands)',color=ink,fontsize=11,ha='center',va='bottom',weight='bold')
 render(fig,L,171,PW,536)
 para(730,'Each panel uses its own α scale. Correlations are the median of the eight within-run estimates over the shared steps. Pages 1 and 7 also include earlier steps when available.',10.4,bound=752)
 foot('Positive ρ means lower α accompanies lower WikiText-2 test perplexity. Each checkpoint includes 155 matrices.')
head(7,'All methods','Training and release correlations',
     'For each estimator, α is the mean across final releases, “Train” is the median within-run ρ, and “Final” is ρ across the eight releases. These are exploratory comparisons on the same data.')
order=['arithmetic','geometric','harmonic','shifted','median','gram','stable','spectral','sqrt_k','tail','pooled','sqrt_ratio','confidence','conf_geo','conf_harm','conf_shift','conf_D','inv_se','inv_var']
rows=[]
for m in order:
 row=[short[m]]
 for e in [A,B]:
    row+=[afmt(val(e,m,'release_avg')),rfmt(val(e,m,'post_first_median')),rfmt(val(e,m,'available_release'))] if (e,m) in stat.index else ['—']*3
 rows.append(row)
txt(L+265,156,'Slope-MP',11.2,teal,True,'center');txt(L+447,156,'MLE',11.2,blue,True,'center')
table(166,[178,60,60,60,60,60,60],['Mean or weight','α','Train','Final','α','Train','Final'],rows,22.2,9.7,{2:teal,5:blue},high=[10,15])
section(644,'What the weights measure')
para(667,'Rows naming only a weight use an arithmetic mean. Gram effective rank is exp(−Σ p log p), with p proportional to squared singular values. Stable rank divides their sum by the largest squared singular value. D is the fit distance. The (1 − D) multiplier is heuristic.',10.4,bound=709)
para(724,'Only MLE supplies σ = (α − 1)/√k. Inverse variance emphasizes small fitted standard errors. The k/N confidence weight describes tail support and has no standard error interpretation.',10.4,bound=751)
foot('The 17 common means and two MLE precision weights use no perplexity-fitted coefficients.')
head(8,'Sensitivity checks','What drives the correlation?',
     'The table uses the shifted harmonic mean weighted by tail count k. Each row gives the median Spearman correlation across runs and the number of runs with positive correlation.')
checks=[('All eligible checkpoints','post_first','available'),('Exclude keys','post_first','no_K'),('Exclude queries','post_first','no_Q'),('Exclude both K and Q','post_first','no_KQ'),('Exclude tied token weights','post_first','no_vocab'),('Fixed matrices throughout each run','post_first','post_fixed'),('Shared steps, 28k–72k','shared','available'),('Fixed matrices at shared steps','shared','shared_fixed'),('Before cooldown, 28k–58k','stable','available'),('Cooldown saves, 60k–72k','cooldown','available')]
rows=[]
for lab,win,test in checks:
 row=[lab]
 for e in (A,B):
    rs=rho(e,'pooled',win,test);row.extend([rfmt(rs.median()),f'{(rs>0).sum()}/8'])
 rows.append(row)
table(150,[234,82,71,76,75],['Matrices or time window','Slope-MP ρ','Positive','MLE ρ','Positive'],rows,22.9,10,{1:teal,3:blue},high=[0,5,7])
section(434,'The queries carry more of the association')
para(454,'Removing queries weakens the correlation for both estimators. Removing keys strengthens it. Together, K and Q contribute 71% of the Slope-MP reciprocal sum at release and 49% for MLE. No single matrix contributes more than 4.7% for either estimator.',10.6,bound=501)
para(511,'Deleting one matrix at a time leaves the full-run correlation positive in all 1,240 checks per estimator. These are sensitivity checks on eight runs, so they are statistically dependent.',10.6,bound=541)
section(566,'Which matrices have usable fits?')
para(587,'MLE fits all 44,020 matrices. Slope-MP fits 40,992, with 3,028 failed fits. Only three failures are K or Q. The primary means retain all successful fits, including estimates near 6.5. The fixed comparisons use the same matrices for both estimators wherever Slope-MP succeeded throughout that window.',10.6,bound=641)
note(655,94,'The late drop survives a direct check.',
     'Between 58k and 72k, the average Slope-MP α fell from 2.713 to 2.545. Changes in fitted exponents accounted for −0.120, changing tail weights for −0.053 and changing matrix coverage for +0.005. This arithmetic breakdown averages the two possible orders of changing weights and exponents.')
foot('The full-run fixed comparison retains 75–94 matrices per dataset. The matched subset differs across datasets.')
cv.save()
doc=fitz.open(pdf)
for i,p in enumerate(doc):
    if i in (2,4):
        pix=p.get_pixmap(matrix=fitz.Matrix(3,3))
        name='alpha_vs_PPL' if i==2 else 'averages_by_step'
        Image.frombytes('RGB',(pix.width,pix.height),pix.samples).save(outdir/('OpenSci_130M_'+name+'.jpg'),quality=95,subsampling=0)
    if os.environ.get('PREVIEW'):p.get_pixmap().save(outdir/f'check{i+1}.png')
wide=z.pivot(index=['dataset','step','tag','ppl','estimator','valid','expected','shown'],columns='method',values='alpha').reset_index()
assert len(wide)==568
names=dict(pooled='k_shifted_harmonic',shifted='shifted_harmonic',confidence='k_over_N_arithmetic',conf_geo='k_over_N_geometric',conf_harm='k_over_N_harmonic',conf_shift='k_over_N_shifted_harmonic',gram='gram_effective_rank',conf_D='k_over_N_times_1_minus_D',tail='k_arithmetic',sqrt_ratio='sqrt_k_over_N',stable='stable_rank',spectral='spectral_norm_squared',shown='training_analysis',valid='successful_fits')
wide.rename(columns=names).to_csv(outdir/'OpenSci_130M_model_alpha.csv',index=False)
