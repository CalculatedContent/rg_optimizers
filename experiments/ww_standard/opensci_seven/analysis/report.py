"""Build the illustrated report after diagnostics.py. Set INTER_DIR to a folder with static Inter TTFs, or use bundled DejaVu Sans."""
from diagnostics import *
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
pdf=outdir/'OpenSci_130M_training_analysis.pdf'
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
cv.setTitle('Open-Sci 130M | Query spectra, cooling and perplexity across eight datasets')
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
def plotrow(ax,vals,co,ylim,ticks,fmt=None,mark=False):
 axstyle(ax)
 ax.set_xlim(27.4,72.6);ax.set_xticks([28,38,48,58,66,72],['28k','38k','48k','58k','66k','72k'])
 ax.axvspan(58.129,72.5,color=gold,zorder=0)
 ax.set_ylim(*ylim);ax.set_yticks(ticks)
 if fmt:ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
 if mark:ax.axhline(2,c=ink,ls=(0,(4,4)),lw=1)
 p=vals.loc[steps];ts=p.index/1e3
 ax.plot(ts,p.values,lw=1.0,c=co,alpha=.37)
 ax.plot(ts,p.mean(axis=1),lw=2.15,c=co)
 ax.scatter([72],[p.mean(axis=1).iloc[-1]],s=22,c=co,edgecolors='white',linewidths=.6,zorder=8)
 ax.set_xlabel('Training step',labelpad=5)
def duo(y,a,b,mode=1,h=174):
 f=fignew(PW,h)
 for i,(title,v,c,lim,ticks,fmt,mark) in enumerate([a,b]):
    xx=.072+i*.497
    ax=f.add_axes([xx,.204,.414,.635])
    plotrow(ax,v,c,lim,ticks,fmt,mark)
    f.text(xx,.92,title,fontsize=10.5,weight='bold',color=c)
 render(f,L,y,PW,h)
q=array();k=array('K');gr=array(col='rank_mean')
head(1,'Results  /  284 checkpoints','Eight datasets, one late shift','Across all eight Open-Sci runs, average query α fell toward 2 late in training. At the final release, nearly identical query averages accompanied very different test scores.')
duo(145,('Query α   /   Slope-MP',q,red,(1.955,2.237),[2,2.05,2.1,2.15,2.2],'%.2f',True),('WikiText-2 test perplexity',ppl,teal,(33,85),[40,50,60,70,80],None,False),h=182)
para(340,'Thin lines show the eight runs. Thick lines show their arithmetic average at each step. Shading marks the scheduled learning-rate cooldown. The dashed line marks α = 2.',9.6,bound=360)
section(393,'Final releases ranked by test perplexity')
rows=[]
for d,v in S.iterrows():
 rows.append([d,str(int(v.releases)),f'{v.release_ppl:.2f}',f'{v.slope_Q_release:.3f}',f'{v.slope_K_release:.3f}',f'{v.mle_Q_release:.3f}',f'{v.mle_K_release:.3f}'])
table(408,[137,51,60,78,78,67,67],['Training set','Saves','PPL','Slope Q','Slope K','MLE Q','MLE K'],rows,rh=23,sz=10.2,cols={2:teal,3:red,4:blue})
para(634,'The final release gave the lowest measured perplexity in each run. Each K or Q value is a Gram effective-rank-weighted mean of 22 layer exponents. All 352 final K and Q matrices had valid fits under both estimators.',10.3,bound=670)
note(682,69,'What repeats across datasets','Slope-MP query means end between 1.983 and 2.059. Across releases, their rank correlation with perplexity is only +0.12. MLE query means end between 2.405 and 2.761.')
foot('WeightWatcher 0.9.5    /    WikiText-2 raw test    /    64 windows × 256 targets    /    Lower perplexity is better')
head(2,'Trajectories  /  Slope-MP','When the runs begin to diverge','By step 28,000 the eight perplexities already had the same rank order as at release. A second drop in query α came much later. Some runs exchanged places in between.')
cols=[('Test PPL',ppl,teal),('Query α',q,red),('Key α',k,blue),('Q effective rank',gr,purple)]
fig=fignew(PW,482)
for ci,(title,series,col) in enumerate(cols):
    left=.205+.199*ci
    v=series.loc[4000:72000].copy();v.loc[24000,'CommonCorpus']=np.nan
    v=v.loc[v.index<=72000]
    lo=float(v.min().min());hi=float(v.max().max())
    if title=='Query α':lo=min(lo,1.98)
    fmt='.2f' if ci in [1,2] else '.0f'
    fig.text(left+.087,.972,title,ha='center',weight='bold',color=col,fontsize=10.2)
    fig.text(left+.087,.942,f'{lo:{fmt}} to {hi:{fmt}}',ha='center',color=slate,fontsize=8.4)
    for j,d in enumerate(datasets):
        y=.825-.103*j
        if ci==0:
            fig.text(.002,y+.024,d,fontsize=9.4,color=ink,weight='bold')
            fig.add_artist(plt.Line2D([0,1],[y-.016,y-.016],lw=.75,c=faint))
        ax=fig.add_axes([left,y,.174,.070]);ax.axis('off');ax.set_xlim(3,73)
        ax.set_ylim(lo-(hi-lo)*.04,hi+(hi-lo)*.04)
        ax.axvspan(58.129,72.5,color=gold);ax.axvline(25,c=faint,lw=.7)
        if ci==1:ax.axhline(2,c=slate,ls=(0,(2,3)),lw=.75)
        ax.plot(v.index/1000,v[d].values,lw=1.35,color=col)
        ax.scatter([72],[v[d].iloc[-1]],s=10,c=col,clip_on=False)
    for val in [4,25,58,72]:
        fig.text(left+(val-3)/70*.174,.064,str(val)+'k',ha='center',fontsize=7.8,color=slate)
fig.text(.58,.017,'Training step   /   Gray line at warmup end, shading during cooldown',ha='center',fontsize=9.6,color=slate)
render(fig,L,138,PW,482)
para(642,'All rows use the same axes within each column. The first numbered checkpoint and separate release are excluded. CommonCorpus begins at 28k because 24k was its first save and 26k lacked weights. The dashed line marks α = 2.',10.2,bound=682)
note(690,63,'The early and late changes differ','From 4k to 24k, Q α fell in all seven available runs while Q effective rank rose in all seven. After 58k, both measures fell in every run.')
foot('Training curves use numbered saves only. The publisher’s conversion paths identify the separate release as step 72,661.')
head(3,'Learning rate  /  matched windows','The relationship changes at cooldown','The published 300B-token schedule begins cooling at step 58,129. The shaded period follows that recipe. We did not independently measure each run’s learning rate. [1, 2]')
duo(143,('Query Gram effective rank',gr,purple,(152,179),[155,160,165,170,175],None,False),('Key Gram effective rank',array('K',col='rank_mean'),blue,(187,212),[190,195,200,205,210],None,False),h=158)
para(316,'Thin lines are individual runs. Thick lines are equal-run means. Effective rank measures how widely spectral energy is distributed. A uniform rescaling leaves this measure unchanged.',9.5,bound=343)
section(369,'Within each run, does lower query α accompany lower PPL?')
wf=W[W.estimator.eq(A)&W.scope.eq('Q')]
rows=[]
for d in datasets:
 t=wf[wf.dataset==d].set_index('period')
 late=t.loc['late14']
 rows.append([d]+[f'{t.loc[a,"rho"]:+.2f}' for a in ('flat','cool','common')]+[f'{late.change:+.3f}',f'{late.ppl_percent:+.1f}%'])
table(384,[135,80,80,79,82,82],['Training set','ρ stable','ρ cooling','ρ common','Δ Q α','Δ PPL'],rows,rh=21.2,sz=10.1,cols={2:red,5:teal})
para(594,'Spearman ρ uses 16 stable saves (28k to 58k) or seven cooling saves (60k to 72k). The common interval has 23 saves from 28k to 72k. Changes use 58k to 72k. Each series contains successive, dependent observations.',9.6,bound=629)
section(656,'An equal-length comparison')
para(677,'From 44k to 58k, mean query α rose 0.008 and average PPL fell 2.4%. From 58k to 72k, α fell 0.122 and average PPL fell 14.4%. These are averages of each run’s changes. Mean query effective rank fell at every step in every run during the second window. Across individual layers, it fell in 174 of 176 queries, up from 86 of 176 in the first window.',11.2,bound=742)
foot('Median Q–PPL rank correlation was −0.23 on the plateau and +0.96 during cooldown. The timing comes from the recipe.')
head(4,'Layer analysis  /  Slope-MP','A mean near 2 hides a split by depth','At release, the 176 query matrices split evenly around α = 2. In all eight runs the first 11 blocks averaged above 2 and the last 11 averaged below it.')
section(160,'Final query α by transformer block')
fig=fignew(PW,206);ax=fig.add_axes([.075,.20,.9,.75]);axstyle(ax)
p=profiles();idx=np.arange(22)
ax.axvspan(10.5,21.6,color=ice);ax.axhline(2,ls=(0,(4,3)),color=ink,lw=1.25)
for j,d in enumerate(datasets):
    ax.scatter(idx+(j-3.5)*.054,p[d],s=14,color=red,alpha=.40,ec='none',zorder=3)
ax.plot(idx,p.mean(axis=1),color=red,marker='o',ms=4.8,lw=1.75,mec=paper,mew=.5,zorder=5)
ax.set_xlim(-.6,21.6);ax.set_xticks(list(range(22)));ax.set_ylim(1.54,2.72);ax.set_yticks([1.6,1.8,2,2.2,2.4,2.6]);ax.set_xlabel('Transformer block',labelpad=6)
render(fig,L,174,PW,206)
para(389,'Each small dot is one run. The line is the arithmetic mean at each block. Averaging with Gram weights within each half, then averaging runs equally, gives 2.140 for blocks 0–10 and 1.905 for blocks 11–21.',10.1,bound=415)
section(450,'What happened to each query during cooldown?')
fig=fignew(262,215);ax=fig.add_axes([.18,.19,.78,.77]);axstyle(ax)
z=profiles(58000).values.flatten();y=profiles(72000).values.flatten()
ax.set_xlim(1.55,2.82);ax.set_ylim(1.55,2.82);ax.set_aspect('equal',adjustable='box')
ax.plot([1.55,2.82],[1.55,2.82],c=slate,lw=1.1);ax.axvline(2,color=ink,ls='--',lw=.8);ax.axhline(2,color=ink,ls='--',lw=.8)
for mask,color in [(z<2,purple),(z>=2,red)]:
    ax.scatter(z[mask],y[mask],s=15,c=color,alpha=.74,ec='none',zorder=4)
ax.set_xlabel('Query α at 58k',labelpad=5);ax.set_ylabel('Query α at 72k',labelpad=4);ax.set_xticks([1.6,2,2.4,2.8]);ax.set_yticks([1.6,2,2.4,2.8]);ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'));ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
render(fig,L-6,466,262,215)
txt(311,497,'171 of 176 moved lower',14,red,True)
para(518,'Each point pairs the same matrix at two saves. Points below the diagonal have a lower exponent at 72k.',10.8,311,252,15,bound=560)
txt(311,591,'All 45 already below 2 fell further',12.5,purple,True,maxw=260)
para(612,'The purple group fell from 1.918 to 1.754 on average. Another 41 matrices crossed from above 2 to below it.',10.8,311,252,15,bound=665)
note(684,67,'The distribution widened as its center moved','The unweighted mean fell from 2.131 to 2.002 between 58k and 72k, while the standard deviation rose from 0.177 to 0.204. At release, only 58 of 176 fell between 1.9 and 2.1.')
foot('Both panels show measured α values. Dashed lines mark α = 2. Shading identifies blocks 11–21 in the upper panel.')
head(5,'Across runs  /  final releases','Can α rank the eight releases?','Query α ranks the releases poorly. Key α shows a stronger relationship among the seven reference datasets. CommonCorpus, the multilingual comparison, changes that result substantially.')
fig=fignew(PW,240)
for ci,(v,c,s,xlim,ticks) in enumerate([(q,red,'Query α',(1.969,2.073),[1.98,2,2.02,2.04,2.06]),(k,blue,'Key α',(2.274,2.428),[2.29,2.32,2.35,2.38,2.41])]):
    ax=fig.add_axes([.086+.486*ci,.18,.406,.695]);axstyle(ax)
    ax.set_xlim(*xlim);ax.set_ylim(33.7,67);ax.set_yticks([35,40,45,50,55,60,65]);ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    if ci==0:ax.set_ylabel('WikiText-2 perplexity',labelpad=4)
    ax.set_xlabel('Weighted '+s,labelpad=6)
    fig.text(.286+.486*ci,.94,s+'    /    ρ = '+f'{rho(v.loc[72661],ppl.loc[72661]):+.2f}',fontsize=11,ha='center',weight='bold',color=c)
    for j,d in enumerate(datasets):
        xx=v.loc[72661,d];yy=ppl.loc[72661,d];co=purple if j==7 else c
        ax.scatter([xx],[yy],s=37,fc=co,ec=paper,lw=.8,zorder=5)
        dx,dy=6,0
        if ci==0:
            dx,dy=[(-11,-4),(6,-2),(6,0),(-12,-1),(-12,3),(6,-2),(6,3),(6,0)][j]
        else:
            dx,dy=[(6,-4),(-12,-4),(-12,2),(6,-3),(6,4),(6,1),(-12,3),(6,0)][j]
        ax.annotate(str(j+1),(xx,yy),xytext=(dx,dy),textcoords='offset points',va='center',fontsize=9.8,weight='bold',color=co)
render(fig,L,144,PW,240)
for j,d in enumerate(datasets):
    x=L+(j%4)*136
    txt(x,401+(j//4)*19,str(j+1),10.4,purple if j==7 else teal,True)
    txt(x+14,401+(j//4)*19,d,10,purple if j==7 else ink,False,maxw=119)
section(460,'How sensitive is the ranking to the comparison group?')
table(475,[214,48,69,69,69,69],['Subset','Runs','Slope Q','Slope K','MLE Q','MLE K'],[
 ['All pretraining runs','8','+0.12','+0.26','−0.02','−0.57'],
 ['Excluding CommonCorpus','7','+0.50','+0.89','−0.11','−0.50'],
 ['Same subset at reported LR 0.004','5','+0.90','+0.90','0.00','−0.50']],rh=24,sz=10.4,cols={2:red,3:blue})
para(592,'Entries are Spearman correlations with final PPL. Removing any single run other than CommonCorpus gives a key correlation of +0.14 to +0.25. Among the seven, the median key correlation across 23 matched steps is +0.68. The five-run comparison also excludes C4 and DCLM, whose selected configurations indicate 0.006.',10.7,bound=655)
note(676,75,'A lead to test on a fresh ladder','CommonCorpus has the lowest key α and the highest perplexity. Keep it in the primary comparison. The seven-run pattern is exploratory, and MLE reverses its direction.')
foot('Points are the final releases at the reported conversion step 72,661. Each uses the same held-out text and tokenizer.')
head(6,'Estimators  /  same matrices','What makes an exponent jump?','In HPLT 2.0, the query in block 18 briefly reached MLE α = 4.19. The lower cutoff jumped at that same checkpoint. Slope-MP, effective rank and loss tell a steadier story.')
g=X[(X.dataset=='HPLT 2.0')&(X.role=='Q')&(X.block==18)&X.t.between(58000,72000)]
fig=fignew(PW,191)
for j,(lab,var) in enumerate([('Query α','alpha'),('Lower cutoff or onset','xmin')]):
    ax=fig.add_axes([.071+.495*j,.20,.414,.627]);axstyle(ax)
    for est,col in [(B,blue),(A,red)]:
        ge=g[g.estimator==est].sort_values('t')
        ax.plot(ge.t/1000,ge[var],'-o',lw=1.8,ms=4,mec=paper,mew=.45,c=col)
    ax.set_xticks([58,62,64,66,70,72],['58k','62k','64k','66k','70k','72k']);ax.set_xlabel('Training step',labelpad=5)
    ax.set_ylim(*((1.7,4.6) if j==0 else (0,120)))
    ax.axvline(64,ls=(0,(2,3)),c=slate,lw=.75,zorder=0)
    fig.text(.071+.495*j,.91,lab,weight='bold',fontsize=10.7,color=ink)
render(fig,L,138,PW,191)
txt(L,344,'●  MLE',10.8,blue,True);txt(101,344,'●  Slope-MP',10.8,red,True);txt(201,344,'Vertical line marks step 64,000.',10,slate)
rows=[]
for t in (62000,64000,66000):
 u=g[g.t==t].set_index('estimator')
 rows.append([f'{t:,}',f'{u.loc[B,"alpha"]:.3f}',f'{u.loc[A,"alpha"]:.3f}',f'{u.loc[B,"xmin"]:.2f}',f'{u.loc[A,"xmin"]:.2f}',f'{u.loc[A,"gram_effective_rank"]:.1f}',f'{u.loc[A,"test_ppl"]:.2f}'])
table(365,[70,68,82,84,89,82,63],['Step','MLE α','Slope α','MLE cutoff','Slope onset','Gram rank','PPL'],rows,rh=23,sz=10.1,cols={1:blue,2:red},high=[1])
section(490,'The same pattern recurs across checkpoints')
para(512,'Over the 23 common saves, 56 of 3,872 adjacent MLE query comparisons jumped by more than one α unit. In 55 cases the ratio of the lower cutoff to the largest eigenvalue changed by more than a factor of two. Slope-MP showed zero such jumps in 3,870 valid comparisons.',11,bound=566)
para(592,'MLE placed its lower cutoff above the Slope-MP onset for all 176 final queries. MLE gave the larger α in 175. The rank correlation between the log cutoff ratio and the α gap was +0.93. MLE selects a tail to fit, while Slope-MP fits a bulk and a tail together. Their lower boundaries have different meanings. [5]',11,bound=655)
note(674,77,'A test for cutoff sensitivity','Hold the spectral interval fixed and refit the tail at 62k, 64k and 66k. If the spike largely disappears, the cutoff choice explains the jump. Greater smoothness alone cannot establish accuracy.')
foot('HPLT 2.0    /    zero-based block 18    /    The late-window median Q–PPL correlation is +0.09 for MLE and +0.96 for Slope-MP.')
head(7,'Whole model  /  coverage','Queries carry 8% of the model average','Across each run’s available numbered checkpoints after the first, whole-model α correlated negatively with test PPL in all eight runs under both estimators.')
section(156,'Which matrices determine the all-weight mean?')
diag=pd.read_csv(out/'role_summary.csv').set_index('role')
rows=[]
for j,r in enumerate(roles[:8]):
 u=diag.loc[r]
 rows.append([['Query','Key','Value','Output','MLP gate','MLP up','MLP down','Tied embedding'][j],f'{u.mean_release_alpha:.3f}',f'{u.mean_weight_percent:.1f}%',f'{u.effective_rank_pct:+.2f}%',f'{int(u.valid)}/{int(u.expected)}',str(int(u.at_upper_bound)),str(int(u.traps))])
table(174,[115,59,68,84,81,66,65],['Matrix','α','Weight','Δ rank','Fits','At cap','Traps'],rows,rh=22.6,sz=10.3,cols={1:red,2:blue})
para(398,'Slope-MP at release. Weight is the mean share of the effective-rank-weighted model average. Δ rank is the average percentage change in each run’s mean Gram effective rank from 58k to 72k. Fits and trap counts sum over eight releases. The Slope-MP upper bound is 6.5. [5]',9.7,bound=436)
section(466,'A change in what gets averaged')
para(488,'The three MLP projections carry 56.2% of the final weight. Their mean exponents range from 4.13 to 5.64. Omitting the tied vocabulary matrix changes each release mean by less than 0.005.',11,bound=533)
para(554,'Of 44,020 matrices, MLE returned 44,020 valid fits and Slope-MP returned 40,992. Only three missing fits were keys or queries. At release, 85 Slope-MP fits were missing, all outside K and Q. Another 76 estimates reached the numerical upper bound within 0.00001.',11,bound=612)
para(628,'On SlimPajama, the all-weight Slope-MP correlation across the common steps changes from −0.46 to +0.52 if we keep only the 89 matrices that fit at every step. Query correlations stay positive in every run under this check.',11,bound=673)
note(684,67,'Traps concentrate in the feed-forward layers','Of 47 release traps, 39 were in MLP matrices, including 29 in the down projection. Keys had none. All three query traps occurred in FineWeb-Edu block 0.')
foot('Per run, 22 blocks × 7 projections plus one tied embedding give 155 unique matrices. Trap counts are counted once.')
head(8,'Interpretation  /  next experiment','What I think is happening','The common learning-rate schedule is my leading explanation for the late query shift. Corpus composition is a stronger candidate for the difference in test scores.')
section(157,'1   Cooling may concentrate query spectra')
para(178,'The published recipe uses warmup, a constant learning rate and a linear decline to zero. Reduced fluctuations late in training could let persistent directions carry more of the spectral energy. This would lower Gram effective rank. Wen et al. describe a related mechanism for loss under this schedule. Extending it to query spectra is a hypothesis. [1–3]',11,bound=245)
para(260,'My hypothesis is that later queries specialize in retrieving a narrower set of features. Keys may retain a broader set of features for different queries. Both are normalized per head. Test this by measuring the effective rank of normalized activations and attention scores on matched inputs. [1, 5]',10.9,bound=307)
section(337,'2   The test text matters')
para(359,'SlimPajama includes Wikipedia, the source domain of WikiText. CommonCorpus is a raw multilingual pool, so equal token counts can give different English exposure. This makes domain match plausible. Document overlap was not measured. Open-Sci’s broader benchmark suite favored Nemotron-CC-HQ and DCLM, while SlimPajama leads on our English text sample. [1, 2, 4]',10.9,bound=425)
section(454,'3   Separate training time from performance')
para(477,'At each of 23 shared steps, I ranked the datasets by Q α and by PPL. The median correlation was +0.024. After subtracting run and step effects, Q α and loss had Pearson r = −0.135. Comparing the changes in Q α and loss from 58k to 72k gave Spearman ρ = −0.071. A larger drop in α gave little indication of a larger improvement.',10.9,bound=554)
note(568,82,'The decisive experiment would move the cooldown','Branch from one training state with the optimizer state intact. Shift cooldown earlier or later and include a constant-rate control. Match tokens, data order and evaluation windows. If the spectral change follows the new schedule, that supports the cooling mechanism.')
txt(L,672,'METHOD AND PRIMARY SOURCES     /     SELECT A LINK',8.9,teal,True)
refs=[
('1   Open-Sci release and architecture','https://laion.ai/blog/open-sci-ref-001/'),
('2   Nezhurina et al.   •   Table 4, v1','https://arxiv.org/pdf/2509.09009v1'),
('3   Wen et al.   •   ICLR 2025','https://proceedings.iclr.cc/paper_files/paper/2025/hash/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Abstract-Conference.html'),
('4   SlimPajama training data','https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama'),
('4   WikiText dataset','https://huggingface.co/datasets/Salesforce/wikitext'),
('5   Open-Sci scoring adapter','https://github.com/CalculatedContent/rg_optimizers/blob/df52ad8dbd705cbff411f6ff2235531ad2b465a3/experiments/ww_standard/opensci.py'),
('5   Slope-MP source at 1bdc370','https://github.com/CalculatedContent/WeightWatcher/blob/1bdc370e446a772f0c77f62ea8905817bab9ccc9/weightwatcher/WW_sharp_mp.py'),
('Measured checkpoints and method','https://github.com/CalculatedContent/rg_optimizers/tree/df52ad8dbd705cbff411f6ff2235531ad2b465a3/experiments/ww_standard/opensci_seven')]
for j,(lab,url) in enumerate(refs):
    x=L+(j%2)*277;y=691+int(j/2)*16
    txt(x,y,lab,9.8,blue,maxw=253)
    cv.linkURL(url,(x,ch-y-3,x+253,ch-y+10),relative=0)
foot('One run per dataset at 130M. Rank correlations are descriptive. Replication across seeds and sizes is still needed.')
cv.save()
doc=fitz.open(pdf)
assert len(doc)==8 and len(doc[7].get_links())==8
for j,p in enumerate(doc):
    im=p.get_pixmap(matrix=fitz.Matrix(1,1),alpha=False)
    im.save(str(outdir/f'check{j+1}.png'))
    if j in [0,3]:
        pix=p.get_pixmap(matrix=fitz.Matrix(3,3),alpha=False)
        pic=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
        pic.save(outdir/('OpenSci_130M_queries.jpg' if j==3 else 'OpenSci_130M_comparison.jpg'),quality=95,subsampling=0)
