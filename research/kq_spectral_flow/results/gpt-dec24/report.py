import pandas as pd,numpy as np,matplotlib.pyplot as plt, textwrap
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from pathlib import Path
s,d,baby,c=[pd.read_csv(f+'.csv') for f in ['snapshots','layers','baby','fixed']]
ink='#132f46'; teal='#00786e';orange='#c24b25';blue='#2361a0';grey='#4b6273'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,'pdf.fonttype':42})
pdf=PdfPages('GPT77_report.pdf');num=0
def page(tag,title,sub):
 global f,num
 num+=1;f=plt.figure(figsize=(8.5,11))
 txt(.945,'WEIGHTWATCHER    /    GPT DECODERS                                      '+tag,10,teal,True)
 txt(.89,title,21,ink,True);txt(.85,sub,11)
 txt(.036,'CalculatedContent     /     Run 51640663504     •     WeightWatcher 0.9.3     •     24 Dec 2026',9,grey)
 f.text(.91,.036,str(num).zfill(2),weight='bold')
def txt(y,v,size=11,color=ink,bold=False):
 f.text(.07,y,v,va='top',fontsize=size,color=color,fontweight='bold' if bold else 'normal',linespacing=1.38)
def end():
 pdf.savefig(f);plt.close(f)
def table(y,h,head,data,w=None,fs=10):
 ax=f.add_axes([.07,y-h,.86,h]);ax.axis('off')
 tb=ax.table(cellText=data,colLabels=head,colWidths=w,cellLoc='right',colLoc='right',bbox=[0,0,1,1])
 tb.auto_set_font_size(False);tb.set_fontsize(fs)
 for (r,j),cell in tb.get_celld().items():
  cell.set_linewidth(0);cell.set_facecolor(ink if r==0 else '#edf3f5' if r%2 else 'white')
  if not r:cell.set_text_props(color='white',weight='bold')
  if not j:cell.set_text_props(ha='left')
def axis(rect):
 ax=f.add_axes(rect);ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#adbec8');ax.grid(axis='y',color='#dfe8ed');ax.set_axisbelow(True);ax.tick_params(length=0,pad=5,labelsize=9);return ax
def fmt(v):return '—' if pd.isna(v) else f'{v:.2f}'
page('01   /   FINDINGS','Where the K and Q spectra diverge','77 snapshots from 12 repositories   •   4,624 matrix observations   •   4,087 paired fits')
txt(.788,'133 traps in keys, zero in queries',17,teal,True)
txt(.743,'The sweep covered 766 matrices of each type. All 133 K traps came from the\nthree Semsimula repositories. Only 11 of the 133 occurred where Slope-MP\nα was below 2. A low α alone would miss most of these traps.')
txt(.607,'BabyLM gives the most consistent comparison',16,teal,True)
txt(.563,'K/Q α was lower at the larger training budget in all nine language–seed pairs.\nBoth estimators agree under tail, equal, effective-rank and harmonic averaging.')
table(.48,.15,['Language','Budget','MLE α','Slope-MP α'],[[l,'10M → '+('108M' if l=='German' else '100M')]+[f'{g[k+"_tail_small"].mean():.2f} → {g[k+"_tail_large"].mean():.2f}' for k in ['MLE','MP']] for l,g in baby[baby.scope=='KQ'].groupby('language')])
txt(.31,'Means of three matched seed pairs per language. Each pair uses the same K/Q matrices\nat both budgets. Budget labels come from the checkpoint paths.',9,grey)
txt(.242,'What the aggregate can hide',16,teal,True)
txt(.198,'In Semsimula 4B, pooled K/Q α ends at 2.20 by Slope-MP. Across training,\nmedian key α ranges from 1.16 in block 0 to 5.12 in block 5. The model can\nbe near 2 on average while individual blocks sit far apart.')
txt(.095,'No aligned held-out loss or perplexity was saved. These results describe spectral changes only.',9,grey)
end()
page('02   /   TRAINING','Four training trajectories','Matched within each step    •    Blue = MLE    /    Orange = Slope-MP    /    Dashed = α of 2')
for i,j in enumerate([3,4,10,12]):
 y=.66-i*.18
 t=s[(s.job==j)&(s.step>0)].sort_values('step')
 txt(y+.135,t.model.iloc[0]+'     /     '+str(int(t.step.min()))+' – '+str(int(t.step.max()))+' steps',10,teal,True)
 for l,sc in enumerate(['K','Q','All']):
  ax=axis([.1+l*.29,y,.225,.098]);u=t[t.scope==sc];ax.axhline(2,ls='--',lw=1,color=grey)
  for fit,col in [('MLE',blue),('MP',orange)]:
   ax.plot(u.step,u[fit+'_tail'],'.-',color=col,lw=1.4);v=u[u.paired/u.n<.8];ax.scatter(v.step,v[fit+'_tail'],s=14,color='white',edgecolors=col,zorder=5)
  ax.set_ylim([(1.8,3.7),(1.8,3.5),(1.8,5.1),(1.8,6.4)][i]);ax.set_xticks([u.step.min(),u.step.max()]);ax.yaxis.set_major_locator(MaxNLocator(3));ax.text(.97,.86,sc,ha='right',transform=ax.transAxes,weight='bold',fontsize=9)
txt(.081,'Positive steps only. Hollow points have under 80% paired coverage. All includes measured block matrices.\nThe Semsimula 2B and 4B labels refer to repository suffixes, not parameter counts.',8.7,grey)
end()
page('03   /   COVERAGE','How much does the matrix set matter?','Pooled K/Q α at the first and last positive steps. Fixed retains only layers that fit at every step.')
rows=[]
for j in [3,4,10,12]:
 t=s[(s.job==j)&(s.step>0)&(s.scope=='KQ')].sort_values('step');u=c[(c.job==j)&(c.scope=='KQ')]
 for fit,label in [('MLE','MLE'),('MP','Slope-MP')]:
  def span(v):return fmt(v.iloc[0])+' → '+fmt(v.iloc[-1])
  rows.append([t.model.iloc[0],label,span(t[fit+'_tail']),span(u[fit+'_tail']),str(u.fixed.iloc[0])+'/'+str(u.total.iloc[0])])
table(.78,.295,['Series','Estimator','Per step','Fixed','Kept'],rows,[.25,.18,.23,.23,.11],9.5)
txt(.458,'Pritam shows a robust decline',14,teal,True)
txt(.414,'From step 500 to 4,500, Slope-MP α fell from 4.03 to 2.93 on the same 11\nmatrices. MLE also fell, with a temporary rise near step 3,000. The median\nreported Slope-MP ERG gap rose from 2 to 5.5 on the per-step set.')
txt(.293,'Two coverage effects change the interpretation',14,teal,True)
txt(.25,'Semsimula 4B looks slightly down on the per-step set and slightly up on a\nfixed set. At step 100,000, the block 1 key failed in both Semsimula series.\nThe 2B series also lost the block 1 query there, elevating its apparent peak.')
txt(.14,'EPFL rises from 10 of 24 paired K/Q fits at step 153 to 23 at step 1,530.\nOnly the block 10 key survives every positive step. Its fixed-set trajectory\ncannot establish a model-wide trend.')
end()
page('04   /   LOCALIZATION','The trap peak is in block 3','Semsimula FF14 series    /    Block indices start at zero. Each checkpoint contributes once.')
for i,j in enumerate([3,4]):
 u=d[(d.job==j)&(d.role=='K')];g=u.groupby('block')
 ax=axis([.105+i*.45,.565,.35,.19]);ax.bar(range(8),g.num_traps.sum(),color=[orange if k==3 else teal for k in range(8)]);ax.set_ylim(0,54);ax.set_xticks(range(8));ax.set_title('Semsimula '+('4B' if j==3 else '2B')+'  /  K traps',loc='left',fontsize=11,weight='bold')
 for k,v in enumerate(g.num_traps.sum()):ax.text(k,v+1,str(int(v)),ha='center',fontsize=9)
 ax=axis([.105+i*.45,.3,.35,.18])
 for col,fit in [(blue,'MLE'),(orange,'MP')]:ax.plot(range(8),g[fit].median(),'o-',color=col,ms=4)
 ax.set_xticks(range(8));ax.set_xlabel('Block');ax.set_ylim(.8,8);ax.axhline(2,color=grey,ls='--',lw=1);ax.set_title('Median K α by block',loc='left',fontsize=11)
txt(.223,'Blue = MLE     /     Orange = Slope-MP',10,grey)
txt(.178,'Block 3 accounts for 71 of 131 key traps in these two series. Blocks 0 and 1\nhave median K α below 2 under both methods, yet neither shows a key trap.\nThe L2 repository adds two more key traps in block 2. These are repeated\nobservations over training, not counts of distinct defects.')
end()
page('05   /   CONTROLS','Glassbox and the language controls','Comparisons across checkpoints without a reliable training order.')
txt(.79,'Glassbox 29M  /  AdamW control versus root checkpoint',13,teal,True)
t=s[(s.job==1)&(s.scope!='All')]
table(.745,.16,['K/Q scope','AdamW · MLE','Root · MLE','AdamW · MP','Root · MP'],[[sc]+[fmt(v) for fit in ['MLE','MP'] for v in t[t.scope==sc][fit+'_tail']] for sc in ['K','Q','KQ']],fs=9.5)
txt(.56,'All 16 K/Q matrices have higher Slope-MP α in the root checkpoint of the\nMuon-pair repository. Its block 0 K and Q both hit 6.5. The root filename\nalone does not verify the optimizer. Neither checkpoint has K/Q traps.')
txt(.432,'Language controls  /  pooled K/Q α',13,teal,True)
t=s[(s.scope=='KQ')&s.job.isin([5,6,7,8])]
table(.39,.195,['Group','Snapshots','MLE range','Slope-MP range'],[[g.model.iloc[0],str(len(g))]+[fmt(g[k].min())+' – '+fmt(g[k].max()) for k in ['MLE_tail','MP_tail']] for j,g in t.groupby('job')],fs=10)
txt(.17,'Spanish and Dutch each cover seeds 0, 1 and 42. Chinese includes different\nsplits. The bilingual set contains four training variants. None of these 13\nsnapshots shows traps in any measured matrix.')
end()
page('06   /   FIT AUDIT','Where Slope-MP loses coverage','Each row counts one matrix per snapshot. The two estimators used the same 4,624 inputs.')
rows=[]
for j,u in d.groupby('job'):
 rows.append([s[s.job==j].model.iloc[0],u.id.nunique(),len(u),u.MLE.isna().sum(),u.MP.isna().sum(),f'{100*u.MP.isna().mean():.1f}%',int(u.num_traps.sum())])
table(.786,.4,['Series','Files','Matrices','MLE fail','MP fail','MP rate','Traps'],rows+[['Total',77,4624,24,537,'11.6%',232]],[.245,.09,.145,.125,.12,.135,.14],9.5)
txt(.364,'Traps are counted once across fits. The two estimator files agreed on all available trap counts.',9,grey)
txt(.317,'537 Slope-MP failures   /   24 MLE failures',14,teal,True)
txt(.273,'Slope-MP reported 324 convergence failures, 189 insufficient tails and 24\neigenvalue input errors. Those last 24 are also the MLE failures, all at EPFL\nstep zero in attention and MLP output projections. They lack trap counts.')
txt(.16,'Of 4,087 paired estimates, 177 Slope-MP fits landed at a bound. The median\nwithin-matrix difference (Slope-MP minus MLE) was −0.32. The data tables\ninclude a sensitivity check excluding bound fits from both methods.')
end()
page('07   /   METHODS','How to read the checkpoint tables','The next pages cover all 77 snapshots. They retain seeds, controls and step zero separately.')
txt(.773,'Alpha estimates',14,teal,True)
txt(.73,'K and Q refer to individual projection types. KQ pools both sets. All covers\nevery measured matrix, excluding anything absent from the original run.\nEach estimate uses rows with successful, finite, positive α under both fits.\nEach fit weights α by its own tail fraction, num_pl_spikes / num_evals.')
txt(.58,'Comparison rules',14,teal,True)
txt(.54,'Fixed trajectories retain matrix names valid at every positive numbered step.\nThe BabyLM comparison matches names within language and seed at both\nbudgets. Effective-rank weights use rank raised to the normalized entropy\nreported by WeightWatcher. Equal and harmonic means use the same pairs.')
txt(.39,'ERG gaps and traps',14,teal,True)
txt(.35,'Gap is the median Slope-MP ERG_gap for paired K/Q rows with a defined gap.\nThe Slope-MP new and legacy gap columns differ. The data archive preserves\nboth, plus the MLE gap. Traps sum all available matrices, even where α failed.\nA dash means no estimate. Kept gives paired versus total K/Q matrices.')
txt(.204,'Provenance and limits',14,teal,True)
txt(.164,'GitHub Actions run 51640663504   /   workflow ef2476f   /   WeightWatcher 9b3b8f6\nAll 154 estimator CSVs passed the recorded SHA-256 checks. Matrix counts\nrepeat layers across time. This sample cannot establish causality or identify\nwhich checkpoint has the best generalization.',10)
end()
def label(r):
 j=r.job;p=r.path
 if j==11:return p.split('/')[0][:3]+' '+p.split('/')[1]+' · '+p.split('/')[2][-2:]
 if j==1:return '29M AdamW' if 'control' in p else '29M root'
 if j==2:return '91M root'
 if j==5:return ['Baseline','English top','Intersent','Random'][int(r.id[-3:])]
 if j in [6,7,8]:return r.model[:3]+(' dad' if 'dad' in p else ' random')+' '+p.split('seed_')[1].split('/')[0]
 if j==9:return 'L2 · '+('best' if 'best' in p else '25k')
 if j==10 and pd.isna(r.step):return 'Pritam '+('final' if 'final' in p else 'root')
 return {3:'4B',4:'2B',10:'Pritam',12:'EPFL'}[j]+' '+str(int(r.step))
for idx,(js,title) in enumerate([([3,4],'Semsimula training checkpoints'),([10,12],'Pritam and EPFL checkpoints'),([11],'BabyLM by language and seed'),([1,2,5,6,7,8,9],'Controls and other snapshots')]):
 page('08–11   /   RECORDS',title,'K, Q and All use Slope-MP. The two KQ columns compare estimators on paired matrices.')
 rows=[]
 for _,r in s[(s.scope=='KQ')&s.job.isin(js)].sort_values(['job','step','id']).iterrows():
  u=s[s.id==r.id].set_index('scope')
  rows.append([r.id,label(r),f'{r.paired}/{r.n}',fmt(u.loc['K','MP_tail']),fmt(u.loc['Q','MP_tail']),fmt(r.MP_tail),fmt(r.MLE_tail),fmt(u.loc['All','MP_tail']),fmt(r.MP_gap),int(u.loc['All','traps'])])
 table(.79,len(rows)*.028+0.035,['ID','Snapshot','Kept','K','Q','KQ MP','KQ MLE','All','Gap','Traps'],rows,[.092,.175,.089,.07,.07,.105,.115,.085,.08,.119],8.6)
 txt(.122,'Gap covers K/Q only. Traps cover all available matrices. The snapshot ID matches the data files.\nA low paired count can make an average unrepresentative, especially at initialization.',9,grey)
 end()
pdf.close()
