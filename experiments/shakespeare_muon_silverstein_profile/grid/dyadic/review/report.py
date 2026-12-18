"""Render the review and the complete, indexed K/Q atlas. Run from grid via python dyadic/review/report.py."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit
from PIL import Image
import numpy as np,pandas as pd,json,sys,os,math
from weightwatcher import WW_sharp_mp as mp,WW_silverstein as ss
D=Path('dyadic')
DEST=Path('../output/pdf'); DEST.mkdir(exist_ok=True,parents=True)
for tag,face in [('R','DejaVuSans'),('B','DejaVuSans-Bold')]:
    fonts.registerFont(TTFont(tag,'/usr/share/fonts/truetype/dejavu/'+face+'.ttf'))
ink='#15344a';sub='#465d70';teal='#007d77';orange='#c25528';light='#eff5f6';faint='#d2dfe5';blue='#275ab8';purple='#8051a0'
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,792-y-h,w,h,fill=1,stroke=0)
def line(x,y,xx,yy,col=faint,w=.5):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,792-y,xx,792-yy)
def tx(x,y,s,sz=10,color=ink,b=False,align='left',maxw=None):
    s=str(s);font='B' if b else 'R'
    if maxw: sz=min(sz,sz*maxw/max(.000001,fonts.stringWidth(s,font,sz)))
    c.setFont(font,sz);c.setFillColor(HexColor(color))
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,792-y,s)
def par(y,text,sz=10.6,color=ink,x=39,w=534,lead=16,b=False):
    for s in simpleSplit(text,'B' if b else 'R',sz,w):
        tx(x,y,s,sz,color,b);y+=lead
    return y
def page(title,section,subtitle='',outline=True):
    global no
    no+=1;rect(0,0,612,5,teal);tx(38,31,'WEIGHTWATCHER  0.9.3     /     SPECTRAL ESTIMATION',8,teal,True)
    tx(574,31,section.upper(),8,sub,True,'right')
    tx(38,72,title,23,ink,True,maxw=535)
    if subtitle:tx(39,94,subtitle,10,sub,maxw=534)
    line(38,752,574,752)
    tx(38,770,'CalculatedContent    /    Cutoff study     •     Research snapshot     /     17 Dec 2026',8,sub)
    tx(574,770,str(no).zfill(3),9,teal,True,'right')
    c.bookmarkPage('p'+str(no))
    if outline:c.addOutlineEntry(title,'p'+str(no),level=0)
def end():c.showPage()
def image(name,y,h):
    path=D/name
    w0,h0=Image.open(path).size;sc=min(540/w0,h/h0)
    w=w0*sc;hi=h0*sc
    c.drawImage(str(path),(612-w)/2,792-y-hi,w,hi,mask='auto')
    return y+hi
def table(y,rows,xs,hei=24,sz=9):
    for i,row in enumerate(rows):
        if i==0 or i%2==0:rect(38,y,536,hei,ink if i==0 else light)
        for j,(name,x) in enumerate(zip(row,xs)):
            mw=xs[1]-x-14 if j==0 else (x-xs[1]+xs[1]-xs[0]-14 if j==1 else x-xs[j-1]-7)
            tx(x,y+hei*.66,name,sz,'#ffffff' if not i else (ink if j==0 else sub),j==0 or not i,'left' if j==0 else 'right',maxw=mw)
        y+=hei
    return y
def note(y,title,body):
    tx(39,y,title,12,teal,True);return par(y+19,body,10.2,sub,lead=15)
def num(x,d=2):
    if x is None or not np.isfinite(x):return '-'
    if d==0:return str(int(x))
    if (0<abs(x)<.001 or abs(x)>=1e4):return f'{x:.1e}'
    return f'{x:.{d}f}'
def bundle(name,title):
    global c,no
    c=Canvas(str(DEST/name),pagesize=(612,792),pageCompression=1,invariant=1);c.setTitle(title);c.setAuthor('CalculatedContent research');no=0
def front():
    page('Where does the power-law tail begin?','Research report','Joint Anderson-Darling grid search for neural-network spectra   /   December 2026')
    rect(38,120,536,111,light)
    tx(52,148,'Agreement on α can hide disagreement on the cutoff.',15,ink,True,maxw=500)
    par(173,'In 108 matched Shakespeare K/Q cases, Slope-MP and Silverstein agreed within 0.10 on α in 56. In 39 of those 56, they differed by at least ten modes on which part of the spectrum to test.',11,ink,52,500,17)
    for i,(n,s) in enumerate([('2,302','trained spectra'),('524','keys and queries'),('1,973','at least 20 modes')]):
        x=39+i*181;tx(x,281,n,23,teal,True);tx(x,301,s,10,sub)
    note(349,'What the evidence supports','Keep full-spectrum AD and a tail-sensitive grid start in contention. Retain the initial grid fit, then compare it with the refined solutions. Flag sensitivity to starting point, solver and cutoff. Do not select an answer because it approaches two.')
    note(445,'Where the evidence is strongest','Known-onset controls separate cutoff recovery from prediction. The initial 16-seed square advantage for 10/20/30% Joint AD did not replicate on 48 new seeds. Across all 64 square seeds, full AD recovered 170 of 256 onsets, four logarithmic windows 181 and 10/20/30% Joint AD 163. The paired intervals include zero.')
    note(552,'How to read this snapshot','Pages that follow cover recovery, conditioning, independent checks on the same data, vector evidence, trap flags and predictive interventions. The companion atlas gives one page to each K/Q matrix. Counts describe the stated subset. Layers share checkpoints and runs.')
    note(657,'Scope','The 0.9.3 research branch pins WeightWatcher a1672e7d. This snapshot uses completed experiments. Long paper simulations and the full bootstrap remain separate workflow records. No default, production release or manuscript was changed.')
    end()
    page('A cutoff has several meanings','Protocol','Before comparing estimators, identify the quantity each one predicts.')
    y=note(131,'01    Maximum likelihood','WWFit searches observed thresholds by KS and fits a Pareto exponent above each. A conditional tail score requires positive exceedances. We compare native WWFit with a common minimum of ten strict exceedances for alternative scores. No Pareto likelihood is assigned to the bulk.')
    y=note(y+29,'02    Slope-MP','The model combines a Marchenko-Pastur bulk and a sample Pareto component. Its component onset, upper bulk edge and posterior-selected rank differ. For a pure-tail check use the larger of the onset and MP upper edge. For truncation use the contiguous leading posterior prefix.')
    y=note(y+29,'03    Silverstein','The population covariance model places mass 1 - f at scale s and mass f in a Pareto tail beginning at s times r. The forward solver maps this law to the sample CDF. Search α, f, s and r jointly. The observed rank proxy is round(f times the number of resolved modes). Its eigenvalue differs from the population onset.')
    y=note(y+29,'04    Joint Anderson-Darling','Add full-spectrum A²/n to the mean conditional A²/h over specified windows. Each window uses the fitted CDF conditional on exceeding the next eigenvalue. The upper windows overlap. Their common 50% ceiling leaves the complete-spectrum term intact. AD scores guide fitting. They are not independent goodness-of-fit p-values.')
    y=note(y+29,'05    Grid resolution','The common grid compares 12,375 Pareto candidates and 925 MP or two-atom alternatives per spectrum. The dense atlas compares 242,550 and 10,450. Shapes compete on the same data and fixed window sizes. Full AD, full KS and each Joint AD variant choose their own shape and scale.')
    assert y<746,y
    end()
def overview():
    front()
    page('Which starts recover the known onset?','Controlled recovery','All columns use the same paired cases. A hit means error within 25% of the known onset.')
    image('distorted/expanded/replication.png',116,288)
    table(419,[['64-seed local refit','Full AD','Four windows','10/20/30%'],['128 / 128','170/256','181/256','163/256'],['160 / 128','172/256','155/256','177/256'],['384 / 128','194/256','166/256','190/256'],['All three shapes','536/768','502/768','530/768']],[46,289,422,563],22,9)
    note(565,'Matched simulation design','Each of 64 independent draws contributes four related spectra: clean, ±5% bulk jitter, mild tail curvature and both distortions. Six population directions have onset 1.2. A hit is within 25%. On square cases, four windows led full AD by 4.3 points with a paired interval from -3.5 to +12.9.')
    note(680,'Replication result','The first 16 square seeds favored 10/20/30% Joint AD by 17.2 points. The next 48 favored full AD by 9.4. Pooled, Joint AD trailed by 2.7 points with a paired interval from -12.1 to +6.6.')
    end()
    page('A small distance can hide a large error','Optimizer audit','Muon control   /   block 1 key   /   final checkpoint   /   128 × 128')
    image('optimizers/muon_k1.png',105,298)
    table(418,[['Solver at the same start','α','Rank','Pop. onset','Full KS'],['Trust region reflective','1.173','3','10.38','0.028891'],['Dogbox','2.244','3','78.17','0.028866'],['L-BFGS-B','1.896','6','7.46','0.028855']],[46,261,334,449,564],23,9)
    note(546,'What changed','All three fits started from the same four-window grid solution with the same CDF objective and bounds. The observed CDF barely distinguishes them. The stock solver refused the fit at an exponent bound. A dense full-AD comparison favored a two-atom population over the best Pareto candidate.')
    note(654,'Decision','Report the spectrum as unresolved. A near-two estimate is one possible fit. It has no decisive support over the alternatives on this sample.')
    end()
    pages=[
    ('What the score rewards','Score comparison','distorted/recovery.png','Four separate targets','On the original 192 overlap positives, full AD found 143 onsets within tolerance on the raw grid. KS had lower mean error, 28.1% versus 37.4%. Six-window Joint AD had lower absolute rank error, 4.11 versus 11.41 modes, and only 67 onset hits. Report each target separately.','Optimize with care','Full AD recovered onset, α and rank together in 65 cases on the raw grid. Its continuous single-start CDF refinement recovered all three in 26. Retain the grid answer and compare both out of sample.'),
    ('Equal spacing does not mean equal influence','Logarithmic scales','logbands/spacing.png','Rank percentages and eigenvalue bands','The dyadic windows use the top 1/64 through 1/2 by powers of two. On the 252 smaller square atlas spectra, the two smallest windows contributed more than half of the loss in 240 cases. Disjoint eigenvalue intervals instead use successive ratios of √2, 2 and 4 from the median.','A test of one weighting prescription','The disjoint scores use variance-stabilized bin-count errors. When the candidate picks its own top-k window, 61 of 96 positive controls select 127 modes despite true counts of at most 32. Neither result determines a general RG weighting law.'),
    ('When does Joint AD help MLE?','Additive controls','tail/out/cutoffs.png','Use the same cutoff search','In 96 additive examples, imposing the same minimum of ten exceedances gave mean cutoff errors of 41.5% for KS and 33.7% for Joint AD at 10/20/30%. The paired difference was -7.8 points with a 95% interval of -15.7 to +0.2. Rank error rose by 4.5 modes.','Slope-MP behaved differently','Native Slope-MP gave 17.9% mean cutoff error. A fixed-bulk KS grid gave 17.3%. Six-window Joint AD gave 133.5%. This compares the native fit with conditional rescoring of its bulk, not a new five-parameter joint optimization.'),
    ('Does curvature reveal the crossover?','CDF and rank','curvature/out/stability.png','Check both bandwidth and search boundaries','Across 524 K/Q matrices the median crossover span was 68.8% of rank for the PDF, 43.3% for the CDF and 3.1% for the direct CCDF. But 317 CCDF estimates touched the search boundary. Varying the search interval shifted the CCDF peak over 10% of rank in 409 cases.','What to show on the plot','Show the peak together with the searched region and the variation across bandwidths. A stable bend may identify the hard edge or a numerical rank cliff. A visual crossover alone cannot establish a Pareto onset.'),
    ('The cutoff can move while α stays fixed','Paper checkpoint replay','paper_audit/results/agreement.png','Preserve both ranks','The short-run paper panel has 120 validation-selected Shakespeare K/Q matrices and 108 matched fits. Of 56 cases with |Δα| at most 0.10, 39 differ by at least ten tested modes. In Muon hold005 block 2 K, the exponents are 5.275 and 5.326 but the tested counts are 13 and 110.','Selection matters','The paper compares the minimum validation loss in its observation window. A later training minimum or a test-selected checkpoint is a different analysis. Muon schedules share one seed.'),
    ('Randomization is a useful second view','Shuffling weights','randomize/analysis/all.png','Shared spectral information','The 2,103-matrix snapshot uses five entry permutations each. On 1,794 non-tiny matrices, the within-shape, family and role rank correlations of distance with α were -0.602 for MLE, -0.723 for Slope-MP and -0.725 for full-AD grid Silverstein.','Check concentration before drawing conclusions','Distance compares normalized sorted eigenvalue vectors using Jensen-Shannon distance. It is highly sensitive to spectral concentration. After also conditioning on eigenvalue entropy these associations shrink to -0.070, -0.226 and -0.425. There is no universal target distance for α = 2.'),
    ('Mean subtraction changes trap flags','Permutation checks','crossover/additional/centering.png','Verify the detector','In 810 archived classifier matrices the replay exactly reproduced 4,050 original trap counts. Subtracting the scalar mean reduced positive calls from 1,685 to 44. The remaining calls came from ten-mode output layers. Expanding the panel to 927 MLPs gave 2,003 versus 51 calls.','Keep the flagged rows','Flag matrices with repeated positive calls and report results with and without them. A change after centering is evidence of mean sensitivity. Neither the raw count nor its disappearance establishes harmful overfitting.'),
    ('JEPA and Muon fail in different ways','Numerical reliability','randomize/analysis/refusals.png','Check the initialization budget','Doubling only the Slope-MP budget from 65 to 130 evaluations restored 25 of 26 refused starts in the core panel, including 23 JEPA matrices. One Muon fit still reached an exponent bound. The recovered JEPA K/Q fits had median conditional upper-tenth KS of 0.524.','Check the model too','The archived replay and the canonical fits differ slightly in numerical inputs and failure totals. No trap appeared in 2,440 permutations of 488 measured K/Q matrices. Small eigenvalues near the square MP hard edge alone cannot establish rank collapse.'),
    ('Truncation tests predictive consequences','Functional checks','functional/refined.png','Read rank and performance together','Among 240 Shakespeare K/Q matrices, 216 default Silverstein ranks preserved both validation and test panel perplexity within 5%. Pooling five starts reached 225. All nine gains came from previously refused Muon fits. On the 211 cases shared by every method both succeeded 210 times.','A common budget changes the question','Under a maximum of 64 of 128 modes, Slope-MP passed on 204 of 240, compared with 104 for the four-window pool. Each edit changes one matrix. Results use 2,048 targets per held-out panel with paired inputs. Full-split K1 tests appear separately.'),
    ('Muon L1 K needs many modes for prediction','Full test split','functional/K1.png','A functional check on the same matrix','The full test set gives 34.14145 perplexity before truncation. Keeping one mode raises it by 47.0%, eleven by 35.1% and 64 by 0.84%. Keeping 122 costs about 0.003%. These ranks retain very different amounts of energy.','Separate the claims','Faithful reconstruction at almost full rank does not identify where the correlated tail begins. The optimizer sensitivity, alternative-model win and broad profiles support leaving the point estimate open.')]
    for title,sec,im,a,b,d,e in pages:
        page(title,sec)
        image(im,96,366)
        note(513,a,b)
        note(646,d,e)
        end()

    page('The same cutoff can look good by one metric','Matched K/Q diagnostics','319 K/Q matrices eligible under all eight primary fits')
    image('rank/out/matched.png',107,340)
    note(496,'What the bars mean','Each estimator first chooses its own cutoff. The conditional KS and log-CCDF RMSE then test a pure Pareto law only above that threshold. Silverstein can fit the full spectrum well while failing this conditional sample-tail check because its forward model allows bulk and tail overlap.')
    note(605,'Independent rank check','Default Silverstein has median fitted α 1.919 and rank-regression α 1.913, but median conditional KS is 0.355. Slope-MP has median fitted α 1.926 and rank-regression α 2.352. Agreement on one summary does not establish the tail start.')
    end()

    page('Seed variation is measurable for AdamW','Error bars','Five independent AdamW seeds at validation-selected checkpoints')
    image('paper_audit/results/adamw_intervals.png',116,354)
    note(509,'Seed-level result','Averaging four blocks within each seed gives Silverstein α = 1.990 ± 0.056 on keys and 1.989 ± 0.055 on queries. Slope-MP gives 1.954 ± 0.038 and 1.942 ± 0.021. Bars are 95% Student-t intervals across five seed means.')
    note(620,'Scope of the interval','The five Muon schedules share one initialization, so their variation does not provide a seed interval. The report keeps schedule variation separate from uncertainty across independent training seeds.')
    end()

    page('What the evidence supports now','Conclusions','A decision rule for exploratory use')
    y=note(126,'Keep the three estimators','WWFit MLE, Slope-MP and Silverstein answer related questions with different cutoff definitions. Record the observed threshold, tested count, retained rank and population onset separately. Never infer a cutoff from α alone.')
    y=note(y+26,'Retain several Silverstein starts','Full AD was the most stable fixed start across solvers. Four logarithmic windows reduced mean rank error on square controls but did not win onset recovery decisively. Keep default, full-AD and four-window candidates until a score or intervention separates them.')
    y=note(y+26,'Require sensitivity flags','Across 7,162 trained matrix-start triplets accepted by all three solvers, 11.4% spanned at least one unit in α and 14.3% differed by at least a factor of two in population onset. A returned fit is not evidence that the cutoff is identified.')
    y=note(y+26,'Use independent checks','Rank plots, CDF curvature, ERG gaps, vector entropy, participation, localization, randomization distance, trap checks and PPL interventions reveal different failure modes. None supplies a universal cutoff oracle. Truncated-SVD success establishes functional sufficiency at a rank, not a Pareto boundary.')
    y=note(y+26,'Muon L1 K remains unresolved','Its fitted CDF admits very different exponents and population onsets with nearly equal residuals. Full AD favors a two-atom model. Vector entropy does not support the proposed cutoff. Test perplexity needs many modes for accurate reconstruction. Report the profile rather than one exponent.')
    y=note(y+26,'Do not promote a default yet','The 64-seed replication removed the apparent advantage of 10/20/30% Joint AD on square matrices. The current evidence supports a candidate set plus explicit unresolved flags. It does not support a single universal Silverstein initializer.')
    assert y<738,y
    end()

if __name__=='__main__':
    bundle('WeightWatcher-Cutoff-Review.pdf','Where does the power-law tail begin?')
    overview()
    c.save()
