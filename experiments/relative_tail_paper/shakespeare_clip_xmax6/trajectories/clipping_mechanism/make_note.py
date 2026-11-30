"""Build the three-page Shakespeare CPU study note from the companion release."""
import argparse
import csv
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
W, H = letter
LEFT, RIGHT = 44, W-44
WIDTH = RIGHT-LEFT
INK, BODY, MUTED = '#152B38', '#233C48', '#496471'
ACCENT, FAINT, RULE = '#146657', '#E9F4F0', '#CDDDDA'


def register_fonts():
    folder = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
    for tag, filename in [('Study','DejaVuSans.ttf'),('StudyBold','DejaVuSans-Bold.ttf'),('StudyItalic','DejaVuSans-Oblique.ttf')]:
        pdfmetrics.registerFont(TTFont(tag,str(folder/filename)))
    pdfmetrics.registerFontFamily('Study',normal='Study',bold='StudyBold',italic='StudyItalic')


class Page:
    def __init__(self, pdf, number):
        self.pdf=pdf
        self.text(LEFT, H-34, 'SHAKESPEARE  /  SPECTRAL FITS', 9, 'StudyBold', ACCENT)
        self.text(RIGHT, H-34, 'CPU study note', 9, 'Study', MUTED, align='right')
        self.line(H-44)
        self.line(38)
        self.text(LEFT, 23, 'Tiny Shakespeare  ·  five training seeds', 8.5, 'Study', MUTED)
        self.text(RIGHT, 23, f'{number} / 3', 8.5, 'StudyBold', MUTED, align='right')

    def text(self,x,y,value,size=11,font='Study',color=BODY,align='left'):
        self.pdf.setFont(font,size);self.pdf.setFillColor(colors.HexColor(color))
        fn={'left':self.pdf.drawString,'center':self.pdf.drawCentredString,'right':self.pdf.drawRightString}[align]
        fn(x,y,value)

    def line(self,y,x=LEFT,w=WIDTH):
        self.pdf.setStrokeColor(colors.HexColor(RULE));self.pdf.setLineWidth(.65)
        self.pdf.line(x,y,x+w,y)

    def para(self,y,body,x=LEFT,w=WIDTH,size=11.2,leading=16,color=BODY,font='Study'):
        style=ParagraphStyle('body',fontName=font,fontSize=size,leading=leading,
             textColor=colors.HexColor(color),alignment=TA_LEFT,splitLongWords=False)
        para=Paragraph(body,style); _,height=para.wrap(w,H)
        para.drawOn(self.pdf,x,y-height)
        return y-height

    def head(self,y,title,x=LEFT,size=15):
        self.text(x,y-15,title,size,'StudyBold',INK)
        return y-26

    def title(self,heading):
        self.text(LEFT,H-88,heading,29,'StudyBold',INK)
        return H-105

    def table(self,y,headers,rows,widths,highlights=(),font_size=10.3,rowh=30):
        assert abs(sum(widths)-WIDTH)<.01
        lefts=[LEFT+sum(widths[:i]) for i in range(len(widths))]
        self.pdf.setFillColor(colors.HexColor('#22434E'))
        self.pdf.rect(LEFT,y-rowh,WIDTH,rowh,fill=1,stroke=0)
        for i,h in enumerate(headers):
            self.text(lefts[i]+9 if i==0 else lefts[i]+widths[i]/2,
                      y-rowh/2-3.5,h,font_size-1,'StudyBold','#FFFFFF',align='left' if i==0 else 'center')
        y-=rowh
        for j,row in enumerate(rows):
            if j in highlights:
                self.pdf.setFillColor(colors.HexColor(FAINT));self.pdf.rect(LEFT,y-rowh,WIDTH,rowh,fill=1,stroke=0)
            for i,v in enumerate(row):
                self.text(lefts[i]+9 if i==0 else lefts[i]+widths[i]/2,
                          y-rowh/2-3.8,str(v),font_size,'StudyBold' if i==0 else 'Study',INK,
                          align='left' if i==0 else 'center')
            y-=rowh;self.line(y)
        return y


def page_one(pdf):
    pg=Page(pdf,1)
    y=pg.title('Why a fitted exponent jumps')
    y=pg.para(y,'<b>A change of cutoff can double a matrix’s fitted exponent.</b> We replayed 1,500 CPU updates of a small Shakespeare character model trained with momentum SGD (SGDM). One attention matrix lets us follow the switch in the same seed, from one checkpoint to the next.')
    y=pg.head(y-22,'Two candidate tails exchange places')
    y=pg.para(y,'The matrix combines the queries, keys and values in the first attention block. Its 128 eigenvalues are the squared singular values of the weight matrix. WeightWatcher fits a power law above each candidate lower cutoff. The exponent α describes how quickly the fitted density falls as the eigenvalue grows. The fitter selects the cutoff with the smallest Kolmogorov–Smirnov distance, <i>D</i>, between the empirical and fitted distributions.')
    y=pg.table(y-18,['Updates','Selected k','Selected α','D at k = 19','D at k = 124'],[
                ['20,500','124','1.399','0.08145','0.07985'],
                ['21,000','19','3.001','0.07938','0.08007'],
                ['21,500','124','1.400','0.08519','0.07991']], [103,101,103,108,109],highlights=(1,))
    y=pg.para(y-7,'Seed 1342. Each candidate includes all original eigenvalues at or above its cutoff. The count k identifies the fitted tail.',size=9.5,leading=13,color=MUTED)
    y=pg.head(y-23,'The weights changed gradually')
    y=pg.para(y,'From 20,500 to 21,000 updates, the median same-rank eigenvalue moved 0.186%. The largest same-rank change was 0.811%. Yet the 19-value tail won by just 0.00069 in <i>D</i>. At the broader cutoff, removing two upper eigenvalues gave α = 1.412. Restoring both gave α = 1.400 on 124 values. The lower cutoff determined which range the exponent described.')
    y=pg.para(y-12,'<b>Closer sampling revealed two recurring solutions.</b> Across 31 spectra, one every 50 updates, the selected tail alternated eight times between 19 and 124 values. The single reported exponent hid the competing fit. This replay, including its final evaluation, took 104 seconds on one CPU thread.')
    assert y>54
    pdf.showPage()


def page_two(pdf,figure):
    pg=Page(pdf,2)
    y=pg.title('What clipping changes')
    y=pg.para(y,'<b>Removing upper eigenvalues lets the fitter select a new lower cutoff.</b> The resulting exponent can describe a much wider part of the same spectrum.')
    left_w=232; right_x=LEFT+left_w+17; right_w=RIGHT-right_x
    top=y-20
    im=ImageReader(str(figure));iw,ih=im.getSize();height=right_w*ih/iw
    pdf.drawImage(im,right_x,top-height,width=right_w,height=height,mask='auto')
    ly=pg.head(top,'One matrix, two ranges',size=14)
    ly=pg.para(ly,'At 33k, the first MLP expansion in SGDM seed 1342 gave α = 4.593 on the top 17 of 128 eigenvalues. Removing four values moved the lower cutoff from 14.46 to 0.078. The refit included 124 values and gave α = 1.343.',w=left_w,size=10.9,leading=15.8)
    ly=pg.para(ly-13,'<b>The fit distance increased.</b> The short fit had D = 0.064. The broader clipped fit had D = 0.153. Each distance describes the range selected for that fit.',w=left_w,size=10.9,leading=15.8)
    ly=pg.para(ly-13,'<b>The rule searches for an exponent drop.</b> It tries removing two through six of the largest eigenvalues. It accepts the first drop larger than one. If a candidate reaches two or below before it passes that test, the search stops.',w=left_w,size=10.9,leading=15.8)
    y=min(ly,top-height)-14
    y=pg.head(y,'Holding the original cutoff fixed')
    y=pg.para(y,'At their minimum-perplexity checkpoints, 89 matrix–seed fits crossed from α ≥ 2 to α &lt; 2 under clipping: 36 for SGDM, 36 for native AdamW and 17 for modified AdamW. When we held the original lower cutoff fixed and treated removed values as right-censored, <b>zero of those 89 fits crossed two</b>. This control retains the information that the removed values exceeded the largest retained value.')
    y=pg.para(y-10,'The control isolates the role of the lower cutoff. The data support a change in fitted range; neither fit establishes a unique exponent for the entire matrix.')
    assert y>52
    pdf.showPage()


def page_three(pdf,totals):
    pg=Page(pdf,3)
    y=pg.title('How the rule shifts the average')
    y=pg.para(y,'Each seed contributes one model average across 18 distinct matrices. Matrix i receives weight <b>wᵢ = (kᵢ/Nᵢ)/(Dᵢ + 0.02)</b>; the model average is the sum of wᵢαᵢ divided by the sum of wᵢ. The count kᵢ includes eigenvalues retained in the fitted tail, and Nᵢ counts the complete spectrum.',size=10.7,leading=15.2)
    keys=['raw','raw_above_6','all_eligible','wide_near_tie_plus_history']
    rows=[]
    for arm,name in [('sgdm','SGDM · 33k'),('native','Native AdamW · 20k'),('modified','Modified AdamW · 20k')]:
        rows.append([name]+[f"{float(totals[arm,r]['alpha']):.4f} ± {float(totals[arm,r]['sem']):.4f}" for r in keys])
    y=pg.table(y-12,['Optimizer / step','Raw','Raw α > 6','Clip all','Prior support'],rows,
               [138,96,96,96,98],font_size=8.8,rowh=27)
    y=pg.para(y-6,'Each entry gives mean ± one standard error across five seeds. Each step minimizes the original mean test perplexity from 20k through 100k; both AdamW minima fall at the first step in that window.',size=9.1,leading=12.6,color=MUTED)
    y=pg.head(y-13,'Which fits does the same run support?',size=13.5)
    y=pg.para(y,'The last column requires a clipped tail at least three times as large as the raw tail. With all upper values restored, the broader cutoff must raise D by at most 0.01. At least one of the four previous 500-update observations must also match the clipped candidate within 0.25 in α and a factor of 1.25 in k. This screen accepts two SGDM fits and one fit in each AdamW arm.',size=10.2,leading=14.3)
    y=pg.para(y-8,'Clipping every matrix moved modified AdamW near two by changing 36 fits; 30 started at α ≤ 6. It also moved SGDM farther below two. The across-seed standard deviation fell from 0.081 to 0.026 for SGDM, 0.228 to 0.055 for native AdamW and 0.235 to 0.048 for modified AdamW. Lower spread measures agreement among seeds.',size=10.2,leading=14.3)
    y=pg.head(y-13,'What the controls establish',size=13.5)
    y=pg.para(y,'<b>Small perturbations preserved SGDM’s low model average.</b> We moved the top or bottom six eligible eigenvalues in order, tapering the adjustment so the extreme moved by at most ±1%. The five-seed clipped average at 33k stayed between 1.6729 and 1.6742.',size=10.2,leading=14.3)
    y=pg.para(y-7,'<b>A continuous change of slope can trigger a crossing.</b> Simulated spectra with 128 values, lower exponent 1.6, upper exponent 4 and no gap crossed below two in 284 of 3,000 trials. Pure single-slope Pareto settings produced zero new crossings in 30,000 trials. These controls support reporting the raw and alternative fits together. They cannot identify a true exponent for a trained matrix.',size=10.2,leading=14.3)
    y=pg.para(y-10,'<b>CPU replay.</b> The companion release includes the checkpoint spectra, fit tables and scripts. Rebuild the model table with <i>reconstruct.py</i> and this note with <i>python make_note.py</i>.  <a href="https://github.com/CalculatedContent/WeightWatcher/blob/bed69101e0b9c50a49970b4a4f9ab9bae3796efd/weightwatcher/RMT_Util.py" color="#146657">WeightWatcher 0.7.7 source</a>  ·  <a href="https://github.com/CalculatedContent/rg_optimizers/tree/b96d39e277370743ed542049ff1f0e29522230ad/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories" color="#146657">Original Shakespeare measurements</a>',size=8.5,leading=11.6,color=MUTED)
    assert y>46,y
    pdf.showPage()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=HERE/'reconstruction_summary.csv')
    parser.add_argument('--illustration',type=Path,default=HERE/'illustration'/'cutoff_switch.png')
    parser.add_argument('--output',type=Path,default=HERE/'shakespeare_clipxmax.pdf')
    args=parser.parse_args()
    with args.data.open(newline='') as src:
        totals={(r['arm'],r['rule']):r for r in csv.DictReader(src)}
    register_fonts()
    pdf=canvas.Canvas(str(args.output),pagesize=letter,pageCompression=1,invariant=1)
    pdf.setTitle('Why a fitted exponent jumps | Shakespeare CPU study')
    pdf.setAuthor('Shakespeare spectral-fit study')
    page_one(pdf);page_two(pdf,args.illustration);page_three(pdf,totals);pdf.save()


if __name__=='__main__':
    main()
