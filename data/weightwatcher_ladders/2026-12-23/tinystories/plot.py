"""Render the README figures from the 112 audited summaries, without model downloads."""
from pathlib import Path
import pandas as pd
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parent
data = pd.read_csv(root/'alpha_vs_perplexity.csv')
scopes = ['Keys', 'Queries', 'K + Q', 'Whole model']
colors = ['#1464a9','#aa4718']
labels = {'1Layer-21M':'21M · 1L','2Layers-33M':'33M · 2L','33M':'33M · 4L'}
for method, title in [('mle','WWFit MLE'),('slope_mp','Slope-MP')]:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 1310" width="1160" height="1310">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, sans-serif" fill="#142f48">']
    def text(x, y, value, size=16, anchor='start', bold=400, color='#142f48'):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}" fill="{color}">{escape(str(value))}</text>')
    def line(x, y, x2, y2, style='stroke="#e3e9ee"'):
        svg.append(f'<path d="M{x:.1f} {y:.1f} L{x2:.1f} {y2:.1f}" {style}/>')
    text(38,43,f'TinyStories   /   {title}',31,bold=700)
    text(38,77,'Mean α weighted by k/N    •    Dashed line at α = 2    •    ρ is Spearman rank correlation with test perplexity',19)
    for col, group in enumerate(['base','instruct']):
        color = colors[col]
        left = 68 + col*565
        text(left,121,'Base' if col==0 else 'Instruct',24,bold=700,color=color)
        for i, scope in enumerate(scopes):
            g = data[(data.estimator==method) & (data.scope==scope) & data.uid.str.startswith(group+'-')]
            assert len(g)==7 and g.weighted_alpha.notna().all()
            rho = g.test_ppl.rank().corr(g.weighted_alpha.rank())
            top = 174 + 278*i
            high = 6 if scope=='Queries' and method=='mle' else (4.3 if scope=='Whole model' else 3.9)
            text(left,top-14,scope,20,bold=700)
            text(left+495,top-14,f'ρ = {rho:.2f}',17,'end')
            def x(ppl):
                return left + (ppl-10000)/70000*495
            def y(alpha):
                return top + (high-alpha)/(high-1.5)*205
            for tick in [20000,40000,60000,80000]:
                line(x(tick),top,x(tick),top+205)
                text(x(tick),top+227,str(tick//1000)+'k',15,'middle')
            for tick in [2,3,4,5,6]:
                if tick<=high:
                    line(left,y(tick),left+495,y(tick),'stroke="#758c9d" stroke-dasharray="6 5"' if tick==2 else 'stroke="#e3e9ee"')
                    text(left-11,y(tick)+5,tick,16,'end')
            line(left,top+205,left+495,top+205,'stroke="#8799a6"')
            for r in g.itertuples():
                name = r.uid.split('-',1)[1]
                px,py = x(r.test_ppl),y(r.weighted_alpha)
                anchor = 'end' if name in ('2Layers-33M','28M') and col==0 or name=='33M' and col==1 else 'start'
                dy = 5
                if name=='28M':
                    anchor,dy = ('start',-10) if col==0 else ('end',-7)
                if col==0 and name=='1Layer-21M' and scope=='K + Q' and method=='mle':
                    anchor,dy = 'start',19
                if col==0 and name=='8M' and scope=='Whole model':
                    anchor,dy = 'end',-5
                if col==0 and name=='2Layers-33M' and scope=='Whole model':
                    dy = -9
                if col==1 and name=='8M':
                    dy = -5
                if col==1 and name=='3M':
                    anchor,dy = 'end',4
                if col==1 and name=='1M':
                    dy = 12
                svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{color}" stroke="white" stroke-width="1"/>')
                text(px+(9 if anchor=='start' else -9),py+dy,labels.get(name,name),16,anchor,600,color)
        text(left+248,1266,'WikiText-2 test perplexity',19,'middle',600)
    text(580,1297,'L = transformer layers. The 21M and two-layer 33M entries share measured weights across groups.',17,'middle')
    svg.append('</g></svg>')
    (root/(method+'.svg')).write_text('\n'.join(svg)+'\n')
