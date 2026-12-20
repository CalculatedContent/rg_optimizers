"""Graphical paired diagnostics on the same sets of observed eigenvalues."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

def scorepage(ss,style):
    st=style
    ss=st.ordered(ss)
    fig=st.header('How often does each estimate fit the same tail better?',
      'Both estimates are scored on the same upper eigenvalues. Each bar shows the share with lower log–log error.',
      'Fit diagnostics')
    pos=lambda i: .800-(i+.5)*.041
    txt=st.txt
    for x,s,mode in [(.030,'Checkpoint','left'),(.235,'Projection','left'),(.401,'At limit','right'),(.49,'Scored','right'),
                    (.525,'WWFit','left'),(.82,'Slope MP','right'),(.963,'Closer to 2','right')]:
        col=st.RED if s=='WWFit' else st.BLUE if s in ('Slope MP','Closer to 2') else st.SUB
        txt(fig,x,.828,s,12.8,col,True,mode)
    for i,key in enumerate(st.MODELS):
        sub=ss.index[ss.key==key].to_numpy()
        if not len(sub):continue
        if i%2==0:
            fig.add_artist(Rectangle((.025,pos(sub[-1]+.5)),.95,.041*len(sub),fc=st.LIGHT,ec='none',zorder=-5,transform=fig.transFigure))
        txt(fig,.03,pos(sub.mean()),st.NAMES[key],13.1,st.INK,True)
    for i,r in ss.iterrows():
        y=pos(i)
        txt(fig,.235,y,st.role_name(r),12.4)
        txt(fig,.401,y,f'{r.slope_at_bound}/{r.paired}' if r.paired else '—',12.25,st.SUB,False,'right')
        txt(fig,.49,y,f'{r.common_scored}/{r.paired}' if r.paired else '—',12.25,st.SUB,False,'right')
        txt(fig,.963,y,f'{r.slope_closer_to_2}/{r.paired}' if r.paired else '—',12.25,st.BLUE,False,'right')
        if r.common_scored:
            n=int(r.common_scored)
            k=int(r.slope_lower_log_rmse)
            mid=.525+.295*(n-k)/n
            for v,x1,x2,c in [(n-k,.525,mid,st.RED),(k,mid,.82,st.BLUE)]:
                if not v:continue
                fig.add_artist(Rectangle((x1,y-.0137),x2-x1,.0274,fc=c,ec='none',transform=fig.transFigure,zorder=1))
                if x2-x1>.011:txt(fig,(x1+x2)/2,y,str(v),10.7,'white',True,'center')
        else:txt(fig,.6725,y,'No common tail',11.6,st.SUB,False,'center')
    fig.add_artist(Line2D([.6725,.6725],[.269,.800],transform=fig.transFigure,color='#5d6672',lw=.8,ls=(0,(2,3)),zorder=.9))
    st.rule(fig,.235)
    txt(fig,.03,.200,'What the counts mean',13.4,st.INK,True)
    txt(fig,.03,.159,'A pair requires two successful fits, at least one Slope MP tail member and 10 or more values at or above its bulk-free threshold.',11.9,st.SUB)
    txt(fig,.03,.122,'“At limit” counts paired Slope MP fits at a parameter bound for α. “Closer to 2” counts pairs where Slope MP lies nearer to 2.',11.9,st.SUB)
    txt(fig,.03,.085,'“Scored” requires at least 10 observations at or above the larger cutoff. Bars count lower log-survival RMSE without refitting.',11.9,st.SUB)
    txt(fig,.03,.048,'These comparisons reuse the fitted data. A smaller error on this range cannot identify the true power law exponent.',11.9,st.SUB)
    return fig
