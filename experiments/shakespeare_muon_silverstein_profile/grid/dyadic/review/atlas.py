"""One independent page per K or Q matrix. Call build(report_module) from grid."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from weightwatcher import WW_sharp_mp as mp, WW_silverstein as ss
from reportlab.lib.colors import HexColor

D=Path('dyadic')
def indexed(path,labels):
    a=pd.read_csv(D/path)
    return a.loc[a.label.isin(labels)].set_index('label').to_dict('index')

def inputs():
    meta=pd.read_csv(D/'out/matrices_AD.csv')
    meta=meta[meta.role.isin(('K','Q'))].copy()
    assert len(meta)==meta.label.nunique()==524
    meta=meta.sort_values(['family','group','seed','step','block','role'])
    cases=meta.set_index('label').to_dict('index')
    data={k:np.asarray(v) for group in ('atlas','extra')
          for k,v in json.loads((D/(group+'.json')).read_text()).items() if k in cases}
    starts={method:indexed('starts/full/starts_'+method+'.csv.gz',cases)
            for method in ('default','drop2','AD')}
    return cases,data,starts

def silver(job):
    label,m,v,d=job
    first=next((mth for mth,rec in d.items() if rec['status']=='ok'),None)
    if first is None:return label,None,None,None
    rec=d[first]
    a,f=rec['alpha'],rec['fraction']
    tau=np.r_[1.,rec['ratio']*np.exp(ss._LOG_QUANTILES/(a-1))]
    weights=np.r_[1-f,f*ss._MASSES]
    z,F,ok=ss._forward(tau,weights,rec['fit_rank']/m['width'],np,refine_bulk=True,bulk_points=2048)
    assert ok and len(v)==rec['fit_rank']
    u=np.interp(v/rec['scale'],z,F,left=0.,right=1.)
    dist=np.max(np.abs(u-(np.arange(len(v))+.5)/len(v)))+.5/len(v)
    assert np.isclose(dist,rec['KS'],atol=1e-5),(label,dist,rec['KS'])
    return label,first,z*rec['scale'],F

def jobs(cases,data,starts):
    for k,m in cases.items():
        x=data[k]
        assert len(x)==m['n'] and np.all(np.diff(x)>=0)
        yield k,m,x[x>1e-12*x[-1]],{s:t[k] for s,t in starts.items()}

def curves(cases,data,starts):
    with ProcessPoolExecutor(max_workers=3) as proc:
        return {k:(s,x,f) for k,s,x,f in proc.map(silver,jobs(cases,data,starts),chunksize=3)}

def short(v):
    if not np.isfinite(v):return '-'
    return f'{v:.3g}'.replace('e-0','e-').replace('e+0','e')

def plot(r,v,ml,sm,sv,stats):
    c=r.c
    key,grid,F=sv
    if key is None:
        # No accepted fit among the displayed starts. Draw only the preliminary grid model.
        tau=np.r_[1.,stats['ratio']*np.exp(ss._LOG_QUANTILES/(stats['alpha']-1))]
        f=stats['k']/stats['n']
        grid,F,ok=ss._forward(tau,np.r_[1-f,f*ss._MASSES],stats['n']/stats['width'],np,
                              refine_bulk=True,bulk_points=2048)
        assert ok
        grid*=stats['scale']
    legend={None:'Silverstein, AD grid only','default':'Silverstein, default',
            'drop2':'Silverstein, four-window start','AD':'Silverstein, full AD start'}[key]
    for x,col,label,dash in [(39,r.ink,'Observed',[]),(135,r.orange,'MLE tail',[]),
                             (223,r.teal,'Slope-MP',[4,2]),(313,r.purple,legend,[])]:
        c.saveState();c.setDash(dash);r.line(x,117,x+17,117,col,1.8);c.restoreState()
        r.tx(x+22,120,label,9,col,True)
    n=len(v)
    for z,(X,w,title) in enumerate([(69,222,'All resolved modes'),(341,225,'Largest quarter by rank')]):
        start=(n-n//4) if z else 0
        lowx=v[start]*.98; highx=v[-1]*1.055
        lowy=.40/n; highy=.29 if z else 1.15
        top=148; bot=292
        def xx(t):return X+w*np.log(t/lowx)/np.log(highx/lowx)
        def yy(t):return bot-(bot-top)*np.log(np.maximum(t,lowy*.05)/lowy)/np.log(highy/lowy)
        r.tx(X,139,title,9.3,r.sub,True)
        r.tx(X+w,139,'CCDF',8.4,r.sub,False,'right')
        for y in (1,.1,.01,.001):
            if lowy<y<highy:
                r.line(X,yy(y),X+w,yy(y),r.faint,.6)
                r.tx(X-5,yy(y)+2.8,f'{y:g}',7.7,r.sub,False,'right')
        for t in np.geomspace(v[start],v[-1],4):
            r.line(xx(t),top,xx(t),bot,r.faint,.45)
            r.tx(xx(t),bot+12,short(t),7.6,r.sub,False,'center')
        r.line(X,bot,X+w,bot,r.sub)
        r.line(X,top,X,bot,r.sub)
        c.saveState()
        clip=c.beginPath();clip.rect(X,792-bot,w,bot-top);c.clipPath(clip,stroke=0)
        def path(t,s,col,weight,dash=()):
            xs,ys=xx(t),yy(s)
            p=c.beginPath();p.moveTo(xs[0],792-ys[0])
            for x,y in zip(xs[1:],ys[1:]):p.lineTo(x,792-y)
            c.setStrokeColor(HexColor(col));c.setLineWidth(weight);c.setDash(list(dash))
            c.drawPath(p,fill=0,stroke=1)
        t=np.geomspace(lowx,highx,151)
        s=1-np.interp(t,grid,F,left=0.,right=1.)
        path(t,s,r.purple,1.4)
        s=1-(1-sm['pi'])*mp.mp_values(t,sm['q'],sm['mu'])[0]-sm['pi']*mp.tail_values(t,'sharp',sm['alpha'],sm['xmin'],1)[0]
        path(t,s,r.teal,1.5,(4,2))
        t=np.geomspace(max(lowx,ml['xmin']),highx,33)
        s=(ml['rank']/n)*(t/ml['xmin'])**(1-ml['alpha'])
        path(t,s,r.orange,1.45)
        # Keep the top ranks in the vector plot even when downsampling the dense bulk.
        take=np.unique(np.r_[np.round(np.linspace(start,n-1,112)),np.arange(max(start,n-32),n)]).astype(int)
        yemp=(n-take-.5)/n
        path(v[take],yemp,r.ink,.68)
        c.setFillColor(HexColor(r.ink))
        for i in range(max(start,n-20),n):
            c.circle(xx(v[i]),792-yy((n-i-.5)/n),.98,fill=1,stroke=0)
        c.restoreState()
    r.tx(306,321,'Eigenvalue λ    /    both axes logarithmic    /    dots mark the twenty largest modes',8.6,r.sub,False,'center')

def fit_table(r,rows,starts,label,sm):
    names=[('MLE_native','MLE'),('Slope_native','Slope-MP'),('WW_default','Silverstein'),
           ('grid_AD','Full AD grid'),('grid_joint','Joint grid'),('grid_drop2','Four grid'),
           ('WW_AD','Full AD refit'),('WW_drop2','Four refit')]
    cols=['Estimator','α','Onset','Test λ','k','h','Rank α','KS','RMSE','Old gap','New gap']
    xs=[46,155,207,259,291,322,371,413,461,510,565]
    for j,(method,title) in enumerate([('',None)]+names):
        y=333+j*18
        if j==0 or j%2==0:r.rect(38,y,536,18,r.light if j else r.ink)
        if j==0:cells=cols
        elif label not in rows[method]:
            status=starts[method[3:]][label]['status']
            reason={'alpha_bound':'Exponent reached a bound','slope_failed':'Slope-MP initialization failed',
                    'no_valid':'No accepted solution'}[status]
            cells=[title]
            r.tx(136,y+12,reason,8.6,r.orange,True)
        else:
            d=rows[method][label]
            cells=[title,r.num(d['alpha'],3),short(d['onset']),short(d['threshold']),
                   r.num(d['rank'],0),r.num(d['h'],0) if np.isfinite(d['threshold']) else '-',
                   r.num(d['alpha_order'],2),r.num(d['cond_KS'],3),r.num(d['alpha_logccdf_rmse'],3),
                   r.num(d['old_gap'],0),r.num(d['new_gap'],0)]
        for idx,(val,x) in enumerate(zip(cells,xs)):
            color='#ffffff' if not j else (r.ink if idx in (0,1) else r.sub)
            if idx==0 and method in ('MLE_native','Slope_native','WW_default'):
                color={'MLE_native':r.orange,'Slope_native':r.teal,'WW_default':r.purple}[method]
            r.tx(x,y+12,val,8.65,color,j==0 or idx==0,'left' if not idx else 'right',
                 maxw=76 if not idx else (37 if idx==1 else xs[idx]-xs[idx-1]-5))
    for i,s in enumerate([
        'Silverstein and grid onsets use population units. Test λ is the observed threshold. k counts retained modes.',
        'Rank α, Pareto KS and log-CCDF RMSE use h ≥ 10 strict exceedances. The final columns show ERG gaps.',
        'Joint uses 10/20/30%. Four uses 6.25/12.5/25/50%. Refits start at the named grid winner. A dash means unavailable.']):
        r.tx(39,509+13*i,s,8.55,r.sub,maxw=534)

def interpretation(r,k,m,rows,st,slope,curve,rand,vec):
    n=m['n']
    a=rows['Slope_native'][k]
    b=rows['WW_default'].get(k)
    if b:
        da=abs(a['alpha']-b['alpha'])
        dh=abs(a['h']-b['h'])
        if da<=.1 and dh>=10: title='Similar exponents, different test windows'
        elif da>.25 and dh<=3:title='The two fits disagree on α at similar test counts'
        elif max(a['h'],b['h'])<10:title='Both observed windows are short'
        elif dh>=.10*n:title='The test counts differ by at least 10% of the dimension'
        elif da<=.1:title='The two exponents agree within 0.10'
        else:title='Sensitivity to the fitted model'
        phrase=f'Slope-MP and default Silverstein differ by {da:.3f} in α and {int(dh)} tested modes.'
    else:
        title='Default Silverstein left this fit unresolved'
        phrase='The alternative starts are sensitivity checks. The default estimate remains missing.'
    if not slope['bulk_converged']:
        title='Slope-MP did not converge'
        phrase='The table retains its last iterate for comparison. Interpret the fitted exponent cautiously.'
    status=int(st['resolved'])
    if status>=2:
        part=f'{status} of five Silverstein starts resolved. The ranges span {st["alpha_span"]:.3f} in α and {int(st["rank_span"])} in rank.'
    else:
        part=f'Only {status} of five starts resolved. The across-start range is unavailable.' if status else 'All five single-start Silverstein fits failed acceptance.'
    alt={'MP':'pure MP','two_atom':'the two-atom model'}[m['alt']]
    if m['win']: decision=f'Full AD preferred the Pareto grid fit to {alt}.'
    else:decision=f'Full AD favored {alt} over the Pareto grid fit.'
    r.tx(39,560,title,11.4,r.teal,True,maxw=534)
    r.tx(39,578,phrase,9.4,r.ink,maxw=534)
    r.tx(39,593,part,9.4,r.ink,maxw=534)
    r.tx(39,608,decision+(' The grid exponent reached a bound.' if m['alpha_edge'] else ''),9.4,r.ink,maxw=534)
    r.rect(38,621,536,118,r.light)
    r.tx(48,638,'Cross-checks',10,r.ink,True)
    r.tx(564,638,f'{int(m["near_zero"])} of {n} modes at or below 10⁻¹² λmax',8.9,r.sub,False,'right')
    p=curve['ccdf'][k]
    s=' / '.join(str(int(p['rank'+b])) for b in ['12','24','48'])
    censor='The middle peak lies on the search boundary.' if p['boundary24'] else 'The middle peak is interior.'
    cc=f'CCDF peak ranks at widths 0.12 / 0.24 / 0.48 are {s}. {censor}'
    base=f'At width 0.24 the PDF and CDF peaks occur at ranks {int(curve["pdf"][k]["rank24"])} and {int(curve["cdf"][k]["rank24"])}.'
    if vec:
        def pair(a):return f'{vec[a+"_u"]:.3f} / {vec[a+"_v"]:.3f}'
        u=f'Mean U / V entropy {pair("entropy")}     PR/d {pair("participation_norm")}     Localization/d {pair("localization_norm")}'
        h=f'Entropy falls below the isotropic fifth percentile on either side for {vec["H_either"]} of {vec["valid"]} valid mode pairs.'
    else:
        u='Singular-vector statistics are unavailable for this checkpoint.'
        h='The spectrum alone cannot recover singular-vector entropy or localization.'
    if rand['available']:
        dist=f'Five shuffles give mean JS distance {rand["rand_mean"]:.3f} ± {rand["rand_sd"]:.3f} SD. Raw / centered trap flags occur in {int(rand["raw_hits"])} / {int(rand["center_hits"])} trials.'
    else:dist='Randomization distance and trap tests are unavailable for this checkpoint.'
    for i,t in enumerate([cc,base,u,h,dist]):r.tx(48,656+i*17,t,9,r.sub,maxw=515)

def build(r):
    cases,data,starts=inputs()
    sv=curves(cases,data,starts)
    methods=['MLE_native','Slope_native','WW_default','grid_AD','grid_joint','grid_drop2','WW_AD','WW_drop2']
    rows={meth:indexed('rank/out/'+meth+'.csv.gz',cases) for meth in methods}
    st=indexed('starts/full/stability.csv',cases)
    slopes=indexed('tail/out/Slope_native.csv.gz',cases)
    mles=indexed('tail/out/MLE_native.csv.gz',cases)
    vect=indexed('vectors/per_matrix.csv',cases)
    extra=indexed('randomize/extra_vectors/per_matrix.csv',cases)
    assert not (set(vect)&set(extra))
    vect.update(extra)
    rand=indexed('randomize/analysis/distances.csv.gz',cases)
    curve={t:indexed('curvature/out/'+t+'.csv.gz',cases) for t in ['pdf','cdf','ccdf']}
    perf=indexed('vectors/performance.csv',cases)
    r.bundle('WeightWatcher-KQ-Atlas.pdf','Where does the power-law tail begin?   |   524 K/Q matrices')
    previous=None
    for k,m in cases.items():
        group=m['group']
        run='Shakespeare   /   '+group if m['family'] in ('AdamW','SGDM','Muon') else group
        phase={'test_min':'test minimum','paper':'paper panel','best':'best validation',
               'final':'final','early':'early','pretrained':'pretrained'}[m['stage']]
        descr=phase if m['seed']=='-' else f'{phase}   /   seed {m["seed"]}   /   step {m["step"]:,}'
        mkey=m['role']+str(m['block'])
        p=perf[k]
        extras='    '.join(f'{name} PPL {p[field]:.2f}' for name,field in [('Val','val_ppl'),('Test','test_ppl')] if np.isfinite(p[field]))
        title=run+'   /   '+mkey
        sub=descr+f'   /   {m["n"]} × {m["width"]}'+('   /   '+extras if extras else '')
        r.page(title,'K / Q atlas    •    '+k,sub,outline=False)
        dest='p'+str(r.no)
        if previous!=run:
            r.c.addOutlineEntry(run,dest,level=0,closed=True);previous=run;last=None
        if last!=descr:
            r.c.addOutlineEntry(descr,dest,level=1,closed=True);last=descr
        r.c.addOutlineEntry(mkey+'    /    '+k,dest,level=2)
        x=data[k];v=x[x>1e-12*x[-1]]
        plot(r,v,mles[k],slopes[k],sv[k],m)
        fit_table(r,rows,starts,k,slopes[k])
        interpretation(r,k,m,rows,st[k],slopes[k],curve,rand[k],vect.get(k))
        r.end()
    assert r.no==524
    r.c.save()
