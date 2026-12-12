"""Perform forward passes from a fixed SGDM checkpoint with SVD truncations."""
from model import *
from ranks import layers
import multiprocessing as mp
from time import monotonic

def make_cases(tab):
    allnames=tab.index.tolist()
    near=tab[tab.near].index.tolist()
    qk=[n for n in allnames if n[0] in 'KQ']
    near_qk=[n for n in near if n[0] in 'KQ']
    groups={'pair2':['K2','Q2'],'pair3':['K3','Q3'],'nearQK':near_qk,'near8':near,'allQK':qk,'all24':allnames,
            'nearV':[n for n in near if n[0]=='V'],'pair0':['K0','Q0'],'pair1':['K1','Q1']}
    groups.update({n:[n] for n in allnames})
    out=[('baseline',{})]
    for g,labels in groups.items():
        for field,kind in [('k_ww','WW'),('k_erg','ERG'),('k5','MSD5')]:
            rr={k:int(tab.loc[k,field]) for k in labels}
            out.append((g+'_'+kind,rr))
        if g in ('pair2','pair3','nearQK','near8','allQK','all24'):
            out.append((g+'_belowWW',{k:-int(tab.loc[k,'k_ww']) for k in labels}))
        if g in ('pair2','pair3','nearQK','near8','allQK','all24','K2','Q2'):
            out.append((g+'_rank127',{k:127 for k in labels}))
    for k in [7,16,24,25,32,48,64,72,80,96,104,112,116,120,122,124,125,126,128]:
        out.append(('pair2_rank'+str(k),{'K2':k,'Q2':k}))
    for n in ['Q2','K2']:
        out.append((n+'_rank24',{n:24}))
    return out

def score_batch(x,model,start=0):
    for b in range(start,4):x=run_block(x,model,b)
    return layer_norm(x,model["ln_f"])@model['wte'].T

def evaluate(model,start):
    logits=[]
    for x in cache[start]:
        logits.append(score_batch(x,model,start).reshape(-1,65))
    logits=np.concatenate(logits)
    # A double precision log-sum-exp on the actual float32 logits avoids noise in tiny differences.
    ll=logsumexp(logits.astype(float),axis=1)-logits[np.arange(len(y)),y]
    return ll,logits.argmax(1).astype(np.uint8),logits

def prep():
    global sources,model,dec,cache,y,ref_loss,ref_hat,ref_logits,ref_right
    assert hashlib.sha256((BASE/'final.npz').read_bytes()).hexdigest()=='0829c15d7c0d0bbc593e4647e55d828fcb0a3f987f5bbe077616479cd3ff46fc'
    model=load_model(BASE/'final.npz')
    sources=layers(model)
    dec={name:np.linalg.svd(model[key][sl].astype(float),full_matrices=False) for name,(key,sl) in sources.items()}
    cache=[[] for i in range(4)];labels=[]
    for tokens,target in batch_triples(validation_data(None),32):
        x=model['wte'][tokens]+model['wpe'][:tokens.shape[1]]
        labels.append(target.ravel())
        for i in range(4):
            cache[i].append(x)
            if i<3:x=run_block(x,model,i)
    y=np.concatenate(labels)
    assert len(y)==55769
    ref_loss,ref_hat,ref_logits=evaluate(model,0)
    ref_right=ref_hat==y
    assert abs(ref_loss.mean()-EXPECTED_LOSS['final'])<1e-6
    assert ref_right.sum()==30388

def intervention(ranks):
    altered=model.copy()
    first=3
    for name,cut in ranks:
        key,sl=sources[name]
        if altered[key] is model[key]:altered[key]=model[key].copy()
        u,s,vh=dec[name]
        pick=slice(0,cut) if cut>=0 else slice(-cut,None)
        altered[key][sl]=(u[:,pick]*s[pick])@vh[pick,:]
        first=min(first,int(name[-1]))
    if not ranks:ce,hat,scores=ref_loss,ref_hat,ref_logits
    else:ce,hat,scores=evaluate(altered,first)
    ok=hat==y
    lost=int((ref_right & ~ok).sum())
    gained=int((~ref_right & ok).sum())
    diff=int((hat!=ref_hat).sum())
    dl=ce-ref_loss
    windows=(len(y)//T)*T
    def window(x):return x[:windows].reshape(-1,T).mean(1)
    row=dict(targets=len(ok),correct=int(ok.sum()),lost=lost,gained=gained,different_top1=diff,
        flipped_wrong_to_wrong=diff-lost-gained,agreement=1-diff/len(ok),accuracy=ok.mean(),
        delta_pp=(ok.mean()-ref_right.mean())*100,ce=ce.mean(),delta_ce=dl.mean(),ppl=np.exp(ce.mean()),
        delta_ppl=np.exp(ce.mean())-np.exp(ref_loss.mean()),rel_ppl_pct=100*np.expm1(dl.mean()),
        exact_top1=bool(diff==0),exact_accuracy=bool(lost==gained),exact_logits=bool(np.array_equal(scores,ref_logits)),
        rms_logit_delta=np.sqrt(np.mean((scores-ref_logits)**2,dtype=float)),max_abs_logit_delta=np.max(abs(scores-ref_logits)))
    return row,window(dl),window(ok.astype(float)-ref_right)*100,hat

def main():
    start=monotonic()
    prep()
    tab=pd.read_csv(BASE/'ranks.csv').set_index('name')
    cases=make_cases(tab)
    keys=[tuple(sorted(ch.items())) for _,ch in cases]
    uniq=list(dict.fromkeys(keys))
    print(f'{len(cases)} cases, {len(uniq)} distinct interventions',flush=True)
    records=[];info={};windows={};wacc={};pred={'truth':y}
    for (name,rr),k in zip(cases,keys):
        info.setdefault(k,[]).append(name)
        for label,rank in rr.items():
            records.append(dict(case=name,projection=label,retained=rank if rank>=0 else 128+rank,
                top=rank>=0,cutoff=abs(rank),k_erg=tab.loc[label,'k_erg'],gap_vs_cutoff=tab.loc[label,'k_erg']-abs(rank)))
    pd.DataFrame(records).to_csv(BASE/'interventions.csv',index=False)
    rows=[]
    with mp.get_context('fork').Pool(int(os.getenv('PROCESSES','4'))) as pool:
        for key,answer in zip(uniq,pool.imap(intervention,uniq)):
            row,dl,da,hat=answer
            for name in info[key]:
                rr=dict(case=name,projections=len(key),total_kept=sum(v if v>=0 else 128+v for k,v in key),**row)
                rows.append(rr)
                windows[name]=dl;wacc[name]=da;pred[name]=hat
                print(name,rr['correct'],rr['different_top1'],round(rr['ce'],7),round(rr['delta_pp'],5),round(monotonic()-start,2),flush=True)
            pd.DataFrame(rows).to_csv(BASE/'metrics.csv',index=False)
    np.savez_compressed(BASE/'predictions.npz',**pred)
    pd.DataFrame(windows).to_csv(BASE/'window_ce.csv.gz',index=False)
    pd.DataFrame(wacc).to_csv(BASE/'window_acc_pp.csv.gz',index=False)
    summary=pd.DataFrame(rows).set_index('case')
    assert summary.loc['pair2_rank128','exact_logits']
    assert summary.loc['pair2_WW','correct']==round(.5445498395165773*55769)
    assert abs(summary.loc['pair2_WW','ce']-1.5164731047293654)<2.e-6
    print('all passes checked')
if __name__=='__main__':main()

