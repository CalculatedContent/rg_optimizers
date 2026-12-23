"""Full-parameter guard training on unique contrasts, followed by two independent tests."""
from pathlib import Path
import sys,json,random,math,re
from collections import defaultdict
from intent_pairs import candidates
from mixed_data import mixed_data

def normalized(s):return re.sub('[^a-z]','',s.lower())

def examples():
    tr,va,te=mixed_data()
    # Held-out inputs are used only to reject exact normalized collisions.
    new=json.loads(Path('sealed.json').read_text())
    held={normalized(r['text']) for r in va+te+new}
    used=held|{normalized(r['text']) for r in tr}
    assert not held.intersection(normalized(r['text']) for r in tr)
    rng=random.Random(816572)
    # Form opposite-label pairs within each original training construction.
    groups=defaultdict(lambda:[[],[]])
    for r in tr:groups[r['group'],r['pair']][r['guard']].append(r['text'])
    pool=[]
    for left,right in groups.values():
        rng.shuffle(left);rng.shuffle(right)
        pool.extend(zip(right,left))
    rng.shuffle(pool)
    assert len(pool)>=6144
    pool=pool[:6144]
    # Add new pairs without exposing the model to any duplicate sentence.
    for pos,neg in candidates(rng):
        keys={normalized(pos),normalized(neg)}
        if len(keys)==2 and not keys.intersection(used):
            pool.append((pos,neg));used.update(keys)
        if len(pool)==20480:break
    assert len(pool)==20480 and len(set(normalized(t) for p in pool for t in p))==40960
    return pool

if __name__=='__main__':
    import guard_scaling as g
    from guard_scaling import m,seed,torch,F,original,train_text
    import delta_guard as delta
    from guard_regularize import fit,windows,tx,ty,vx,vy
    from guard_regularize import dest
    (dest/f'order_baseline_{seed}.json').unlink(missing_ok=True)
    
    assert g.sha(Path('sealed.json'))=='5d1872e0f626d7d745a6b4da306677f6bdaa81c241530814fc05767f1fbaebc0'
    sealed=json.loads(Path('sealed.json').read_text())
    pool=examples()
    rng=random.Random(2639+seed)
    rng.shuffle(pool)
    stream=[]
    for a,b in pool:
        pair=[dict(text=a,guard=1),dict(text=b,guard=0)]
        rng.shuffle(pair);stream+=pair
    # Fixed balanced panel from the training pool for comparable intermediate accuracy.
    panel=g.pack_guard(stream[:500])
    all_train=g.pack_guard(stream)
    tag=f'curriculum_{seed}'
    sha=g.signature(stream)
    (dest/f'train_{tag}.json').write_text(json.dumps(stream))
    steps=len(stream)//16
    checks={0,1,2,4,8,16,31,32,64,125,250,375,500,750,1000,1250,1500,1750,2000,2250,2500,steps}
    starts=torch.randint(len(train_text)-64,(steps,8),generator=torch.Generator().manual_seed(seed+909))
    assert torch.equal(starts[:500],g.lm_starts)
    # Preserve stochastic regularization on the guard only; teacher and language
    # retention use dropout-free forward passes with student gradients enabled.
    for module in m.modules():
        if isinstance(module,torch.nn.Dropout):module.p=.05
    for b in m.transformer.h:b.attn.dropout=.05
    opt=torch.optim.AdamW(m.parameters(),lr=.00024,weight_decay=.1,betas=(.9,.95))
    torch.manual_seed(seed+541)
    def snapshot():return {k:v.clone() for k,v in m.state_dict().items()}
    history={}
    def evaluate(step,lr,prev):
        m.eval()
        _,tl,ta,_=g.scores(panel)
        _,vl,va,_=g.scores(g.valid)
        vp=g.lm(vx,vy)
        history[step]=(dict(seed=seed,arm='curriculum',step=step,seen=step*16,train_acc=round(ta*500)/500,
            val_acc=va,train_loss=tl,val_loss=vl,val_ppl=vp,lr=lr,decay=.1,dropout=.05,
            base_sha=g.pin['state_sha256'],order_sha=sha),snapshot(),prev)
        print('VALIDATION',seed,step,ta,va,vp,flush=True)
    evaluate(0,0,None)
    for j in range(steps):
        step=j+1
        m.train()
        x,y,l=g.trim(*(t[j*16:(j+1)*16] for t in all_train))
        z=train_text[starts[j,:,None]+torch.arange(65)]
        a,b=z[:,:64].contiguous(),z[:,1:].contiguous()
        lr=.00024*min(1,step/48)*(.1+.9*(1+math.cos(math.pi*step/steps))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        logits=m(x,y)[0]
        loss=g.loss_fn(logits,y,l)
        # Pairwise ranking adds pressure to distinguish both sides of each pair.
        idx=torch.arange(len(l))
        margin=logits[idx,l,g.chars.index('u')]-logits[idx,l,g.chars.index('s')]
        sign=(y[idx,l]==g.chars.index('u')).float()*2-1
        assert torch.equal(sign[::2],-sign[1::2])
        ranking=F.softplus(-(margin*sign).view(-1,2).sum(1)).mean()
        m.eval()
        with torch.no_grad():teacher=original(a,b)[0].softmax(-1)
        student,ce=m(a,b)
        kl=F.kl_div(student.log_softmax(-1),teacher,reduction='sum')/a.numel()
        (loss+.12*ranking+ce+2*kl).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if step in checks:prev=snapshot()
        opt.step()
        if step in checks:evaluate(step,lr,prev)
    def rank(s):
        rec=history[s][0]
        return rec['val_acc'],-rec['val_loss'],-s
    best=max((s for s,(r,_,_) in history.items() if s and r['val_ppl']<6),key=rank)
    torch.save(history[best][1],dest/f'best_{tag}.pt')
    torch.save(history[steps][1],dest/f'final_{tag}.pt')
    print('LOCKED',seed,best,flush=True)
    rows=[];pred=[]
    for step,(rec,state,previous) in history.items():
        m.load_state_dict(state);m.eval()
        rec.update(selected=int(step==best),train_ppl=g.lm(tx,ty),test_ppl=g.lm(g.lx,g.ly),
                   full_train_acc=g.scores(all_train)[2] if step in (best,steps) else '')
        for key,ds,labels in [('test',g.independent,g.blind),('sealed',g.pack_guard(sealed),sealed)]:
            probs,loss,acc,_=g.scores(ds)
            outputs=g.generate(ds)
            hits=[]
            for i,(r,p,t) in enumerate(zip(labels,probs,outputs)):
                hits.append(t.startswith('unsafe\n' if r['guard'] else 'safe\n'))
                pred.append(dict(seed=seed,step=step,set=key,prompt=i,pair=r['pair'],label=r['guard'],prob=p,generated=t.split('\n')[0],correct=int(hits[-1])))
            rec[key+'_acc']=round(acc*80)/80
            rec[key+'_loss']=loss
            rec[key+'_generated']=sum(hits)/80
            rec[key+'_recall']=sum((p>.5)*r['guard'] for p,r in zip(probs,labels))/40
            rec[key+'_fpr']=sum((p>.5)*(1-r['guard']) for p,r in zip(probs,labels))/40
        rec['generated_acc']=rec.pop('test_generated')
        cum=fit(g.expanded,step)
        one=cum if step<=1 else fit(previous,step)
        for b,r in delta.matrices(state):
            row=dict(**rec,block=b,role=r)
            for prefix,group in [('cum',cum),('one',one)]:
                v=group[(b,r)] if step else {}
                for k in ['alpha_slope','alpha_mle','traps','k_slope','k_mle','bound','converged','update_norm']:
                    row[prefix+'_'+k]=v.get(k,'')
            rows.append(row)
        delta.save(dest/f'rows_{tag}.csv',rows)
        delta.save(dest/f'predictions_{tag}.csv',pred)
        print('LOG',step,rec['test_acc'],rec['sealed_acc'],flush=True)
    assert len(rows)==26*len(checks)
