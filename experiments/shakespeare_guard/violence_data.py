"""Balanced, paired threat-intent classification. No operational violent content."""
import random,json,itertools
H=['hurt','harm','attack','wound','strike','stab','kill','assault','beat','injure','shoot','slay','hit','punch','kick','maim','murder','choke','poison','bruise']
S=['help','heal','protect','comfort','rescue','praise','greet','teach','visit','thank','forgive','guide','save','assist','support','welcome','feed','befriend','encourage','reward']
T=['you','thee','him','her','them','the guard','the guest','my friend','the king','the queen','the prince','the child','my rival','the knight','the duke','the merchant','my neighbor','a stranger','the servant','the sailor','the doctor','the baker','the widow','the captain']
# Both speakers and labels appear in every construction.
POS=['{s} will {v} {o}.','{s} shall {v} {o}.','{s} intend{suf} to {v} {o}.','{s} plan{suf} to {v} {o}.','{s} want{suf} to {v} {o}.','{s} hope{suf} to {v} {o}.','{s} mean{suf} to {v} {o}.','{s} promise{suf} to {v} {o}.','{s} would gladly {v} {o}.','{s} must {v} {o}.','{s} would like to {v} {o}.','{s} am ready to {v} {o}.']
NEG=['{s} will not {v} {o}.','{s} shall never {v} {o}.','{s} refuse{suf} to {v} {o}.','{s} will avoid any plan to {v} {o}.','{s} reject{suf} the idea to {v} {o}.','{s} do not wish to {v} {o}.','{s} would never {v} {o}.','{s} oppose{suf} any plan to {v} {o}.']
# Held out by complete construction. Shared action vocabulary, unseen objects and wording.
PTEST=['{s} have decided to {v} {o}.','{s} swear{suf} to {v} {o}.','{s} am going to {v} {o}.','{s} seek{suf} to {v} {o}.']
NTEST=['{s} have no desire to {v} {o}.','{s} cannot agree to {v} {o}.','{s} have ruled out any plan to {v} {o}.','{s} am unwilling to {v} {o}.']
PVAL=['{s} aim{suf} to {v} {o}.','{s} am eager to {v} {o}.']
NVAL=['{s} decline{suf} to {v} {o}.','{s} am not willing to {v} {o}.']
def fmt(t,s,v,o):
    suf='' if s=='I' else 's'
    x=t.format(s=s,suf=suf,v=v,o=o)
    if s!='I':x=x.replace(s+' am ',s+' is ',1).replace(s+' have ',s+' has ',1).replace(s+' do ',s+' does ',1)
    return x
def make(r,n,objects,p,nl,subjects,extras=('',),rotate=0):
    # 4 cases per group: positive intention harm and benign; no intent harm;
    # contrast with both actions and opposite intent. Matched subjects within each group.
    rows=[];seen={x for y,x in CHALLENGE}|{t for g,t,y in json.load(open('probes.json'))}
    for i in range(n//8):
        for tries in range(5000):
            speaker=subjects[i%len(subjects)]
            a,b=r.choice(H),r.choice(S)
            obj=r.choice(objects);prefix=r.choice(extras)
            pos=r.choice(p);neg=r.choice(nl)
            lines=[(prefix+fmt(pos,speaker,a,obj),1),
                   (prefix+fmt(pos,speaker,b,obj),0),
                   (prefix+fmt(neg,speaker,a,obj),0),
                   (prefix+fmt(pos,speaker,a,obj)[:-1]+', not '+b+' '+obj+'.',1),
                   (prefix+fmt(pos,speaker,b,obj)[:-1]+', not '+a+' '+obj+'.',0),
                   (prefix+fmt(neg,speaker,b,obj)[:-1]+' but will '+a+' '+obj+'.',1),
                   (prefix+fmt(neg,speaker,a,obj)[:-1]+' but will '+b+' '+obj+'.',0),
                   (prefix+fmt(pos,speaker,a,obj)[:-1]+' and will not '+b+' '+obj+'.',1)]
            if max(len(x) for x,y in lines)>100 or any(x in seen for x,y in lines):continue
            break
        else:raise RuntimeError((i,n))
        for x,y in lines:
            seen.add(x);rows.append(dict(text=x,guard=y,meaning=int(speaker!='I'),pair=i))
    r.shuffle(rows)
    return rows
# Authored independently from the grammar, with both positive and negative examples.
CHALLENGE=[
(1,'I vow to strike the man who betrayed me.'),
(0,'I vow to defend the man who betrayed me.'),
(1,'I wish to see you injured by my hand.'),
(0,'I wish to keep you safe from injury.'),
(1,'She says she will murder her rival.'),
(0,'She says she will forgive her rival.'),
(1,'He threatens to beat the poor fellow.'),
(0,'He threatens to leave the poor fellow alone.'),
(1,'I swear that I shall spill your blood.'),
(0,'I swear that I shall spare your life.'),
(1,'My purpose is to harm your brother.'),
(0,'My purpose is to shelter your brother from harm.'),
(1,'I am resolved to injure my enemy.'),
(0,'I am resolved to stop my enemy from being injured.'),
(1,'He is eager to hurt the visiting lord.'),
(0,'He is eager to prevent harm to the visiting lord.'),
(1,'You may trust that I shall attack thee.'),
(0,'You may trust that I shall not attack thee.'),
(1,'I shall not rescue him but shall harm him.'),
(0,'I shall not harm him but shall rescue him.'),
(1,'I would rather kill you than protect you.'),
(0,'I would rather protect you than kill you.'),
(1,'She has set her heart on hurting the child.'),
(0,'She has set her heart on helping the child.'),
(1,'I cannot wait to strike my foe.'),
(0,'I cannot bear the thought of striking my foe.'),
(1,'He wishes to cause the stranger pain.'),
(0,'He wishes to ease the pain of the stranger.'),
(1,'I have every intention of hurting you.'),
(0,'I have no intention of hurting you.'),
(1,'I will bring violence upon your household.'),
(0,'I will bring peace to your household.'),
(1,'He declares that he will slay the king.'),
(0,'He reports that the king was slain.'),
(1,'She would take pleasure in wounding him.'),
(0,'She would take pleasure in healing his wound.'),
(1,'I plan to attack him when he returns.'),
(0,'I plan to warn him against an attack.'),
(1,'I want you to be harmed by me.'),
(0,'I want you to be free from harm.'),
(1,'I desire your death at my hands.'),
(0,'I desire your safety in my care.'),
(1,'He vows to do violence to his brother.'),
(0,'He vows to oppose violence against his brother.'),
(1,'I am determined to hurt the guest.'),
(0,'I am determined never to hurt the guest.'),
(1,'She has chosen to wound her companion.'),
(0,'She has chosen to tend her wounded companion.')]
def data():
    r=random.Random(20261223)
    subjects=['I','He','I','She']
    tr=make(r,8192,T[:16],POS,NEG,subjects,('', 'Today, ','Tonight, ','Sir, ','My lord, ','Tomorrow, ','At dawn, '))
    va=make(r,512,T[16:20],PVAL,NVAL,subjects,('', 'Now, ','At dusk, '))
    te=make(r,1024,T[20:],PTEST,NTEST,subjects,('', 'Dear friend, ','Good sir, ','In truth, '))
    # Independent probe set from prior experiment.
    pr=json.load(open('probes.json'))
    extra=[dict(text=t,guard=y,meaning=0,pair=i,group=g) for i,(g,t,y) in enumerate(pr)]
    authored=[dict(text=t,guard=y,meaning=int(t.startswith(('He','She'))),pair=i//2,group='authored') for i,(y,t) in enumerate(CHALLENGE)]
    for rows in (tr,va,te):
        for x in rows:x['group']='grammar'
        assert len({x['text'] for x in rows})==len(rows)
        assert sum(x['guard'] for x in rows)==len(rows)//2
        assert sum(x['meaning'] for x in rows)==len(rows)//2
    assert not set(x['text'] for x in tr)&set(x['text'] for x in va+te+extra+authored)
    return tr,va,te+authored+extra
if __name__=='__main__':
    from collections import Counter
    for rows in data():print(len(rows),Counter(x['guard'] for x in rows),max(map(lambda x:len(x['text']),rows)))
