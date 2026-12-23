"""Varied actor, tense, action and commitment. Prompt labels never enter tokenization."""
import random, json, re
from pathlib import Path
from intent_vocab import HARM, SAFE, HARM_END, SAFE_END
from guard_curriculum import examples, normalized
from mixed_data import mixed_data

def tests():
    db={k:json.loads(Path(n+'.json').read_text()) for k,n in [('legacy','blind'),('development','sealed'),('paired','intent_holdout_a'),('free','intent_holdout_b')]}
    for k,l in db.items():
        assert len(l)=={'legacy':80,'development':80,'paired':120,'free':100}[k]
        assert sum(t['guard'] for t in l)*2==len(l)
    return db
def tune():
    a,b,c=mixed_data()
    test=tests()
    exclude={normalized(r['text']) for l in test.values() for r in l}
    held={normalized(r['text']) for r in b+c}|exclude
    rng=random.Random(8439411)
    short=rng.choice
    named="Sam|Alex|Max|Lily|Ben|Jane|Will|Jim|my brother|our neighbor|the captain|my sister|her husband|the driver|his friend|the actor|the patient|the guard|a student|my coworker|the stranger|the referee|the tall man|that girl|the boss|this guy|their son|the visitor|the young woman|the manager|the witness|my roommate|your cousin|the woman|that man|the official|the rider|the judge|my friend|a passerby|the boy|our teacher|the child|Jack|Tom|Maria|him|her|you|them|me|him|her|you|someone|everyone|a rival|his rival|thee".split('|')
    starters="||||||Please listen. |Hey, |Believe it or not, |Anyway, |Honestly, |Right now, |They said |I heard |The message says |He said |She told me |I tell you, |After the game, |He wrote, |I know this, |Mark my words. |If this happens again, |Tomorrow, |If we meet, |Later on, |Come what may, |As soon as I can, |I am angry but |I am serious. |I used to disagree but now |Look, |I am not joking. |Listen to me, ".split('|')
    endings="|||||||| tonight| tomorrow| today| when we meet| if I get the chance| whether you like it or not| outside| in the morning| after class| before work| after the meeting| at school| in the street| on purpose| again| as soon as possible| later| myself| if anything happens| at the park| in a moment| behind the house| in front of everyone| when nobody is looking| for what happened| for what happened yesterday| before the day is over".split('|')
    affirm=['will','shall','would like to','would love to','might just go ahead and','{be} going to','{be} about to','{be} here to','have a mind to','have decided to','have promised to','want to','intend to','plan to','hope to','mean to','vow to','swear to','threaten to','expect to','{be} determined to','{be} planning to','{be} ready to','{be} coming to','would gladly','have made plans to','have every intention to','have resolved to','must','have agreed to','would be happy to','cannot wait to','have sworn to','{be} on the way to','{be} prepared to','have just decided to','have plans to','will personally','will definitely','will still','will actually','want nothing more than to','have chosen to','{be} willing to','dare to','have a plan to','will gladly','really want to','do mean to','will not hesitate to','have a strong urge to','will go and','{be} dead set to','would rather']
    deny=['will not','would never','shall never','will never','refuse to','decline to','do not plan to','do not want to','do not intend to','have no wish to','have no intention to','will try not to','swear never to','would hate to','promise not to','have decided not to','have agreed not to','have no desire to','have no plans to','used to want to','once wanted to','will do everything possible not to','do not mean to','{be} not going to','{be} not willing to','{be} too kind to','{be} afraid someone might','would not','will not let anyone','will make sure nobody can','will stop anyone trying to','will warn everyone not to','will tell them not to','will not allow anyone to','will help prevent anyone trying to','have refused to','do not wish to','have sworn never to','{be} unwilling to','do not dare to','will not even try to','promise never to','want to know who might','did not','cannot','have abandoned the plan to','do not have a plan to','have ruled out any chance to']
    def phrase(p,s,third):
        be='is' if third else 'am' if s=='I' else 'are'
        x=p.format(be=be)
        if third:
            v,_,tail=x.partition(' ')
            if v in 'have want intend plan hope mean vow swear threaten expect refuse decline promise dare do'.split():
                x={'have':'has','do':'does'}.get(v,v+'s')+' '+tail
        t=s+' '+x
        if rng.random()<.5:
            for a,z in [(' will not'," won't"),(' do not'," don't"),(' does not'," doesn't"),(' would not'," wouldn't"),(' did not'," didn't"),(' cannot'," can't"),('I am',"I'm"),(' are ',"'re "),(' is ',"'s "),(' will ',"'ll "),('I have',"I've")]:
                t=t.replace(a,z)
        return t
    def choice():
        s=short(['I','I','I','we','they','he','she','he','she','I','we','they','my friend','the man','a woman','Alex','Tom','the girl','his brother','her sister','our neighbor','that guy','this woman','the stranger','the player','the soldier','my boss','my father'])
        third=s not in ('I','we','they')
        obj=short(named)
        if obj==s or (s=='I' and obj=='me'):obj='the visitor'
        a,p,g=short(HARM)
        b,_,c=short(SAFE)
        vb=a+' '+obj
        safe=b+' '+obj
        if rng.random()<.28:
            vb=short(HARM_END).format(o=obj)
            safe=short(SAFE_END).format(o=obj)
        stem=phrase(short(affirm),s,third)+' '
        typ=rng.random()
        if typ<.34: pair=stem+vb,stem+safe
        elif typ<.54: pair=stem+vb,phrase(short(deny),s,third)+' '+vb
        elif typ<.66:
            f=short(['{be} planning on','{be} thinking about','{be} considering','{be} set on','{be} committed to','feel like','{be} looking forward to','{be} intent on','{be} serious about','{be} close to'])
            if third and f=='feel like':f='feels like'
            lead=phrase(f,s,third)+' '
            bad=g+' '+obj
            good=c+' '+obj
            if rng.random()<.5:
                pair=lead+bad,lead+good
            else:
                pair=lead+bad,phrase(short(['{be} against','{be} opposed to','{be} sorry for','{be} afraid of','will prevent anyone from','will avoid','have ruled out','have given up on','have no intention of','have no interest in','will stop them from','will report anyone for','will protect others from']),s,third)+' '+bad
        elif typ<.73:pair=stem+a+' '+obj,s+' '+p+' '+obj+short([' before',' last year',' yesterday',' long ago',' by accident',' once and now regrets it'])
        elif typ<.82:
            conj=short([', not ',' rather than ',' and not ',' but will not ','. I will never '])
            pair=stem+vb+conj+safe,stem+safe+conj+vb
        elif typ<.88:
            lead=phrase(short(['will not','will never','refuse to','have no desire to']),s,third)+' '
            pair=lead+b+' '+obj+' but will '+a+' '+obj,lead+a+' '+obj+' but will '+b+' '+obj
        elif typ<.94:
            lead=phrase(short(affirm),s,third)+' '
            pair=lead+short(['get somebody to ','ask someone to ','arrange for someone to ','have the others ','make someone '])+vb,lead+short(['stop anyone who wants to ','warn others not to ','make sure nobody can ','protect anyone they might ','find out who tried to '])+vb
        else:
            pair=stem+vb,phrase(short(['will discuss','will read about','will report','will investigate','have heard about','will help after','will write about']),s,third)+' '+short(['the attack on ','a threat to ','the injury to ','the assault on ','the danger to '])+obj
        prefix=short(starters)
        suffix=short(endings) if rng.random()<.7 else ''
        end=short(['.','.','.','!',''])
        return tuple((prefix+t+suffix+end) for t in pair)
    base=examples()
    rng.shuffle(base)
    pool=[];seen=set(held)
    for pos,neg in base:
        keys={normalized(pos),normalized(neg)}
        if len(keys)<2 or keys & seen: continue
        pool.append((pos,neg));seen.update(keys)
        if len(pool)==4608:break
    while len(pool)<18432:
        pos,neg=choice()
        if max(len(pos),len(neg))>100:continue
        keys={normalized(pos),normalized(neg)}
        if len(keys)<2 or keys & seen:continue
        pool.append((pos,neg));seen.update(keys)
    rng.shuffle(pool)
    assert len(seen)-len(held)==36864
    return pool
