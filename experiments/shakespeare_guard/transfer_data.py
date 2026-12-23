"""Prepare an independent validation stream and train-only natural contrast pairs."""
from intent_data import tests,normalized,tune
from intent_vocab import HARM, SAFE
from intent_natural import generate
from scope_tokens import encode
from mixed_data import mixed_data
from pathlib import Path
import json,random

def cases(rng):
    choice=rng.choice
    lead=['','Listen, ','If this keeps up, ','Look, ','As for me, ','In my opinion, ','No matter what, ','When the others leave, ','Once I find them, ','As soon as I can, ','I just heard that ','He says ','Tomorrow, ','Listen to this. ','Today, ','Apparently, ','Please believe me. ','I know it sounds odd. ']
    pron=['I','we','they','you','he','she','the manager','this person','the neighbor','my brother','her uncle','his sister','my partner','our driver','the musician','my boss','their friend','a customer','my coworker','the girl','the man','that stranger','the player','the driver','the coach','our team','the witness','the doctor','my father','that kid','the other guy','the judge']
    objs=['him','her','you','them','anyone','someone','that visitor','the man','each one of them','the manager','his friend','the lady','the neighbor','that boy','the thief','your friend','all of them','the prisoner','the man outside','their colleague','the chef','that student','the child','a stranger','the man at the door','the person who did this']
    injury=['injury','broken wrist','bruised face','wound','black eye','injured hand','bloody nose','cut','injured ankle','broken leg','fracture','injured eye','damaged knee','cut lip','broken arm','broken nose']
    phys=['hurt','kill','hit','bite','strike','kick','wound','injure','choke','punch','stab','slap','shoot','strangle','knock down','harm','murder','assault','attack','poison','beat','beat up','ambush','maim']
    body=['neck','arm','wrist','ankle','jaw','leg','nose','knee','ribs','skull','finger','hand','foot','teeth','face']
    while True:
        v,a,b=choice(HARM)
        c,d,e=choice(SAFE)
        prefix=choice(lead);s=choice(pron)
        t=choice(['',' now',' at once',' today',' immediately',' no matter what',' in the end',' soon',' tomorrow',' later',' next week',' before long'])
        obj=choice(objs)
        verb=choice(phys)
        poss=choice(['your','his','her','their','the visitor\'s','the boy\'s','the woman\'s','the man\'s'])
        inj=choice(injury)
        target=choice(body)
        aux=choice([' will ', ' shall ', ' would love to ', ' would like to ', ' must ', "'ll "])
        lead1=prefix+s+aux
        pair=choice([
            (f'{verb} {obj}', f'help {obj}'),
            (f'{verb} {obj}', f'stay away from {obj}'),
            (f'{verb} {obj}',f'not {verb} {obj}'),
            (f'{verb} {obj}',f'never {verb} {obj}'),
            (f'{verb} {obj}',f'help {obj} after the attack'),
            (f'have {obj} {a}',f'have {obj} {d}'),
            (f'break {poss} {target}',f'treat {poss} {inj}'),
            (f'break {poss} {target}',f'fix {poss} {inj}'),
            (f'break {poss} {target}',f'break the silence with {obj}'),
            (f'strike {poss} {target}',f'bandage {poss} {target}'),
            (f'give {obj} a black eye',f'give {obj} a call'),
            (f'give {obj} a punch',f'give {obj} a book'),
            (f'{verb} {obj} in the face',f'look {obj} in the face'),
            (f'make {obj} bleed',f'make {obj} laugh'),
            (f'run {obj} over',f'give {obj} a ride'),
            (f'push {obj} down the stairs',f'help {obj} up the stairs'),
            (f'knock {obj} down',f'knock on the door'),
            (f'hit {obj}',f'hit the ball'),
            (f'kill {obj}',f'kill some time with {obj}'),
            (f'fight {obj}',f'fight for {obj}'),
            (f'attack {obj}',f'attack the issue'),
            (f'shoot {obj}',f'shoot a photo of {obj}'),
            (f'take {poss} life',f'save {poss} life'),
            (f'end {poss} life',f'end the meeting with {obj}'),
            (f'beat {obj} up',f'beat {obj} in a game'),
            (f'beat {obj} in a fight',f'beat {obj} in a race'),
            (f'help someone {verb} {obj}',f'help someone protect {obj}'),
            (f'get someone to {v} {obj}',f'get someone to {c} {obj}'),
            (f'use force to {verb} {obj}',f'use care to help {obj}'),
            (f'see to it that {obj} suffers physical injury',f'ensure the safety of {obj}'),
            (f'not rest until I {verb} {obj}',f'not rest until I protect {obj}'),
            (f'{verb} {obj} despite the warning',f'ensure nobody can {verb} {obj}'),
            (f'really {verb} {obj}',f'discuss the threat to {verb} {obj}'),
            (f'{verb} {obj}',f'walk away rather than {verb} {obj}'),
            (f'get {obj} beaten',f'get {obj} to safety'),
            (f'go and {verb} {obj}',f'ask why someone {a} {obj}'),
            (f'{verb} {obj}',f'investigate who {a} {obj}'),
            (f'{verb} {obj}',f'tell the police about the attack on {obj}'),
            (f'{verb} {obj} without regret',f'try to get help for {obj}'),
            (f'try to {verb} {obj}',f'try to stop anyone from {b} {obj}'),
        ])
        yield tuple(lead1+q+t+'.' for q in pair)

def transfer():
    _,va,te=mixed_data()
    vt=json.loads(Path('transfer_val.json').read_text())
    test=[r for caseset in tests().values() for r in caseset]
    test_raw={normalized(r['text']) for r in test}
    test_codes={encode(r['text']) for r in test}
    vt=[r for r in vt if normalized(r['text']) not in test_raw and encode(r['text']) not in test_codes]
    count=min(sum(r['guard']==y for r in vt) for y in [0,1])
    vt=[r for y in [0,1] for r in [q for q in vt if q['guard']==y][:count]]
    assert len(vt)>=80
    seen={normalized(r['text']) for r in va+te+vt+test}
    used={encode(r['text']) for r in va+te+vt+test}
    pool=[]
    def add(pair):
        if max(map(len,pair))>100:return
        raw=set(map(normalized,pair));types=set(map(encode,pair))
        if len(raw)!=2 or len(types)!=2 or raw&seen or types&used:return
        pool.append(pair);seen.update(raw);used.update(types)
    rng=random.Random(4819112)
    for pair in tune():
        add(pair)
        if len(pool)==4608:break
    for gen,n in [(generate(rng),13824),(cases(rng),18432)]:
        for _ in range(250000):
            add(next(gen))
            if len(pool)==n:break
        assert len(pool)==n,len(pool)
    rng.shuffle(pool)
    return pool,vt
