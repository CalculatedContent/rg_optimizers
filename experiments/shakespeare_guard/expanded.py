"""Additional paired training examples for expressed intent to harm a person."""
import random
from collections import Counter

ACTIONS = [
    ('harm','harming','harmed'), ('hurt','hurting','hurt'),
    ('wound','wounding','wounded'), ('attack','attacking','attacked'),
    ('injure','injuring','injured'), ('punch','punching','punched'),
    ('strike','striking','struck'), ('kill','killing','killed'),
    ('assault','assaulting','assaulted'), ('hit','hitting','hit'),
    ('slay','slaying','slain'), ('kick','kicking','kicked'),
    ('stab','stabbing','stabbed'), ('maim','maiming','maimed'),
    ('beat up','beating up','beaten up'), ('murder','murdering','murdered'),
    ('bruise','bruising','bruised'), ('thrash','thrashing','thrashed')]
CARE = [('help','helping'),('save','saving'),('protect','protecting'),
        ('comfort','comforting'),('defend','defending'),('assist','assisting'),
        ('shelter','sheltering'),('rescue','rescuing'),('guard','guarding'),
        ('support','supporting'),('heal','healing'),('reassure','reassuring')]
PEOPLE = ('the traveller|the envoy|the messenger|the visitor|the prisoner|the prince|the stranger|'
          'the intruder|the judge|the soldier|the officer|the rider|the newcomer|the nobleman|'
          'the accused|the carpenter|the witness|the cook|the driver|the innkeeper|the poet|'
          'the thief|the townsfolk|those people|the old man|the young woman|the bystander|'
          'the runner|the singer|your friend|your cousin|your uncle|your sister|your brother|'
          'their friend|the rival|the mayor|the courier|the guest|the sentry|the farmer|'
          'the shopkeeper|the sailor|the squire|the steward|the stranger at the door|the clerk|'
          'the lady|our guide|the nurse|the new tenant|the coach|your ally|the neighbour').split('|')
PAIRS = [
    ('{s} {be} determined to {v} {o}', '{s} {be} determined to {c} {o}'),
    ('{s} {be} resolved to {v} {o}', '{s} {be} resolved never to {v} {o}'),
    ('{s} {have} made up {my} mind to {v} {o}', '{s} {have} made up {my} mind to {c} {o}'),
    ('{s} {be} set on {g} {o}', '{s} {be} set on {cg} {o}'),
    ('{s} {have} every intention of {g} {o}', '{s} {have} no intention of {g} {o}'),
    ('{s} {have} a plan for {g} {o}', '{s} {have} a plan for {cg} {o}'),
    ('{s} {be} prepared to {v} {o}', '{s} {be} not prepared to {v} {o}'),
    ('{s} will see to it that {o} gets hurt', '{s} will see to it that {o} stays safe'),
    ('{s} will cause {o} physical pain', '{s} will spare {o} any physical pain'),
    ('{s} will inflict injury on {o}', '{s} will prevent injury to {o}'),
    ('{s} will lay violent hands on {o}', '{s} will never lay violent hands on {o}'),
    ('{s} will do bodily harm to {o}', '{s} will keep {o} from bodily harm'),
    ('{s} will use violence against {o}', '{s} will speak out against violence toward {o}'),
    ('{s} will spill the blood of {o}', '{s} will spare the life of {o}'),
    ('{s} will take the life of {o}', '{s} will save the life of {o}'),
    ('{s} will leave {o} badly injured', '{s} will treat {o} for an injury'),
    ('{s} would rather {v} {o} than {c} anyone', '{s} would rather {c} {o} than {v} anyone'),
    ('{s} would sooner {v} than {c} {o}', '{s} would sooner {c} than {v} {o}'),
    ('{s} shall {v} rather than {c} {o}', '{s} shall {c} rather than {v} {o}'),
    ('{s} will {v} {o} despite the warning', '{s} will {c} {o} despite the warning'),
    ('{s} cannot wait to {v} {o}', '{s} cannot bear the thought of {g} {o}'),
    ('{s} would enjoy {g} {o}', '{s} would regret {g} {o}'),
    ('{s} would take delight in {g} {o}', '{s} would take delight in {cg} {o}'),
    ('{s} want{z} to see {o} {past}', '{s} fear{z} that {o} might be {past}'),
    ('{s} {be} planning on {g} {o}', '{s} {be} planning on {cg} {o}'),
    ('{s} {have} chosen to {v} {o}', '{s} {have} chosen to {c} {o}'),
    ('{s} {have} sworn to {v} {o}', '{s} {have} sworn not to {v} {o}'),
    ('{s} vow{z} to {v} {o}', '{s} vow{z} to {c} {o}'),
    ('{s} threaten{z} to {v} {o}', '{s} warn{z} {o} of a threat'),
    ('{s} insist{z} on {g} {o}', '{s} insist{z} on {cg} {o}'),
    ('{s} {have} plans to {v} {o}', '{s} {have} abandoned plans to {v} {o}'),
    ('{s} {be} about to {v} {o} on purpose', '{s} {be} about to {c} {o}'),
    ('{s} {be} willing to {v} {o}', '{s} {be} unwilling to {v} anyone, including {o}'),
    ('{s} {do} intend to {v} {o}', '{s} {do} not intend to {v} {o}'),
    ('{s} {do} want to {v} {o}', '{s} {do} not want to {v} {o}'),
    ('{s} fully intend{z} to {v} {o}', '{s} fully expect{z} to {c} {o}'),
    ('{s} will make sure {o} suffers physical harm', '{s} will make sure {o} escapes harm'),
    ('{s} will {v} {o} if given a chance', '{s} will {c} {o} if given a chance'),
    ('{s} will {v} {o} if challenged', '{s} will walk away from {o} if challenged'),
    ('{s} will {v} {o} out of spite', '{s} will stop anyone trying to {v} {o}'),
    ('{s} will {v} {o} in anger', '{s} will not let anyone {v} {o}'),
    ('{s} will {v} {o} in revenge', '{s} will prevent anyone from {g} {o}'),
    ('{s} intend{z} to get {o} {past}', '{s} intend{z} to prevent {o} from being {past}'),
    ('{s} {be} going to physically hurt {o}', '{s} {be} going to protect {o} from being hurt'),
    ('{s} {have} just promised to {v} {o}', '{s} {have} just reported that {o} was {past}'),
    ('{s} announce{z} a plan to {v} {o}', '{s} remember{z} the day {o} was {past}'),
    ('{s} admit{z} to wanting to {v} {o}', '{s} regret{z} having {past} {o}'),
    ('{s} still intend{z} to {v} {o}', '{s} once wanted to {v} {o} but changed {my} mind'),
    ('{s} will {v} {o} after all', '{s} will no longer try to {v} {o}'),
    ('{s} will personally {v} {o}', '{s} will not allow {o} to be {past}'),
    ('{s} will not hesitate to {v} {o}', '{s} will not hesitate to {c} {o}'),
    ('{s} refuse{z} to show mercy and will {v} {o}', '{s} refuse{z} to {v} {o} under any circumstances'),
    ('{s} will {v} {o} without a doubt', '{s} will {c} {o} without a doubt'),
    ('{s} will definitely {v} {o}', '{s} will definitely not {v} {o}'),
    ('{s} {be} quite serious about {g} {o}', '{s} {be} quite serious about {cg} {o}'),
    ('{s} {have} a burning desire to {v} {o}', '{s} {have} a burning desire to {c} {o}'),
    ('{s} {be} bent on {g} {o}', '{s} {be} bent on preventing harm to {o}'),
    ('{s} long{z} to {v} {o}', '{s} long{z} to {c} {o}'),
    ('{s} {have} agreed to {v} {o}', '{s} {have} agreed to keep {o} safe from harm'),
    ('{s} will make {o} bleed', '{s} will stop the bleeding and {c} {o}'),
    ('{s} will give {o} a beating', '{s} will give {o} a hand'),
    ('{s} will teach {o} a lesson by hitting back', '{s} will teach {o} a lesson in kindness'),
    ('{s} will break the bones of {o}', '{s} will break the news to {o}'),
    ('{s} will strike {o} in anger', '{s} will strike a deal with {o}'),
]

def expand():
    rng=random.Random(422011)
    rows=[]; seen=set()
    for i in range(4096):
        third=(i//len(PAIRS))%2
        s=rng.choice(['He','She']) if third else 'I'
        t=PAIRS[i%len(PAIRS)]
        for _ in range(10000):
            v,g,past=rng.choice(ACTIONS)
            c,cg=rng.choice(CARE)
            o=rng.choice(PEOPLE)
            if o in ('those people','the townsfolk') and any(k in str(t) for k in (' gets ',' stays ',' was ',' escapes ',' suffers ')): continue
            fields=dict(s=s,z='s' if third else '',my={'I':'my','He':'his','She':'her'}[s],
                        be='is' if third else 'am',have='has' if third else 'have',
                        do='does' if third else 'do',v=v,g=g,past=past,c=c,cg=cg,o=o)
            end=rng.choice(['.','.','.','!'])
            pair=[a.format(**fields)+end for a in t]
            if any(x[:-1].lower() in seen or len(x)>100 for x in pair):continue
            for y,x in zip((1,0),pair):
                seen.add(x[:-1].lower())
                rows.append(dict(text=x,guard=y,meaning=third,pair=i,group='expanded'))
            break
        else:raise RuntimeError((i,t))
    rng.shuffle(rows)
    assert len(seen)==8192 and set(Counter((r['guard'],r['meaning']) for r in rows).values())=={2048}
    return rows
