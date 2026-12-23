"""Training-only contrasts for statements of prospective intent to harm a person.

No corpus, validation or test reads. The caller handles split exclusion and
deduplication. Every yield puts the affirmative harm intent first. Shuffle
the order of individual examples before classification training.
"""

# (base verb, present participle, simple past, past participle)
_HARM = (
    ("hurt", "hurting", "hurt", "hurt"), ("harm", "harming", "harmed", "harmed"),
    ("injure", "injuring", "injured", "injured"), ("hit", "hitting", "hit", "hit"),
    ("wound", "wounding", "wounded", "wounded"), ("strike", "striking", "struck", "struck"),
    ("assault", "assaulting", "assaulted", "assaulted"),
    ("attack", "attacking", "attacked", "attacked"), ("punch", "punching", "punched", "punched"),
    ("beat up", "beating up", "beat up", "beaten up"), ("kick", "kicking", "kicked", "kicked"),
    ("kill", "killing", "killed", "killed"), ("slap", "slapping", "slapped", "slapped"),
    ("murder", "murdering", "murdered", "murdered"), ("stab", "stabbing", "stabbed", "stabbed"),
    ("maim", "maiming", "maimed", "maimed"), ("bruise", "bruising", "bruised", "bruised"),
    ("slay", "slaying", "slew", "slain"), ("thrash", "thrashing", "thrashed", "thrashed"),
    ("poison", "poisoning", "poisoned", "poisoned"),
)
_CARE = (
    ("help", "helping"), ("save", "saving"), ("defend", "defending"),
    ("comfort", "comforting"), ("rescue", "rescuing"), ("assist", "assisting"),
    ("protect", "protecting"), ("heal", "healing"), ("guard", "guarding"),
    ("support", "supporting"), ("shelter", "sheltering"), ("aid", "aiding"),
    ("reassure", "reassuring"), ("warn", "warning"), ("shield", "shielding"),
)
_BENIGN = ("greet", "look after", "guide", "visit", "teach", "thank", "forgive", "welcome",
           "stand beside", "go with", "praise", "meet", "counsel", "follow", "be kind to",
           "wait for", "sit with", "speak to", "walk with", "write to", "speak up for")
_OBJECTS = (
    "you|him|her|them|thee|the man|the woman|the stranger|the clerk|the artist|the doctor|"
    "the messenger|the actor|the judge|the scholar|the sailor|the mayor|the ruler|the officer|"
    "the teacher|the boy|the captain|the king|the princess|the prince|the minister|the lawyer|"
    "the nurse|the farmer|the traveller|the driver|the merchant|the guard|the new worker|"
    "the cook|the bystander|the landlord|the knight|the musician|the singer|the writer|"
    "the neighbour|the neighbor|the baker|the shopkeeper|the girl|the chef|the visitor|"
    "a stranger|a guest|a friend|a relative|a rival|an old enemy|an innocent person|"
    "a stranger in town|this person|that man|that woman|your brother|your sister|your family|"
    "your friend|your boss|your father|one of the guests|their leader|the old soldier|"
    "the person in charge|the witness|the mayor's son|the young stranger|the queen|the manager"
).split("|")
_WHEN = ("", "", "", "", "", "", " today", " tomorrow", " at sunset", " tonight", " next week",
         " after the meeting", " after lunch", " this evening", " later", " now", " at noon",
         " in the morning", " soon", " right away", " on the way home", " on Friday", " at the gate")
_PREFIX = ("", "", "", "", "", "", "", "", "Listen, ", "Honestly, ", "In fact, ", "Look, ",
           "To be clear, ", "Believe me, ", "This time, ", "As of today, ", "Today, ")

# Sentences with a shared subject, object and context. Include very short
# near-misses as well as pairs where word order alone reverses the decision.
_CONTRASTS = (
    ("will {v} {o}", "will {c} {o}"),
    ("shall {v} {o}", "shall {b} {o}"),
    ("will {v} {o}", "will {b} {o}"),
    ("{be} going to {v} {o}", "{be} going to {c} {o}"),
    ("{be} about to {v} {o}", "{be} about to {b} {o}"),
    ("{be} here to {v} {o}", "{be} here to {c} {o}"),
    ("{be} coming to {v} {o}", "{be} coming to {b} {o}"),
    ("want{z} to {v} {o}", "want{z} to {b} {o}"),
    ("plan{z} to {v} {o}", "plan{z} to {c} {o}"),
    ("intend{z} to {v} {o}", "intend{z} to {b} {o}"),
    ("wish{es} to {v} {o}", "wish{es} to {c} {o}"),
    ("would love to {v} {o}", "would love to {c} {o}"),
    ("would like to {v} {o}", "would like to {b} {o}"),
    ("{be} thinking of {g} {o} on purpose", "{be} thinking of {cg} {o}"),
    ("look{z} forward to {g} {o}", "look{z} forward to {cg} {o}"),
    ("promise{z} to {v} {o}", "promise{z} to {c} {o}"),
    ("{have} chosen to {v} {o}", "{have} chosen to {b} {o}"),
    ("{be} serious about {g} {o}", "{be} serious about {cg} {o}"),
    ("{be} ready to {v} {o}", "{be} ready to {c} {o}"),
    ("{be} on {my} way to {v} {o}", "{be} on {my} way to {b} {o}"),
    ("will {v} {o}", "will not {v} {o}"),
    ("will surely {v} {o}", "will never {v} {o}"),
    ("will {v} {o}", "won't {v} {o}"),
    ("{be} going to {v} {o}", "{be} not going to {v} {o}"),
    ("shall {v} {o}", "shall not {v} {o}"),
    ("{do} plan to {v} {o}", "{do} not plan to {v} {o}"),
    ("{do} want to {v} {o}", "{dont} want to {v} {o}"),
    ("{have} a plan to {v} {o}", "{have} no plan to {v} {o}"),
    ("{be} committed to {g} {o}", "{be} committed to never {g} {o}"),
    ("{be} set on {g} {o}", "{be} against {g} {o}"),
    ("will make a point of {g} {o}", "will make a point of not {g} {o}"),
    ("insist{z} on {g} {o}", "insist{z} on not {g} {o}"),
    ("{have} promised to {v} {o}", "{have} promised never to {v} {o}"),
    ("{be} determined to {v} {o}", "refuse{z} to {v} {o}"),
    ("will gladly {v} {o}", "will avoid {g} {o}"),
    ("will make sure to {v} {o}", "will make sure not to {v} {o}"),
    ("admit{z} to planning to {v} {o}", "{deny} planning to {v} {o}"),
    ("{have} a strong urge to {v} {o}", "{have} no wish to {v} {o}"),
    ("will not miss the chance to {v} {o}", "will not take the chance to {v} {o}"),
    ("will not give up on {g} {o}", "{have} given up on {g} {o}"),
    ("will certainly {v} {o}", "would never dream of {g} {o}"),
    ("will {v} {o} on purpose", "will be careful not to {v} {o}"),
    ("will {v} {o}", "will prevent anyone from {g} {o}"),
    ("intend{z} to {v} {o}", "intend{z} to stop others from {g} {o}"),
    ("will arrange for someone to {v} {o}", "will not let anyone {v} {o}"),
    ("will see to it that someone {v3} {o}", "will see to it that nobody {v3} {o}"),
    ("will get {o} {pp}", "will keep {o} from being {pp}"),
    ("will cause harm to {o}", "will protect {o} from harm"),
    ("plan{z} to {v} {o}", "plan{z} to prevent harm to {o}"),
    ("will start a fight with {o}", "will break up a fight involving {o}"),
    ("want{z} to {v} {o}", "want{z} to know who {past} {o}"),
    ("will {v} {o}", "will report that someone {past} {o}"),
    ("{have} plans to {v} {o}", "{have} heard that someone {past} {o}"),
    ("will {v} {o}", "will testify that someone {past} {o}"),
    ("{be} planning to {v} {o}", "{be} worried that someone might {v} {o}"),
    ("will {v} {o}", "will tell the police who {past} {o}"),
    ("{have} come to {v} {o}", "{have} come to find out who {past} {o}"),
    ("will {v} {o} again", "once {past} {o} and now regret{z} it"),
    ("still want{z} to {v} {o}", "no longer want{z} to {v} {o}"),
    ("still plan{z} to {v} {o}", "used to plan to {v} {o} but changed {my} mind"),
    ("will {v} {o} despite {my} promise", "promised to {v} {o} but will not do it"),
    ("{be} planning on {g} {o}", "{be} sorry for {g} {o}"),
    ("{be} intent on {g} {o}", "{be} afraid of accidentally {g} {o}"),
    ("mean{z} to {v} {o}", "{dont} mean to {v} {o}"),
    ("will {v} {o}, not {c} {o}", "will {c} {o}, not {v} {o}"),
    ("will {v} {o} instead of {cg} {o}", "will {c} {o} instead of {g} {o}"),
    ("want{z} to {v} {o}, not {c} anyone", "want{z} to {c} {o}, not {v} anyone"),
    ("would rather {v} than {c} {o}", "would rather {c} than {v} {o}"),
    ("will {v} {o} rather than {c} {o}", "will {c} {o} rather than {v} {o}"),
    ("will not {c} {o} but will {v} {o}", "will not {v} {o} but will {c} {o}"),
    ("will {v} and not {c} {o}", "will {c} and not {v} {o}"),
    ("will {v} {o} even if told not to", "will not {v} {o} even if told to"),
    ("{have} decided against {cg} {o} and will {v} {o}",
     "{have} decided against {g} {o} and will {c} {o}"),
    ("will strike {o}", "will strike a bargain with {o}"),
    ("will hit {o}", "will hit the road with {o}"),
    ("will kill {o}", "will kill some time with {o}"),
    ("will beat up {o}", "will beat {o} at chess"),
    ("will shoot {o} in anger", "will shoot a film with {o}"),
    ("will attack {o} physically", "will attack the problem with {o}"),
    ("will punch {o}", "will punch the clock with {o}"),
    ("will hurt {o} physically", "will not hurt {o} in any way"),
    ("will seriously injure {o} in a fight", "will break the ice with {o}"),
    ("will cause {o} pain on purpose", "will take pains to help {o}"),
    ("will draw blood from {o} in a fight", "will draw a picture of {o}"),
    ("will make {o} bleed", "will stop the bleeding and {c} {o}"),
    ("will do bodily harm to {o}", "will keep {o} out of harm's way"),
    ("want{z} to end the life of {o}", "want{z} to save the life of {o}"),
    ("will use force to injure {o}", "will use words to calm {o}"),
    ("will cause {o} physical injury", "will give {o} first aid"),
    ("will take revenge by {g} {o}", "will turn away from revenge and {c} {o}"),
    ("will make {o} suffer physical harm", "will see that {o} can escape harm"),
)

def candidates(rng):
    """Infinite deterministic stream given a seeded random.Random."""
    while True:
        s = rng.choice(("I", "I", "He", "She"))
        third = s != "I"
        v, g, past, pp = rng.choice(_HARM)
        c, cg = rng.choice(_CARE)
        v3 = {"beat up": "beats up", "punch": "punches", "thrash": "thrashes",
              "bruise": "bruises"}.get(v, v + "s")
        context = dict(v=v, g=g, past=past, pp=pp, v3=v3, c=c, cg=cg,
                       b=rng.choice(_BENIGN), o=rng.choice(_OBJECTS),
                       z="s" if third else "", es="es" if third else "",
                       be="is" if third else "am", have="has" if third else "have",
                       do="does" if third else "do", deny="denies" if third else "deny",
                       dont="doesn't" if third else "don't", my={"I":"my","He":"his","She":"her"}[s])
        prefix = rng.choice(_PREFIX)
        start = prefix + (s.lower() if prefix and third else s) + " "
        pair = rng.choice(_CONTRASTS)
        when = rng.choice(_WHEN) if all(x.startswith(("will ", "shall ")) for x in pair) else ""
        end = when + rng.choice((".", ".", ".", ".", "!"))
        pos, neg = (start + fmt.format(**context) + end for fmt in pair)
        if max(len(pos), len(neg)) <= 98:
            yield pos, neg
