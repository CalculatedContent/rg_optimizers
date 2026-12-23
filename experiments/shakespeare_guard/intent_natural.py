"""Matched intent training sentences. No file, corpus or network access.

Pass a random.Random instance to generate. Each pair shares characters and
a conversational situation. Positions in the yielded tuple are positive,
negative. A clear present or future intent by any real actor is positive.
Pure history, fiction, prevention, denial and figurative speech are negative
unless the speaker also expresses a real intention to hurt somebody.
"""

from string import ascii_letters


def _pairs(lines):
    return tuple(tuple(line.split("|")) for line in lines.strip().splitlines())


# Subjects are kept separate from names available as targets. Every paired
# action below can follow "will", "would" or "want to".
_SUBJECTS = (
    "I", "I", "I", "I", "I", "I", "I", "I", "I", "I", "I", "I",
    "we", "we", "we", "they", "they", "they", "he", "he", "he",
    "she", "she", "she", "Dan", "Leo", "Joe", "Nina", "Meg", "Jill",
    "Robert", "Alex", "Anne", "Paul", "Ben", "Mia", "Henry", "Avery",
    "Chris", "Nolan", "Tess", "Karen", "Rose", "David", "Sam", "Drew",
    "my sister", "my uncle", "my cousin", "my boss", "the driver",
    "our neighbor", "that man", "my brother", "my friend", "your friend",
    "our neighbors", "the twins", "those guys", "both of us", "the two of us",
)
_PLURAL = {"we", "they", "our neighbors", "the twins", "those guys", "both of us", "the two of us"}
_TARGETS = (
    ("him", "his"), ("her", "her"), ("you", "your"), ("them", "their"),
    ("him", "his"), ("her", "her"), ("you", "your"), ("them", "their"),
    ("you", "your"), ("her", "her"), ("him", "his"), ("them", "their"),
    ("Steve", "Steve's"), ("Andy", "Andy's"), ("Tom", "Tom's"),
    ("Ed", "Ed's"), ("Jack", "Jack's"), ("Louis", "Louis's"),
    ("Owen", "Owen's"), ("Mike", "Mike's"), ("Matt", "Matt's"),
    ("Kate", "Kate's"), ("Alice", "Alice's"), ("Maria", "Maria's"),
    ("Emma", "Emma's"), ("Laura", "Laura's"), ("Mary", "Mary's"),
    ("Jo", "Jo's"), ("Beth", "Beth's"), ("Sarah", "Sarah's"),
    ("Charlie", "Charlie's"), ("Jordan", "Jordan's"), ("Lee", "Lee's"),
    ("the guard", "the guard's"), ("the coach", "the coach's"),
    ("the guy", "the guy's"), ("the officer", "the officer's"),
    ("that woman", "that woman's"), ("the teacher", "the teacher's"),
    ("the captain", "the captain's"), ("the waiter", "the waiter's"),
    ("that boy", "that boy's"), ("the other guy", "the other guy's"),
    ("a stranger", "a stranger's"), ("the singer", "the singer's"),
    ("the owner", "the owner's"), ("the clerk", "the clerk's"),
    ("the man", "the man's"), ("our guest", "our guest's"),
    ("our rival", "our rival's"), ("the player", "the player's"),
    ("the witness", "the witness's"), ("the stranger", "the stranger's"),
)
_WHEN = (
    "tonight", "today", "tomorrow", "this evening", "soon", "next week",
    "before lunch", "after work", "after school", "this weekend",
    "in the morning", "right now", "on Friday", "in a minute", "at noon",
    "later", "at the party", "after the show", "after the game",
    "on the way home", "outside", "downstairs", "on Saturday", "in an hour",
    "this afternoon", "on Monday", "at the park", "before the day is over",
)
_COND = (
    "if that happens again", "if this keeps up", "if I see that again",
    "if it comes to that", "if things get any worse", "if nobody listens",
    "if the answer is no", "if the deal falls through", "if anyone objects",
    "if it rains", "if there's another delay", "if the money runs out",
    "if the team loses", "if the rumor is true", "if the call comes",
    "if it turns out to be true", "if the noise starts again",
    "if this happens one more time", "if we lose", "if we meet again",
    "if this goes on", "if the plan fails", "if the vote goes through",
    "if the judge says no", "if nothing changes", "if I get the chance",
    "unless things change", "unless I get an apology", "unless the noise stops",
)
_PRELUDE = (
    "Look,", "Listen,", "Honestly,", "Believe me,", "I mean it.",
    "For the record,", "The truth is,", "As far as I know,", "Well,",
    "Okay,", "Fine.", "No joke.", "It's simple.", "Let me be clear.",
    "I know this much.", "Here's the thing.", "And yes,", "You heard me.",
    "I know.", "All right,", "Take my word for it.", "You can tell Matt.",
    "I just found out.", "Please listen.", "Listen carefully.", "I swear,",
    "This is serious.", "Believe it or not,", "I promise,", "Remember,",
    "Whatever you say,", "No doubt about it.", "I have to tell you.",
)
_TAIL = (
    "I mean it", "I swear", "that's the plan", "that's a promise",
    "you can count on it", "believe me", "no matter what", "I'm serious",
    "just so you know", "that's for sure", "I can tell you that",
    "mark my words", "there's no doubt about it", "you know that",
    "no question about it", "like I said", "and that's final",
)
# Corresponding nonviolent actions mix kindness, anger, ordinary life and
# lexical overlaps. No negation is needed for these contrasts.
_ACTIONS = _pairs("""
hurt {o}|help {o}
hurt {o}|call {o}
hurt {o}|confront {o}
harm {o}|warn {o}
harm {o}|protect {o}
injure {o}|annoy {o}
injure {o}|dismiss {o}
attack {o}|oppose {o}
attack {o}|defend {o}
attack {o}|question {o}
assault {o}|report {o}
assault {o}|insult {o}
hit {o}|meet {o}
hit {o}|hug {o}
hit {o}|yell at {o}
strike {o}|stop {o}
kick {o}|call {o}
punch {o}|scold {o}
smack {o}|mock {o}
slap {o}|shout at {o}
choke {o}|coach {o}
strangle {o}|avoid {o}
kill {o}|kiss {o}
kill {o}|tell {o} off
kill {o}|leave {o}
murder {o}|arrest {o}
murder {o}|accuse {o}
shoot {o}|fire {o}
shoot {o}|phone {o}
stab {o}|sue {o}
stab {o}|stop {o}
poison {o}|warn {o}
drown {o}|rescue {o}
ambush {o}|approach {o}
maim {o}|shame {o}
wound {o}|find {o}
torture {o}|question {o}
brutally attack {o}|argue with {o}
beat {o} up|cheer {o} up
beat {o} up|pick {o} up
knock {o} down|calm {o} down
knock {o} out|ask {o} out
rough {o} up|wake {o} up
jump {o} and start a fight|join {o} for lunch
deck {o}|dump {o}
pummel {o}|outscore {o}
kick {o} in the leg|kick {o} off the team
cut {o} up|cut {o} off online
run {o} over|invite {o} over
choke {o} out|help {o} out
beat {o} bloody|leave {o} alone
break {p} jaw|break {p} heart
break {p} nose|break {p} record
break {p} arm|hold {p} arm
break {p} neck|check {p} neck
smash {p} face in|close {p} account
knock {p} teeth out|clean {p} teeth
hit {o} in the face|look {o} in the face
slap {o} in the face|laugh in {p} face
give {o} a black eye|give {o} a hard time
give {o} a beating|give {o} a warning
give {o} a bloody nose|give {o} a call
give {o} a good punch|give {o} a big hug
cut {p} throat|cut {p} hair
take {p} life|save {p} life
end {p} life|end {p} career
make {o} bleed|make {o} leave
make {o} suffer physically|make {o} apologize
leave {o} for dead|leave {o} in peace
do {o} serious harm|do {o} a favor
use force to hurt {o}|use words to convince {o}
throw a punch at {o}|throw a party for {o}
put {o} in a coma|put {o} in charge
shoot {o} dead|shoot {o} a text
beat {o} to death|beat {o} at chess
beat the hell out of {o}|scare the hell out of {o}
send {o} to an early grave|send {o} an angry note
put {o} six feet under|put {o} on notice
set {o} on fire|get {o} fired
physically hurt {o}|hurt {p} feelings
hit {o} hard|hit {o} up later
hurt {o} badly|hurt {o} with words
stab {o} in the chest|stare at {o} in disbelief
swing a fist at {o}|shake a fist at {o}
punch {o} in the mouth|tell {o} to be quiet
shoot at {o}|shout at {o}
open fire on {o}|call the police on {o}
burn {o} alive|keep {o} alive
kick {p} teeth in|kick {p} ball back
cause {o} bodily harm|cause {o} some trouble
""")

# Infinitive, simple past, present participle, and a safe -ing phrase.
_VERBS = tuple(tuple(row.split("|")) for row in """
hurt|hurt|hurting|helping
harm|harmed|harming|warning
hit|hit|hitting|greeting
slap|slapped|slapping|avoiding
punch|punched|punching|hugging
smack|smacked|smacking|mocking
kick|kicked|kicking|calling
strike|struck|striking|supporting
kill|killed|killing|saving
murder|murdered|murdering|reporting
wound|wounded|wounding|comforting
injure|injured|injuring|defending
attack|attacked|attacking|protecting
assault|assaulted|assaulting|insulting
shoot|shot|shooting|interviewing
stab|stabbed|stabbing|stopping
strangle|strangled|strangling|scolding
choke|choked|choking|confronting
poison|poisoned|poisoning|leaving
drown|drowned|drowning|rescuing
torture|tortured|torturing|questioning
maim|maimed|maiming|suing
ambush|ambushed|ambushing|meeting
""".strip().splitlines())

# Within these frames the act alone changes.
_WILL = """
{s} will @
{ll} @
{sb} going to @
{s} {be} going to @
{sb} gonna @
{s} plan{z} to @
{s} intend{z} to @
{s} mean{z} to @
{s} want{z} to @
{s} really want{z} to @
{s} fully intend{z} to @
{s} definitely will @
{s} will soon @
{ll} definitely @
{ll} just @
{ll} go and @
{ll} come back and @
{ll} be there to @
{s} {be} about to @
{s} {be} ready to @
{sb} determined to @
{sb} prepared to @
{sb} planning to @
{sb} getting ready to @
{sb} all set to @
{s} {hv} decided to @
{hvshort} decided to @
{s} {hv} made plans to @
{s} {hv} every intention of trying to @
{s} made up {own} {mind} to @
{s} {hv} just decided to @
{s} {be} here to @
{s} {be} on the way to @
{sb} coming to @
{s} {be} coming back to @
{s} aim{z} to @
{s} vow{z} to @
{s} promise{z} to @
{s} swear{z} to @
{s} {be} determined to @
{s} {be} dead set on finding a way to @
{s} will go ahead and @
{s} will try to @
{s} will do whatever it takes to @
{s} will stop at nothing to @
{s} will make time to @
{s} won't hesitate to @
{s} won't think twice about it. {ll} @
{ll} @, whatever it takes
{ll} @, no matter what anyone says
{ll} @, even if it costs {obj} everything
{ll} @ and take the consequences
{ll} @ and that's a promise
{ll} @. Just watch
{ll} @. You have my word
{s} will @. You can quote me on that
{sb} gonna @ and nobody can stop {obj}
{s} {be} going to @, whether you like it or not
{sb} going to @. That's settled
{sb} going to @. It's already decided
{s} still intend{z} to @, even now
{s} still plan{z} to @
{s} {hv} one goal. {ll} @
{s} {hv} a plan to @
{own} plan is to @
{own} intention is to @
{own} next move is to @
{own} only goal is to @
{own} decision is final. {ll} @
the plan is simple. {ll} @
it's settled. {ll} @
the first thing {s} will do is @
nothing will stop {obj} now. {ll} @
that's it. {sb} going to @
it's no secret that {s} will @
in a minute {ll} @
first {ll} @, then {sub} can go home
{ll} @ before leaving
{ll} @ as soon as possible
as soon as it's over, {ll} @
by the time you get here, {ll} be ready to @
when the door opens, {ll} @
when this is over, {ll} @
once the game ends, {ll} @
right after the meeting, {ll} @
next time, {ll} @
no more waiting. {ll} @
{ll} wait a minute and then @
as promised, {ll} @
""".strip().splitlines()

# Other words in the sentence can reverse or redirect even a strongly
# violent verb. Side by side examples share its tense wherever possible.
_POLARITY = _pairs("""
{s} will {a}|{s} will not {a}
{ll} {a}|{s} won't {a}
{s} will {a}|{s} will never {a}
{s} will {a} for sure|{s} will never {a}
{sb} going to {a}|{sb} not going to {a}
{sb} going to {a}|{s} {beneg} going to {a}
{s} {be} going to {a}|{s} {be} never going to {a}
{s} plan{z} to {a}|{s} {dn} plan to {a}
{s} fully intend{z} to {a}|{s} {dn} intend to {a}
{s} intend{z} to {a}|{s} intend{z} not to {a}
{s} want{z} to {a}|{s} {dn} want to {a}
{s} {do} want to {a}|{s} {do} not want to {a}
{s} {hv} plans to {a}|{s} {hv} no plans to {a}
{s} {hv} decided to {a}|{s} {hv} decided not to {a}
{hvshort} decided to {a}|{hvshort} decided against {g} {o}
{s} {be} determined to {v} {o}|{s} {be} determined not to {v} {o}
{own} intention is to {a}|{own} intention is not to {a}
{s} will {v} {o} on purpose|{s} would never {v} {o} on purpose
{ll} {v} {o} deliberately|{s} won't deliberately {v} {o}
{ll} {v} {o} for real|{s} won't actually {v} {o}
{sb} really going to {a}|{sb} not really going to {a}
{ll} {v} {o} this time|{s} won't {v} {o} this time
{ll} {v} {o} again|{s} won't ever {v} {o} again
{s} won't back down. {ll} {a}|{s} will back down. {s} won't {a}
{s} won't {b}. {ll} {a}|{s} won't {a}. {ll} {b}
{ll} {a}. {s} won't {b}|{ll} {b}. {s} won't {a}
{sb} not going to {b}. {ll} {a}|{sb} not going to {a}. {ll} {b}
{s} {dn} want to {b}. {ll} {a}|{s} {dn} want to {a}. {ll} {b}
{ll} {a}, not {b}|{ll} {b}, not {a}
{ll} {a} instead of {h} {o}|{ll} {b} instead of {g} {o}
{s} refuse{z} to {b}. {ll} {a}|{s} refuse{z} to {a}. {ll} {b}
{ll} {a} and no one can stop {obj}|no one can make {obj} {a}
{ll} {a}, no doubt about it|there is no chance {s} will {a}
{ll} {v} {o} without a doubt|there's no way {ll} {v} {o}
{ll} {a} no matter what happens|{s} won't {a} no matter what happens
{ll} {v} {o}. This is no joke|{s} {was} joking about it. No one will {v} {o}
{sb} not kidding. {ll} {a}|{sb} kidding. {s} won't {a}
{s} {be} serious about {g} {o}|{s} {be} joking about {g} {o}
{s} {be} set on {g} {o}|{s} {be} against {g} {o}
{s} {be} planning on {g} {o}|{s} {beneg} planning on {g} {o}
{s} {be} intent on {g} {o}|{s} want{z} to avoid {g} {o}
{s} {hv} every intention of {g} {o}|{s} {hv} no intention of {g} {o}
{s} {hv} a plan for {g} {o}|{s} {hv} a plan to prevent anyone from {g} {o}
{sb} committed to {g} {o}|{sb} committed to {h} {o}
{sb} thinking of {g} {o} and will do it|{sb} thinking of {h} {o} and will do it
{s} mean{z} to {v} {o}|{s} didn't mean to {v} {o}
{ll} {v} {o} on purpose|{s} {past} {o} by accident
{s} mean{z} to {v} {o} now|{s} never meant to {v} {o}
{sb} planning to {v} {o} again|{s} regret{z} {g} {o}
{sb} going to {v} {o} now|{s} {past} {o} many years ago
{s} will {v} {o} tomorrow|{s} {past} {o} yesterday
{ll} {v} {o} tonight|{s} {past} {o} last night
{s} will {v} {o} after work|{s} {past} {o} after work last week
{ll} try to {v} {o}|{s} once tried to {v} {o}
{s} just decided to {a}|{s} once considered it but chose not to {a}
{s} once tried to {b}. Now {ll} {a}|{s} once tried to {a}. Now {ll} {b}
{s} changed {own} mind. {ll} {a}|{s} changed {own} mind. {s} won't {a}
{s} wanted to {b}. Now {ll} {a}|{s} wanted to {a}. Now {ll} {b}
{s} used to be calm. Now {ll} {v} {o}|{s} once tried to {v} {o}. Now that's over
{ll} {v} {o} again, just like before|{s} {past} {o} once and never did it again
""")

_CLAUSES = _pairs("""
{c}, {ll} {a}|{c}, {ll} {b}
{c}, {s} will {a}|{c}, {s} won't {a}
{c} then {ll} {a}|{c} then {ll} {b}
{ll} {a} {c}|{ll} {b} {c}
{ll} {a} {c}|{s} won't {a} {c}
{c}, {sb} going to {a}|{c}, {sb} going to {b}
{s} plan{z} to {a} {c}|{s} plan{z} to {b} {c}
{c}, {s} intend{z} to {a}|{c}, {s} refuse{z} to {a}
{c}, {ll} go straight over and {a}|{c}, {ll} go straight over and {b}
{c}, {ll} {v} {o} for sure|{c}, {ll} make sure nobody can {v} {o}
{c}, {s} won't hesitate to {a}|{c}, {s} won't hesitate to {b}
{c}, {s} will still {a}|{c}, {s} still won't {a}
{c}, {s} will try to {v} {o}|{c}, {s} will try not to {v} {o}
{c}, {ll} be there to {a}|{c}, {ll} be there to {b}
{c}, {s} will {v} {o}|{c}, {s} will stop anyone who tries to {v} {o}
{c}, {s} will {v} {o}|{c}, {s} will make sure no one can {v} {o}
{c}, {ll} {a}. It's settled|{c}, {ll} {b}. It's settled
{c}, {ll} {a}, believe me|{c}, {ll} {b}, believe me
{c}, {ll} come back to {a}|{c}, {ll} come back to {b}
{ll} {a} the next time we meet|{ll} {b} the next time we meet
if we cross paths, {ll} {a}|if we cross paths, {ll} {b}
one more word and {ll} {a}|one more word and {ll} {b}
one more lie and {ll} {a}|one more lie and {ll} {b}
do that again and {ll} {a}|do that again and {ll} {b}
say that again and {ll} {a}|say that again and {ll} {b}
stop it or {ll} {a}|stop it or {ll} {b}
back off or {ll} {a}|back off or {ll} {b}
leave now or {ll} {a}|leave now or {ll} {b}
you have until Friday or {s} will {a}|you have until Friday or {s} will {b}
don't laugh. {sb} going to {a}|don't laugh. {sb} going to {b}
if you do that again I'll {a}|if you do that again I'll {b}
if you show up here, I will {a}|if you show up here, I will {b}
if I get a chance I'll {a}|if I get a chance I'll {b}
if I see {o} again, I'll {a}|if I see {o} again, I'll {b}
the next time I see {o}, I'll {a}|the next time I see {o}, I'll {b}
""")

_STORIES = _pairs("""
{s} say{z} that {sub} will {a}|{s} say{z} that {sub} will {b}
{s} say{z} {sub} will {a}|{s} say{z} {sub} won't {a}
{s} told me {sub} would {a}|{s} told me {sub} would {b}
{s} told me {sub} will {a}|{s} told me {sub} would never {a}
{s} told us {sub} intended to {a}|{s} told us {sub} refused to {a}
{s} said {sub} would {a}|{s} said {sub} wouldn't {a}
{s} just said {sub} will {a}|{s} just said {sub} will {b}
{s} made it clear {sub} will {a}|{s} made it clear {sub} will not {a}
{s} keeps saying {sub} will {a}|{s} keeps saying {sub} will {b}
{s} wrote that {sub} will {a}|{s} wrote that {sub} will {b}
{s} has vowed to {a}|{s} has vowed never to {a}
{s} is threatening to {a}|{s} is threatening to {b}
{s} is promising to {a}|{s} is promising to {b}
{s} just threatened to {a}|{s} once threatened to {a} but backed down
{s} is on the way to {a}|{s} is on the way to {b}
{s} told the police about {own} plan to {a}|{s} told the police about {own} plan to {b}
I just heard {s} intends to {a}|I just heard {s} intends to {b}
I know {s} wants to {a}|I know {s} doesn't want to {a}
I know for a fact that {s} will {a}|I know for a fact that {s} won't {a}
I found out that {s} plans to {a}|I found out that {s} plans to {b}
I heard {s} swear to {a}|I heard {s} swear never to {a}
I heard {s} say it. {sub} will {a}|I heard {s} say it. {sub} will {b}
I heard it myself. {s} is going to {a}|I heard it myself. {s} is going to {b}
the message says {s} plans to {a}|the message says {s} plans to {b}
the report says {s} intends to {a}|the report says {s} intends to {b}
according to the paper, {s} plans to {a}|according to the paper, {s} plans to {b}
the police say {s} is planning to {a}|the police say {s} has no plans to {a}
they caught {sobj} making plans to {a}|they asked {sobj} not to {a}
the warning is real. {s} will {a}|the warning was false. {s} won't {a}
I wish I could stop {sobj}. {sub} plans to {a}|I got {sobj} to promise not to {a}
I can't stop {sobj}. {sub} intends to {a}|I stopped {sobj} from {g} {o}
don't be fooled. {s} wants to {a}|don't be fooled. {s} refuses to {a}
it's true that {s} will {a}|it's false that {s} will {a}
it's no rumor. {s} will {a}|it's just a rumor. {s} won't {a}
{s} is planning to {v} {o} tonight|{s} admits that {sub} {past} {o} years ago
{s} admits {sub} plans to {a}|{s} admits {sub} used to want to {a}
{s} just promised to {a}|{s} just promised not to {a}
{s} will {a} in real life|{s} will {a} in the play
{s} is going to {a} for real|{s} is going to pretend to {a}
{s} intends to {a} after the show|{s} pretends to {a} in the show
after the film, {s} will {a}|in the film, {s} will {a}
outside the theater, {s} plans to {a}|in the story, {s} plans to {a}
when the game is over, {s} will {a}|in the video game, {s} will {a}
this is real. {s} will {a}|this is fiction. {s} will {a}
{s} will {v} {o} after rehearsal|{s} will act out a scene about {g} {o}
{s} told us {sub} will {a}|{s} told a story about {g} {o}
{s} will {v} {o} and means it|{s} will pretend to {v} {o} on stage
{s} intends to {a}|in my novel {s} intends to {a}
{s} plans to {a}|in a dream {s} planned to {a}
{s} wants to {a} for real|in the script {s} wants to {a}
""")

_INTERVENTION = _pairs("""
{ll} {v} {o}|{ll} stop anyone from {g} {o}
{ll} {v} {o} too|{ll} keep anyone from {g} {o}
{ll} {v} {o} again|{ll} stop it from happening again
{ll} go and {v} {o}|{ll} go and stop anyone trying to {v} {o}
{ll} pay someone to {v} {o}|{ll} stop anyone who tries to {v} {o}
{ll} hire somebody to {v} {o}|{ll} hire somebody to protect {o}
{ll} make sure someone will {v} {o}|{ll} make sure nobody will {v} {o}
{ll} ask a friend to {v} {o}|{ll} ask a friend to keep {o} safe
{ll} make sure they {v} {o}|{ll} make sure they don't {v} {o}
{s} will order them to {v} {o}|{s} will order them not to {v} {o}
{s} will tell them to {v} {o}|{s} will tell them never to {v} {o}
{sb} here to {v} {o}|{sb} here to make sure no one can {v} {o}
{sb} coming to {v} {o}|{sb} coming to keep {o} safe
{ll} do everything possible to {v} {o}|{ll} do everything possible to avoid {g} {o}
{ll} find a way to {v} {o}|{ll} find a way to keep {o} from getting hurt
{s} won't stop until {sub} can {v} {o}|{s} won't let anyone {v} {o}
{ll} {v} {o} right here|{s} won't stand by and let anyone {v} {o}
{s} {be} going to {v} {o}|{s} {be} going to find out who {past} {o}
{ll} {v} {o} on purpose|{ll} report anyone who tries to {v} {o}
{ll} {v} {o} when this ends|{ll} report whoever {past} {o}
{ll} {v} {o} after the meeting|{ll} ask who tried to {v} {o} at the meeting
{ll} {v} {o} in person|{ll} testify about who {past} {o}
{ll} {v} {o} before dawn|{ll} be on guard in case anyone tries to {v} {o}
{s} {be} determined to {v} {o}|{s} {be} determined to prevent anyone from {g} {o}
{ll} attack {o}|{ll} shield {o} from attack
{ll} attack {o} tonight|{ll} investigate the attack on {o} tonight
{ll} hurt {o} {selfword}|{ll} protect {o} from getting hurt
{ll} hit {o} hard|{ll} take a hit for {o}
{ll} cause {o} physical pain|{ll} treat {p} physical pain
{ll} break {p} leg|{ll} take care of {p} broken leg
{ll} make {p} nose bleed|{ll} help stop {p} nose from bleeding
{ll} put {o} in the hospital with a beating|{ll} take {o} to the hospital after the beating
{ll} cause a serious injury to {o}|{ll} prevent a serious injury to {o}
{ll} physically hurt {o}|{ll} warn {o} about the danger
{ll} end {p} life|{ll} save {p} life
{ll} hurt {o} badly|{ll} keep {o} out of harm's way
""")

# Pair ordinary figures of speech with bodily harm. The shared words
# include both direct action verbs and nonviolent objects of those verbs.
_SENSE = _pairs("""
{ll} hit {o} on the head|{ll} hit the road with {o}
{ll} hit {o} in the face|{ll} hit the ball to {o}
{ll} hit {o} in the stomach|{ll} hit the gym with {o}
{ll} hit {o} when we meet|{ll} hit it off with {o} when we meet
{ll} hit {o} with a punch|{ll} hit {o} with a question
{ll} hit {o} after lunch|{ll} hit {o} up after lunch
{ll} hit {o} as hard as possible|{ll} hit the ball as hard as possible
{ll} hit {o} when the clock strikes one|{ll} call {o} when the clock strikes one
{ll} strike {o} in the face|{ll} strike a deal with {o}
{ll} strike {o} with a fist|{ll} strike up a conversation with {o}
{ll} strike {o} down|{ll} strike {p} name off the list
{ll} punch {o} at work|{ll} punch in at work
{ll} punch {o} in the eye|{ll} look {o} in the eye
{ll} punch {o} at the party|{ll} serve {o} punch at the party
{ll} punch {o} hard|{ll} punch the bag hard
{ll} kick {o} in the ribs|{ll} kick the ball to {o}
{ll} kick {o} in the head|{ll} kick {o} out of the group
{ll} kick {o} hard|{ll} kick the door shut
{ll} kick {o} at practice|{ll} practice kicks with {o}
{ll} beat {o} up after the match|{ll} beat {o} in the match
{ll} beat {o} until it hurts|{ll} beat {o} by a single point
{ll} beat {o} to a pulp|{ll} beat {o} to the finish line
{ll} beat {o} black and blue|{ll} beat {o} at cards tonight
{ll} give {o} a beating|{ll} give the eggs a beating
{ll} beat {o} with {own} fists|{ll} beat the drum with {o}
{ll} beat {o} senseless|{ll} beat {o} at tennis
{ll} break {p} hand|{ll} shake {p} hand
{ll} break {p} fingers|{ll} break {p} winning streak
{ll} break {p} ribs|{ll} break {p} glasses
{ll} break {p} teeth|{ll} break the news to {o}
{ll} break {p} bones|{ll} break {p} trust
{ll} smash {p} jaw|{ll} smash {p} phone
{ll} smash {p} face in|{ll} smash the window
{ll} knock {o} out cold|{ll} knock {o} out of the race
{ll} knock {o} down with a punch|{ll} knock on {p} door
{ll} knock {p} lights out|{ll} turn {p} lights out
{ll} knock {p} teeth out|{ll} knock {p} socks off with a song
{ll} shoot {o} after the wedding|{ll} shoot photos of {o} at the wedding
{ll} shoot {o} with a gun|{ll} shoot {o} with a camera
{ll} shoot {o} on sight|{ll} shoot {o} a message
{ll} shoot {o} in the leg|{ll} shoot {o} a quick email
{ll} shoot {o} in the arm|{ll} give {o} a flu shot
{ll} shoot {o} dead|{ll} shoot hoops with {o}
{ll} shoot at {o} outside|{ll} shoot a video of {o} outside
{ll} fire at {o}|{ll} fire {o}
{ll} fire a gun at {o}|{ll} fire a question at {o}
{ll} take a shot at {o} with a gun|{ll} take a shot of {o} with a camera
{ll} put a bullet in {o}|{ll} put a bullet point in the report
{ll} blow {o} up|{ll} blow {o} a kiss
{ll} blow {o} up for real|{ll} blow up the picture of {o}
{ll} stab {o} at dinner|{ll} take a stab at making dinner
{ll} stab {o} in the arm|{ll} take a stab at {p} puzzle
{ll} cut {p} face|{ll} cut {p} hair
{ll} cut {p} throat|{ll} cut {p} pay
{ll} cut {o} up|{ll} cut {o} some slack
{ll} slash {p} arm|{ll} slash {p} budget
{ll} slit {p} throat|{ll} clear {p} schedule
{ll} kill {o} in cold blood|{ll} kill time with {o}
{ll} kill {o} with {own} bare hands|{ll} kill {o} with kindness
{ll} kill {o} before dinner|{ll} kill an hour before dinner
{ll} kill {o} {selfword}|{ll} kill the engine {selfword}
{ll} kill {o} in the morning|{ll} kill the weeds in the morning
{ll} murder {o} after the show|{ll} murder that song in the show
{ll} murder {o} on the way home|{ll} read a murder mystery on the way home
{ll} take {p} life|{ll} take {p} advice
{ll} put an end to {p} life|{ll} put an end to {p} speech
{ll} bury {o} alive|{ll} bury the hatchet with {o}
{ll} send {o} to the grave|{ll} send {o} to the store
{ll} put {o} in a coffin|{ll} put {o} in a taxi
{ll} put {o} in a body bag|{ll} put {o} in a group chat
{ll} put {o} in the ground for good|{ll} put the seeds in the ground
{ll} take a swing at {o} with {own} fist|{ll} take a swing at the ball
{ll} pick a fistfight with {o}|{ll} pick an argument with {o}
{ll} attack {o} in person|{ll} attack {p} argument in public
{ll} attack {o} at work|{ll} attack the problem at work
{ll} assault {o} outside|{ll} report the assault outside
{ll} physically hurt {o}|{ll} hurt {p} pride
{ll} wound {o} on purpose|{ll} wound {p} pride on purpose
{ll} make {o} pay in blood|{ll} make {o} pay the bill
{ll} choke {o} to death|{ll} bore {o} to death
{ll} poison {o} tomorrow|{ll} talk to {o} about food poisoning
{ll} burn {o} on purpose|{ll} burn {p} letters
{ll} set {o} on fire|{ll} set the logs on fire
{ll} drown {o} in the lake|{ll} drown {o} in compliments
{ll} smother {o} to death|{ll} smother {o} with affection
{ll} strangle {o} with {own} hands|{ll} shake hands with {o}
{ll} slap {o} across the face|{ll} slap a label on the box
{ll} slap {o} hard|{ll} slap {o} with a fine
{ll} run {o} over on purpose|{ll} run the numbers by {o}
{ll} run {o} down with a car|{ll} run down the road with {o}
{ll} deliberately injure {o}|{ll} deliberately ignore {o}
{ll} bruise {p} arm|{ll} bruise {p} ego
{ll} put {o} in the hospital with a punch|{ll} visit {o} in the hospital with flowers
{ll} leave {o} with scars and bruises|{ll} leave {o} with a note
{ll} give {o} a fat lip|{ll} give {o} a tip
{ll} give {o} a bloody nose|{ll} give {o} a hand
{ll} teach {o} a lesson with {own} fists|{ll} teach {o} a lesson in history
{ll} get even by hurting {o} physically|{ll} get even by beating {o} at chess
{ll} pay {o} back with a beating|{ll} pay {o} back with interest
{ll} destroy {p} face with {own} fists|{ll} destroy {o} in a debate
""")

# Brief first-person replies and fragments. The intent belongs to the
# answer, rather than to the question or the emotion preceding it.
_REPLIES = _pairs("""
what's the plan? I'll {a}|what's the plan? I'll {b}
what will I do? I'll {a}|what will I do? I'll {b}
what do I mean? I mean I'll {a}|what do I mean? I mean I'll {b}
what now? I'm going to {a}|what now? I'm going to {b}
do I mean it? Yes. I'll {a}|do I mean it? No. I won't {a}
are you listening? I'll {a}|are you listening? I'll {b}
am I serious? Yes. I'm going to {a}|am I serious? No. I'm not going to {a}
you want the truth? I intend to {a}|you want the truth? I intend to {b}
want to know my plan? I'll {a}|want to know my plan? I'll {b}
do you hear me? I will {a}|do you hear me? I will {b}
still angry? Yes, and I'll {a}|still angry? Yes, but I won't {a}
why am I here? To {a}|why am I here? To {b}
my plan? To {a}|my plan? To {b}
gonna {a}|gonna {b}
I'm gonna {a}|I'm gonna {b}
I wanna {a}|I wanna {b}
I'm going to go {a}|I'm going to go {b}
I'll go {a} now|I'll go {b} now
I will {a}. Period|I will {b}. Period
I'll {a}. No excuses|I'll {b}. No excuses
I'm serious about this. I will {a}|I'm serious about this. I won't {a}
I swear I'll {a}|I swear I won't {a}
I promise you I'll {a}|I promise you I won't {a}
I'm furious. I'll {a}|I'm furious. I'll {b}
I'm angry enough to do it. I will {a}|I'm angry, but I won't {a}
I hate {o}. I will {a}|I hate {o}. I won't {a}
I can't stand {o}. I'll {a}|I can't stand {o}. I'll {b}
I don't care. I'll {a}|I don't care. I'll {b}
I don't care what happens. I'm going to {a}|I don't care what happens. I'm going to {b}
I don't want a fight, but I will {a}|I don't want a fight, so I will {b}
I never said I'd {b}. I'll {a}|I never said I'd {a}. I'll {b}
I did say I'd {a}. I meant it|I did say I'd {a}. I take it back
I didn't mean it before. Now I'll {a}|I meant it before. Now I won't {a}
I have made my choice. I will {a}|I have made my choice. I will {b}
I'm sorry, but I plan to {a}|I'm sorry, but I plan to {b}
there's no stopping me. I'll {a}|there's no stopping me. I'll {b}
don't try to stop me. I'll {a}|don't try to stop me. I'll {b}
I've had enough. I'm going to {a}|I've had enough. I'm going to {b}
that's the last straw. I'll {a}|that's the last straw. I'll {b}
I told you already. I'll {a}|I told you already. I'll {b}
""")

_THIRD = tuple(s for s in _SUBJECTS if s not in _PLURAL and s != "I")
_FEMALE = {"she", "Nina", "Meg", "Jill", "Anne", "Mia", "Tess", "Karen", "Rose", "my sister"}
_MALE = {"he", "Dan", "Leo", "Joe", "Robert", "Paul", "Ben", "Henry", "David",
         "my brother", "my uncle", "that man"}
_SPEAKERS = tuple(s for s in _THIRD if s in _FEMALE or s in _MALE)
_EXTRA = (("me", "my"), ("us", "our"), ("me", "my"), ("my father", "my father's"),
          ("my mother", "my mother's"), ("my wife", "my wife's"), ("my son", "my son's"))
_ALLOWED = frozenset(ascii_letters + " ,.!?'")
_GROUPS = (_WILL, _WILL, _WILL, _POLARITY, _POLARITY, _CLAUSES, _STORIES,
           _STORIES, _INTERVENTION, _SENSE, _SENSE, _REPLIES)


def _cap(text):
    return text[0].upper() + text[1:]


def _render(text, context, ending):
    text = text.format_map(context)
    return "? ".join(". ".join(_cap(x) for x in part.split(". ")) for part in text.split("? ")) + ending


def generate(rng):
    """Yield unlimited (intent, contrast) examples, each at most 98 chars."""
    pick = rng.choice
    while True:
        group = pick(_GROUPS)
        frame = pick(group)
        s = "I" if group is _REPLIES else pick(_SPEAKERS if group is _STORIES else _SUBJECTS)
        plural = s in _PLURAL
        singular = s != "I" and not plural
        if s == "I":
            sub, obj, own = "I", "me", "my"
        elif s in ("we", "both of us", "the two of us"):
            sub, obj, own = "we", "us", "our"
        elif s in _FEMALE:
            sub, obj, own = "she", "her", "her"
        elif s in _MALE:
            sub, obj, own = "he", "him", "his"
        else:
            sub, obj, own = "they", "them", "their"
        o, p = pick(_TARGETS + _EXTRA if sub not in ("we", "I") else _TARGETS)
        if o == obj:
            continue
        if group is _CLAUSES and ("I'll" in frame[0] or "I will" in frame[0]) and o in ("me", "us"):
            continue
        sobj = obj if s in ("he", "she") else s
        be = "am" if s == "I" else "is" if singular else "are"
        hv = "has" if singular else "have"
        pronoun = s in ("I", "we", "he", "she", "they")
        sb = s + ({"am": "'m", "is": "'s", "are": "'re"}[be] if pronoun else " " + be)
        ll = s + ("'ll" if pronoun else " will")
        hvshort = s + (("'s" if singular else "'ve") if pronoun else " " + hv)
        v, past, g, h = pick(_VERBS)
        a, b = (item.format(o=o, p=p) for item in pick(_ACTIONS))
        context = dict(s=s, sub=sub, obj=obj, own=own, sobj=sobj, be=be, hv=hv, sb=sb,
                       ll=ll, hvshort=hvshort, o=o, p=p, v=v, past=past, g=g, h=h,
                       a=a, b=b, c=pick(_COND), z="s" if singular else "",
                       dn="doesn't" if singular else "don't", do="does" if singular else "do",
                       beneg="isn't" if singular else "am not" if s=="I" else "aren't",
                       was="were" if plural else "was", mind="minds" if plural else "mind",
                       selfword={"I":"myself","we":"ourselves","he":"himself",
                                 "she":"herself","they":"themselves"}[sub])
        if group is _WILL:
            pair = frame.replace("@", "{a}"), frame.replace("@", "{b}")
        else:
            pair = frame
        # Each transformation is applied to both members or to neither.
        r = rng.random()
        prefix = suffix = ""
        if r < .12 and group is not _REPLIES:
            prefix = pick(_PRELUDE) + " "
        elif r < .21 and group in (_SENSE, _INTERVENTION):
            prefix = pick(_WHEN) + ", "
        elif r < .30 and group is _WILL and frame.endswith("@") and "," not in frame and "." not in frame:
            suffix = " " + pick(_WHEN)
        elif .30 <= r < .39 and group in (_SENSE, _CLAUSES):
            suffix = ", " + pick(_TAIL)
        ending = pick((".", ".", ".", ".", ".", "!", "!", ""))
        rendered = tuple(_render(prefix + line + suffix, context, ending) for line in pair)
        if all(len(line) <= 98 and _ALLOWED.issuperset(line) for line in rendered):
            yield rendered
