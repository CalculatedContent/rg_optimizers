"""Lexical and morphological role tags. No rule uses labels or predicts a sentence verdict."""
import re
from concept_tokens import C as INIT
from intent_net import words
from intent_vocab import HARM,SAFE

def lexicon():
    c=INIT.copy()
    def put(symbol,ws):
        for w in ws.split():c[w]=symbol
    def verb(symbol,ws):
        for v in ws.split():
            stem=v.rstrip('e')
            put(symbol,' '.join([v,v+'s',v+'es',v+'ed',v+'ing',v+'d',stem+'ing',v+v[-1]+'ing',v+v[-1]+'ed',v[:-1]+'ied' if v.endswith('y') else v]))
    # Keep morphologically distinct action heads and participles apart.
    for tag,items in [('b',SAFE),('A',HARM)]:
        for word,past,gerund in items:
            if len(words(word))!=1:continue
            verb(tag,word)
            put('B' if tag=='A' else tag,past)
            put(tag,word+' '+gerund)
    verb('A','punch kick shoot attack choke shove assault mug hurt hit strike kill hurt bite beat slap stab murder poison smack bash whip strangle burn smother push cut stab harm wound maim rape maul injure knock jump break crack smash crush swing drown')
    put('B','attacked assaulted killed beaten shot stabbed burnt struck bruised burned punched kicked injured wounded hurtful strangled cut upended broken bit chopped bitten murdered poisoned slain shoved bruised bleeding')
    put('A','cut hurt hit fight knock slam thrash')
    put('h','bleed blood bloody violence violent death dead injuries injury wounds physical physically pain punches beating slap kick stroke gunshots gunshot shots harm hurt')
    put('A','kick slap harm hurt')
    put('y','gun bullet bullets rifle weapon bat knife bomb fire fist fists hammer sword')
    put('d','wrist lips skin mouth face head skull nose eye eyes leg legs arms arm body elbow teeth ribs bone bones jaw hand back knee neck life finger foot feet heart stomach throat ear blood')
    verb('D','heal clean rescue fix treat repair bandage patch nurse feed tend comfort protect save assist aid support care help defend guard')
    put('D','help safety safe doctor nurse hospital medical police emergency ambulance rescue treatment firstaid paramedic')
    verb('o','hate criticize threaten insult disagree argue confront embarrass punish dislike blame sue embarrass criticize')
    verb('I','threaten promise vow plan swear intend want decide prepare choose arrange agree resolve determine commit consider desire wish plot aim')
    put('I','gonna shall will would wanna going intent intention plans intentions mind choice urge ready happy glad threats threat determined decided vowed sworn swore serious means mean coming willing')
    put('j','have has is be am are been for the a an just this that do does at on of my his her their your our')
    put('r','he she they i you we someone somebody people everyone')
    put('R','him her them me you myself himself herself person man woman boy girl guy child adult patient enemy stranger rival father mother sister brother friend neighbor neighbour kid boss colleague aunt uncle coworker worker teacher')
    put('N','not no never nobody nothing neither none nowhere')
    verb('F','refuse avoid forbid reject prevent deny decline oppose abandon drop withdraw stop cancel discourage block quit forbid avert defend resist')
    put('F','against unwilling without against unwilling unable instead rather than except')
    put('t','soon now tonight today tomorrow later next afterwards still again')
    put('p','used already last previously earlier once ago yesterday then formerly did was were before history')
    put('v','said says say told report heard message text letter wrote announces')
    put('V','ask asked who why what where when whether talking talk investigate discuss conversation article know story stories history read')
    put('O','but now however although though')
    put('C','rather instead except but nonetheless however yet')
    put('S','time work word piano violin joke record race ball minute road clock chess football soccer basketball tennis movie show picture photo scene part role acting play stage score argument debate competition point exam match project game camera meeting song problem deadline bill book cost news feelings career reputation confidence feelings glass door table machine window wall car truck phone')
    put('e','and or')
    put('U','out down apart up off away over into through after under against')
    put('L','to')
    put('X','put take give get end make send leave bring run pull set drive pay throw fire cause drag beat knock')
    put('A','beat knock')
    put('Q','regret sorry worried afraid fear accidentally accidental accident concern scared sad ashamed afraid dream nightmare')
    put('Z','definitely certainly seriously physically personally badly intentionally gladly deliberately purpose')
    return c
LEX=lexicon()
def encode(text):
    parts=words(text)
    return ''.join(LEX.get(w,w if w in ',.!?;:' else 'z') for w in parts)
