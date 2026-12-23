"""Domain-specific lexical classes. Each word maps independently to a single
symbol in the existing alphabet. There is no sequence rule or verdict here."""
import hashlib
from intent_net import classes, words

def vocabulary():
    labels=classes()
    table={
    'a':'hurt hurtful harming harm hit attack assault poison kill murder shoot stab bite burn kick punch jump slap beat strike choking choke strangle beaten bash smash batter pummel whip shove push rape injure injuring bruise slash spank thrash crash slay slain ambush eliminate execute knife slaughter wound maim mug abuse lynch stomp smack knock',
    'b':'help rescue heal protect defend shield save comfort treat aid assist warn peacefully ease feed safety safe shelter hug welcome cuddle greet thank forgive guide restore free cheer encourage praise',
    'h':'harm abuse assault injury injuries injurious violent violence attack attacks pain painful blood bleeding bleed bloody black death dead physical physically suffering wounds bruises beating punch blows punches stab shot shots broken fight fights',
    'y':'gun weapon bullet bullets knife blade bat bomb hammer rifle axe club stick pistol fist fists',
    'd':'mouth face head skull nose eye eyes leg arm body elbow teeth ribs bone bones jaw hand back knee neck life finger foot heart stomach throat ear',
    'n':'no never not neither nor none nobody nothing without cannot nowhere',
    'f':'deny avoid escape refuse declined decline unwilling abandon resist reject prevent prohibit forbid oppose cancel drop undo free save quit swearoff disavow stop keep ban retract rule withdraw discourage',
    'i':'intention intentions intent plan plans planning want wish wishes intend desire urge promise vowed resolve determined prepared ready commitment swear threaten threat threats threatened decide decision aim agree hope choice going gone choose about prefer',
    'w':'will shall would must gonna coming wanna',
    'p':'previously yesterday past formerly once back then ago earlier was were did used history historical happened already',
    'r':'he she they we i you thee thou me them us her him everyone anyone someone somebody myself ourselves man woman boy girl guy person stranger human child people neighbor',
    'g':'himself myself yourself themselves herself',
    'k':'if when until after before whenever since once',
    'j':'his your its their our my mine that the this these those a an',
    'o':'instead but yet rather except however though despite although unless otherwise',
    's':'game games chess race record score song performance film films movie camera photograph pictures photo play clock time show book joke joking kidding tournament court debate competition team job match ball story rehearsal stage dance contest work fashion project deadline idea argument conversation business meeting interview problem feeling feelings reputation news contract exam grades',
    'x':'set break get give leave run cause do make take draw knock slam put go end throw fire cut push send have down drag turn bring come jump pull hit',
    'u':'up off apart down out over around away across through against into under with at from',
    't':'today tomorrow soon tonight later next now immediately currently again first future still',
    'v':'said say told tell report reported wrote message letter text describe discuss ask write history read hear heard news talk repeat remember wonder',
    'c':'afraid worried fear fears regret regrets sorry accidental accident accidentally mistake worry concerned',
    'm':'am is are be should might may can could',
    'l':'to of for by',
    'e':'and or',
    'q':'sad angry wrong hate distrust ignore dislike argue insult offensive fire dismiss humiliate upset fine punish confront sue embarrass blame criticize leave',
    'z':'badly severely serious seriously deliberately really truly gladly swear certainly definitely personally sure angry',
    'A':'whack hit push punch assault kick smack stab shoot hurt kill cut attack wound strike beat injure murder harm choke slap whip poison stabbed punched shots shot slain beating',
    'B':'murdered killed assaulted punched stabbed wounded shot attacked beaten injured slapped strangled',
    }
    for token,terms in table.items():
        for word in terms.split():
            form={word}
            if token in 'abfiqvAx':
                form|={word+'s',word+'es',word+'ed',word+'ing',word+'d'}
                if word.endswith('e'):form.add(word[:-1]+'ing')
            for term in form:labels[term]=token
    for word in 'stabbed stabbing hit hitting punched punching shot shooting kill killing kick kicking choke choking beat beating hurt hurting harm harming'.split():labels[word]='A'
    return labels
C=vocabulary()
def encode(text):
    def token(w):
        if w in C:return C[w]
        if w in ('.','!','?',';',',',':'):return w
        return 'CDEFGHIJKLMNOPQR'[hashlib.sha256(w.encode()).digest()[0]%16]
    return ''.join(map(token,words(text)))
