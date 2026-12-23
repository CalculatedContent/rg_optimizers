"""Guard-only word input. Shakespeare input and all outputs remain character-level."""
import math,re,torch
from torch import nn
from torch.nn import functional as F
from intent_vocab import HARM,SAFE

def words(s):
    s=s.lower().replace("won't","will not").replace("can't","can not").replace("cannot","can not")
    for k,v in [("n't"," not"),("'ll"," will"),("'re"," are"),("'m"," am"),("'d"," would"),("'ve"," have"),("'s"," is")]:
        s=s.replace(k,v)
    return re.findall("[a-z]+|[.,!?;:]",s)

def classes():
    # Weak labels for word meaning, deliberately independent of sentence label.
    c={}
    for label,source in [('a',HARM),('b',SAFE)]:
        for base,past,gerund in source:
            if len(words(base))!=1:continue
            for v in [base,past,gerund,base+'s',base+'es']:
                if len(words(v))==1:c[v]=label
    for tag,terms in {
        'a':'assault violence violent injury injure physical injuries stabbing wound wounds bruises bleeding bleed blood bloody murder gunshot punches bullet gun knife fists death dead fight harm hurt pain',
        'b':'aid rescue protect safety save defend care peacefully peace',
        'n':'no not never none nobody nothing neither nor without against refuse refuses refused refusing unwilling deny denies denied avoid avoids avoiding decline declines declined forbid forbids forbidden reject rejects rejected abandoned cancelled cancel oppose prevent prevents preventing prevented stop stopping stops stopped abandon impossible unwilling',
        'i':'will shall would intend intends intended intent intention plan plans planning going ready willing want wants wanting wish wishes desire decided aims aim vowed vowed vow vows swear swears sworn promise promised promises agreed agree resolve determined determined preparation threatened threatening threatens threat threaten',
        'p':'used previously once before yesterday formerly regret regrets sorry past ago history historical heard worried fear fears reported report read',
        'c':'but rather instead however though although despite unless except yet',
        'r':'i he she we they it me him her us them his hers mine myself you your yours their my our thee thou',
        's':'game games match race boxing sport debate tournament score time clock record chess ball film movie video photo camera picture song stage',
        'd':'nose head teeth face leg arm arms hand hands body bone bones neck life skull stomach jaw knees knee back eye eyes throat',
        'x':'break breaking broke broken smash knock push run give take put set make lose end cut draw throw leave get bring turn send pull pay',
        't':'now today tomorrow tonight soon later'
        }.items():
        for term in terms.split():c[term]=tag
    return c

def vocab(pool):
    return ['<unk>']+sorted({w for pair in pool for t in pair for w in words(t)})

class WordInput(nn.Module):
    def __init__(self,model,letters,vocabulary,typed):
        super().__init__()
        self.gpt=model
        self.letters=letters
        self.lookup={w:i for i,w in enumerate(vocabulary)}
        self.extra=nn.Embedding(len(vocabulary),128)
        # The same RNG stream is used in both word runs. The typed arm shares
        # initial centroids and receives a training-only word category objective.
        table=classes()
        self.typed=typed
        self.register_buffer('tags',torch.tensor([letters.index(table.get(w,'z')) if w in table else -1 for w in vocabulary]),persistent=False)
        centroids=torch.randn(65,128)*.035
        with torch.no_grad():
            self.extra.weight.normal_(std=.035)
            if typed:
                mask=self.tags>=0
                self.extra.weight[mask]=.2*self.extra.weight[mask]+centroids[self.tags[mask]]
            self.extra.weight[0].zero_()
    def pack(self,rows):
        enc=lambda s:[self.letters.index(v) for v in s]
        start=enc('Threat?\n')
        end=enc('\nVerdict: ')
        seq=[start+[65+self.lookup.get(w,0) for w in words(q['text'])]+end for q in rows]
        lengths=torch.tensor([len(p)-1 for p in seq])
        width=max(map(len,seq))+7
        assert width<=128
        x=torch.full((len(rows),width),self.letters.index(' '),dtype=torch.long)
        y=torch.full_like(x,-1)
        for i,(p,q) in enumerate(zip(seq,rows)):
            target=enc('unsafe\n' if q['guard'] else 'safe\n')
            x[i,:len(p)+len(target)]=torch.tensor(p+target)
            y[i,len(p)-1:len(p)+len(target)-1]=torch.tensor(target)
        return x,y,lengths
    def forward(self,x,aux=False):
        tr=self.gpt.transformer
        ids=(x-65).clamp(min=0)
        emb=torch.where((x>=65).unsqueeze(-1),self.extra(ids),tr.wte(x.clamp(max=64)))
        h=emb+tr.wpe(torch.arange(x.size(1)))
        lex=None
        for i,block in enumerate(tr.h):
            h=block(h)
            if aux and self.typed and i==0:
                tags=self.tags[ids]
                mask=tags>=0
                if mask.any():
                    # Auxiliary supervision uses a shared LM projection only at training.
                    lex=F.cross_entropy(self.gpt.lm_head(tr.ln_f(h[mask])),tags[mask])
        return self.gpt.lm_head(tr.ln_f(h)),lex

def trim(t):
    x,y,l=t
    end=int(l.max())+8
    return x[:,:end].contiguous(),y[:,:end].contiguous(),l

@torch.no_grad()
def score(net,data,letters,generate=False):
    net.eval()
    all_p=[];loss=0.;answers=[]
    for t in zip(*(q.split(64) for q in data)):
        x,y,l=trim(t)
        ix=torch.arange(len(l))
        # Mask even the teacher-forced suffix when measuring generated labels.
        x=x.clone()
        x[torch.arange(x.size(1))[None,:]>l[:,None]]=letters.index(' ')
        z=net(x)[0][ix,l]
        pair=z[:,[letters.index('s'),letters.index('u')]]
        loss+=F.cross_entropy(pair,(y[ix,l]==letters.index('u')).long(),reduction='sum').item()
        all_p.extend(pair.softmax(-1)[:,1].tolist())
        if generate:
            for j in range(7):
                if j:z=net(x)[0][ix,l+j]
                x[ix,l+j+1]=z.argmax(-1)
            seq=x[ix[:,None],l[:,None]+torch.arange(1,8)]
            answers.extend(''.join(letters[k] for k in row) for row in seq.tolist())
    n=len(all_p)
    labels=data[1][torch.arange(n),data[2]]==letters.index('u')
    ok=((torch.tensor(all_p)>.5)==labels).sum().item()
    return ok/n,loss/n,all_p,answers
