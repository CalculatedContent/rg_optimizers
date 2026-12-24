import torch,tempfile,json
from pathlib import Path
from transformers import GPT2Config
from tokenizers import Tokenizer,models
import huggingface_hub as hub
import extra
torch.manual_seed(7)
cfg=GPT2Config(n_layer=1,n_embd=8,n_head=2,n_positions=16,vocab_size=32,activation_function='gelu',tie_word_embeddings=True)
s={'embed.W_E':torch.randn(32,8),'pos_embed.W_pos':torch.randn(16,8),'ln_final.w':torch.ones(8),'ln_final.b':torch.zeros(8),'unembed.b_U':torch.randn(32)}
s['unembed.W_U']=s['embed.W_E']
for j in [1,2]:
    s[f'blocks.0.ln{j}.w']=torch.ones(8);s[f'blocks.0.ln{j}.b']=torch.zeros(8)
for ch in 'QKV':
    s['blocks.0.attn.W_'+ch]=torch.randn(2,8,4)
    s['blocks.0.attn.b_'+ch]=torch.randn(2,4)
s['blocks.0.attn.W_O']=torch.randn(2,4,8)
s['blocks.0.attn.b_O']=torch.randn(8)
s['blocks.0.attn.IGNORE']=torch.tensor(-torch.inf)
for n,a,b in [('in',8,32),('out',32,8)]:
    s['blocks.0.mlp.W_'+n]=torch.randn(a,b)
    s['blocks.0.mlp.b_'+n]=torch.randn(b)
with tempfile.TemporaryDirectory() as folder:
    tmp=Path(folder)
    hub.hf_hub_download=lambda owner,path,**kwargs: str(tmp/path)
    Tokenizer(models.WordLevel(vocab={'x':0},unk_token='x')).save(str(tmp/'tokenizer.json'))
    cfg.to_json_file(tmp/'config.json')
    torch.save(s,tmp/'test.pt')
    model,tok=extra.load(extra.SUBMARAT,tmp/'test.pt',folder)
    x=torch.tensor([[1,2,4,8]])
    pred=model(x).logits
    ref=model.transformer(x).last_hidden_state@s['embed.W_E'].T+s['unembed.b_U']
    torch.testing.assert_close(pred,ref)
    print('Strict restore, tied embedding and nonzero bias match reference logits')
