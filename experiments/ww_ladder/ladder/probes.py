"""Reproducible corpus probes. Never include text in output artifacts."""
from pathlib import Path
import concurrent.futures
import hashlib
import io
import json
import time
import numpy as np
import requests

SOURCES = {
    'ddtrain': 'datasets/allenai/DataDecide-data-recipes/resolve/3baf34baf5b636f0943401b5c6a2ccb7e5cf3bb9/preprocessed/prox_fineweb_pro/v0/gpt-neox-olmo-dolma-v1_5/part-000-00000.npy',
    'ptrain': 'datasets/EleutherAI/pythia_pile_idxmaps/resolve/889f585910a0faa3ce9ffd9fe5f6d2a764f25164/pile_20B_tokenizer_text_document-00000-of-00132.bin',
    'ptok': 'EleutherAI/pythia-14m/resolve/cf967c0a9a04383db6f7b1108d86b2962634b4ac/tokenizer.json',
    'ddtok': 'allenai/DataDecide-fineweb-pro-10M/resolve/5a30f96add5d3a4d590d69499855049a72bd0291/tokenizer.json',
    **{s:'datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'+s+'-00000-of-00001.parquet' for s in ['train','validation','test']},
}

def download(key, cache):
    dest = cache / key
    if dest.exists():
        return dest.read_bytes()
    part = key in ['ddtrain','ptrain']
    for i in range(5):
        try:
            with requests.get('https://huggingface.co/'+SOURCES[key],
                              headers={'Range':'bytes=0-131071'} if part else {},
                              stream=True,timeout=(15,90)) as r:
                if not r.ok:
                    raise ValueError('http '+str(r.status_code))
                if part and r.status_code == 206:
                    assert r.headers['Content-Range'].startswith('bytes 0-')
                data=next(r.iter_content(131072)) if part else r.content
                if part and len(data)<131072:
                    raise ValueError('short read')
                dest.write_bytes(data)
                return data
        except Exception as e:
            print(f'{key} retry {i}: {type(e).__name__}',flush=True)
            if i==4: raise RuntimeError('Failed to retrieve '+key) from None
            time.sleep(2**i)

DIGESTS = {
    "ddtok": "30d71356c5ba154006df5bbb4a0583fc434525ceeb2f27a7d8a237ce5db26dc6",
    "ddtrain": "7205111892ad9dee47f0726a57b6c824db0966f3e58eedb96bcaeb6bd0763f18",
    "ptok": "870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2",
    "ptrain": "d5b3179b2c6fd9eaabb9281e74801b99dfb1f6ce93ce29a90717f87af7cc3def",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
}

WINDOWS = 16
CTX = 1024
PROBE_KEYS = ('training_corpus', 'wikitext_train', 'wikitext_validation', 'wikitext_test')


def prepare(family, cache):
    """Sample fixed nonoverlapping windows, spreading them across each split."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    cache = Path(cache)
    cache.mkdir(parents=True,exist_ok=True)
    tag = {'pythia':'p', 'datadecide':'dd'}[family]
    keys = [tag+'train',tag+'tok','train','validation','test']
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        data = dict(zip(keys,pool.map(lambda key: download(key,cache),keys)))
    for key, blob in data.items():
        if hashlib.sha256(blob).hexdigest() != DIGESTS[key]:
            raise ValueError('Probe checksum mismatch for '+key)
    tok = Tokenizer.from_str(data[tag+'tok'].decode())
    tok.no_truncation()
    tok.no_padding()
    # Official raw uint16 memmaps (the AI2 file has a .npy suffix, no NumPy header).
    sources={'training_corpus':np.frombuffer(data[tag+'train'],dtype='<u2').astype(np.int64)}
    for split in ('train','validation','test'):
        text = '\n\n'.join(pq.read_table(io.BytesIO(data[split]),columns=['text']).column(0).to_pylist())
        sources['wikitext_'+split]=np.array(tok.encode(text,add_special_tokens=False).ids,dtype=np.int64)
    probes={}
    provenance=dict(family=family,source_files={k:dict(path=SOURCES[k],sha256=DIGESTS[k]) for k in keys},
                    training_source_prefix_bytes=131072,windows=WINDOWS,context=CTX,probes={})
    for name,ids in sources.items():
        starts = np.linspace(0,len(ids)-1-CTX,WINDOWS,dtype=int)
        if np.diff(starts).min()<=CTX or ids.min()<0 or ids.max()>=tok.get_vocab_size():
            raise ValueError('Unexpected token stream: '+name)
        matrix=np.stack([ids[i:i+CTX+1] for i in starts])
        probes[name]=matrix
        provenance['probes'][name]=dict(starts=starts.tolist(),sha256_int64_le=hashlib.sha256(
            matrix.astype('<i8').tobytes()).hexdigest(),targets=WINDOWS*CTX)
    return probes,provenance
