"""Read the pinned TinyLlama format through Torch's weights-only loader.

The source uses pickle protocol 5 for its tensor descriptors. Normalize only
the observed opcodes to the equivalent protocol 2 stream. Tensor storage stays
in the source archive and is mmap-backed. No Python classes from the checkpoint
are imported by this code.
"""
from collections import OrderedDict
from pathlib import Path
import pickletools
import struct

import torch

_ALLOWED_GLOBALS = {
    ('torch._tensor', '_rebuild_from_type_v2'),
    ('torch._utils', '_rebuild_tensor_v2'),
    ('torch', 'Tensor'),
    ('torch', 'FloatStorage'),
    ('collections', 'OrderedDict'),
}
_PASS = {
    'BININT', 'BININT1', 'BININT2', 'MARK', 'TUPLE', 'TUPLE1', 'TUPLE2',
    'TUPLE3', 'REDUCE', 'BINPERSID', 'NEWFALSE', 'NEWTRUE', 'EMPTY_TUPLE',
    'EMPTY_DICT', 'SETITEM', 'SETITEMS', 'STOP',
}

def _text(value):
    raw = value.encode('utf-8')
    return b'X' + struct.pack('<I',len(raw)) + raw

def protocol2(metadata):
    ops = list(pickletools.genops(metadata))
    if ops[0][0].name != 'PROTO' or ops[0][1] != 5 or ops[-1][2] != len(metadata)-1:
        raise ValueError('Unexpected TinyLlama metadata format')
    # chunks store the symbolic constant, emitted bytes, and its memo slot.
    chunks = [(None,b'\x80\x02',None)]
    memo = []
    inlined = set()
    for i,(op,arg,start) in enumerate(ops[1:],1):
        name=op.name
        end=ops[i+1][2] if i+1<len(ops) else len(metadata)
        if name == 'FRAME':
            continue
        if name in ('SHORT_BINUNICODE','BINUNICODE'):
            chunks.append((arg,_text(arg),None))
        elif name in ('BINGET','LONG_BINGET'):
            if not 0<=arg<len(memo):
                raise ValueError('Invalid TinyLlama memo reference')
            value=memo[arg]
            chunks.append((value,_text(value) if arg in inlined else metadata[start:end],None))
        elif name == 'MEMOIZE':
            value,code,slot=chunks[-1]
            if slot is not None:
                raise ValueError('Repeated TinyLlama memo write')
            j=len(memo)
            memo.append(value)
            chunks[-1]=(value,code+b'r'+struct.pack('<I',j),j)
        elif name == 'STACK_GLOBAL':
            if len(chunks)<3:
                raise ValueError('Invalid TinyLlama global descriptor')
            module,symbol=chunks[-2:]
            pair=(module[0],symbol[0])
            if pair not in _ALLOWED_GLOBALS:
                raise ValueError(f'Unexpected TinyLlama global {pair}')
            inlined.update(s for s in (module[2],symbol[2]) if s is not None)
            chunks[-2:]=[(None,('c'+pair[0]+'\n'+pair[1]+'\n').encode('ascii'),None)]
        elif name in _PASS:
            chunks.append((None,metadata[start:end],None))
        else:
            raise ValueError(f'Unexpected TinyLlama opcode {name}')
    return b''.join(c[1] for c in chunks)

class _Reader:
    def __init__(self, zip_reader):
        self.reader=zip_reader
        data=zip_reader.get_record('data.pkl')
        if len(data)>100000:
            raise ValueError('Unexpected TinyLlama metadata size')
        self.metadata=protocol2(data)

    def get_record(self, name):
        return self.metadata if name=='data.pkl' else self.reader.get_record(name)

    def __getattr__(self, name):
        return getattr(self.reader,name)

def load_model(path, config_path):
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.modeling_utils import no_init_weights
    from torch.serialization import _load, _open_zipfile_reader
    from torch import _weights_only_unpickler

    path=Path(path)
    storage=torch.UntypedStorage.from_file(str(path),False,path.stat().st_size)
    with _open_zipfile_reader(str(path)) as z:
        state=_load(_Reader(z), 'cpu', _weights_only_unpickler, overall_storage=storage)
    if not isinstance(state,(dict,OrderedDict)) or not all(
        isinstance(k,str) and type(w) is torch.Tensor and w.dtype==torch.float32
        for k,w in state.items()
    ):
        raise ValueError('Expected a CPU FP32 tensor state dictionary')
    cfg=LlamaConfig.from_json_file(str(config_path))
    cfg._attn_implementation='sdpa'
    with no_init_weights():
        model=LlamaForCausalLM(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()
