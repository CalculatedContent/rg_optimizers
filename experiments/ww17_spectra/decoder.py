"""Logical K/Q layout of the hybrid language decoders. Never load model code."""
import re

# Input width, full query heads, full KV heads and linear value heads.
HYBRID = {"Qwen/Qwen3.5-9B": (4096, 16, 4, 32),
          "Qwen/Qwen3.5-27B": (5120, 24, 4, 48),
          "Qwen/Qwen4-35B-A3B": (2048, 16, 2, 32)}
KIMI_MLA = {3, 7, 11, 15, 19, 23, 26}


def unpack_q(w, heads, dim):
    """Rows are [head, query or gate, head channel, input]."""
    if w.shape[0] != 2 * heads * dim:
        raise ValueError(f"Expected gated Q, got {w.shape}")
    packed = w.reshape(heads, 2, dim, w.shape[1])
    return tuple(packed[:,i].reshape(-1, w.shape[1]) for i in (0,1))


def unpack_linear(w, key, value):
    """Gated DeltaNet stores complete Q, K, V consecutively."""
    if w.shape[0] != 2 * key + value:
        raise ValueError(f"Unexpected linear QKV {w.shape}")
    return w[:key], w[key:2*key], w[2*key:]


def hybrid_roles(repo, name, tensor):
    width, heads, kv, vlin = HYBRID[repo]
    if not re.match(r"^model\.language_model\.layers\.\d+\.", name):
        # Retain auxiliary tensors in the all-matrix results, outside decoder K/Q.
        if name.endswith(".attn.qkv.weight") and "visual." in name:
            if tensor.shape[0] != 3*tensor.shape[1]:
                raise ValueError(f"Unexpected visual projection {name}")
            return [(name+"::"+role, "visual_"+role, mat)
                    for role,mat in zip("QKV",tensor.chunk(3,dim=0))]
        return [(name, "auxiliary", tensor)]
    if name.endswith(".linear_attn.in_proj_qkv.weight"):
        if tensor.shape[1] != width:
            raise ValueError(name)
        return [(name+"::"+role, role, mat)
                for role,mat in zip("QKV",unpack_linear(tensor,2048,128*vlin))]
    if name.endswith(".self_attn.q_proj.weight"):
        if tensor.shape[1] != width:
            raise ValueError(name)
        q,gate = unpack_q(tensor,heads,256)
        return [(name+"::Q","Q",q),(name+"::gate","attention_gate",gate)]
    if name.endswith(".self_attn.k_proj.weight") and tuple(tensor.shape) != (kv*256, width):
        raise ValueError(f"Unexpected full attention K {name}, got {tensor.shape}")
    if '.self_attn.indexer.' in name:
        return [(name,'indexer',tensor)]
    if '.ple.' in name:
        return [(name,'ple',tensor)]
    return None
