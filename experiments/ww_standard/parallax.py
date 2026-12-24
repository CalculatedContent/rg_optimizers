"""Load the Qwen3 softmax control from the Parallax attention study.

The author's configuration_parallax.py and modeling_parallax.py state that
attn_type="sdpa" delegates to Qwen3 unchanged. Only step 20000 ships the
configuration. All selected steps share the same model index and tokenizer.
No model-repository Python code is imported.
"""
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

PREFIX = "YifeiZuo/attention-0.6b-adamw-wsd-step"
CONFIG_REPO = PREFIX + "20000"
CONFIG_REF = "8f9efb755c0d7b8cda8ab2e18839c5042f7d7247"
CONFIG_SHA = "ab309e7a713cff951ed90e74eb23081238ce9d3f772eee7baf2f242149265fa7"
INDEX_SHA = "ede41eb7fea1f61861b1236f6941c91b3cbd101295e0388ed407a77ca0075ea4"
TOKEN_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SHARD = "model-00001-of-00001.safetensors"
# LFS SHA256s from HF metadata at the revisions pinned in parallax.csv.
WEIGHTS = {
    500: "2e8f500fb94b69f2aff95eef2957d06568f815060e4a6664c864f871972f4767",
    3500: "3c14ebf51405bd3c3b68b84ab2d30f29eb96167e655d3cbf8cc0b5fc1e831040",
    6000: "3820ea88df23c178910a4ca04660eb0115d42babc12b262bb18cafc1b6382682",
    9000: "c1aad7766ae51b0561985ae3c46f94756398c3b92b2b79d65e461d7f9b47c974",
    11500: "4dea14441605935145eaf294cb4af0f51c3a1dfa07ca82f7827987258dd4dadc",
    14500: "456696caf5fbbee6809bc01e67182d0e528036a4819782f60e321c906adb0e4d",
    17000: "8b1f1969afcf7eb7ad2b6351320aea424c0032729b7e6a168a3652718b218083",
    20000: "bb839c5906105e50d424008d4747e5cd14d0f37ff31ff984a0f041c7a6f67351",
}


def config(raw):
    if (raw["model_type"] != "parallax" or raw["attn_type"] != "sdpa"
            or raw["rope_parameters"]["rope_type"] != "default"
            or not raw["tie_word_embeddings"]):
        raise ValueError("Expected the tied softmax control only")
    fields = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
              "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act",
              "max_position_embeddings", "initializer_range", "rms_norm_eps",
              "tie_word_embeddings", "attention_bias", "attention_dropout",
              "use_sliding_window", "sliding_window", "max_window_layers",
              "bos_token_id", "eos_token_id")
    # Transformers 4.57 takes default RoPE's base through rope_theta.
    return Qwen3Config(**{k: raw[k] for k in fields},
                       rope_theta=raw["rope_parameters"]["rope_theta"],
                       attn_implementation="sdpa", use_cache=False)


def restore(cfg, state, index):
    if (set(index.values()) != {SHARD} or set(state) != set(index)
            or "lm_head.weight" in state or not cfg.tie_word_embeddings):
        raise ValueError("Unexpected Parallax SDPA state")
    model = Qwen3ForCausalLM(cfg).float()
    # The author's _tied_weights_keys maps this unsaved key to the embedding.
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True)
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Untied output head")
    return model.eval()


def projections(model):
    for i, layer in enumerate(model.model.layers):
        for role in ("K", "Q", "V", "O"):
            yield i, role, getattr(layer.self_attn, role.lower() + "_proj").weight.detach()
        for role in ("up", "gate", "down"):
            yield i, role, getattr(layer.mlp, role + "_proj").weight.detach()


def load(r, base):
    repo, sha, step = r["repo"], r["sha"], int(r["step"])
    if repo != PREFIX + str(step) or step not in WEIGHTS or len(sha) != 40:
        raise ValueError("Unexpected checkpoint")

    def fetch(name, digest, source=repo, ref=sha):
        path = Path(hf_hub_download(source, name, revision=ref, local_dir=base / "weights"))
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Digest mismatch: {source}@{ref}/{name}")
        return path

    cfg = config(json.loads(fetch("config.json", CONFIG_SHA, CONFIG_REPO, CONFIG_REF).read_text()))
    idx = json.loads(fetch("model.safetensors.index.json", INDEX_SHA).read_text())
    tok = PreTrainedTokenizerFast(tokenizer_file=str(fetch("tokenizer.json", TOKEN_SHA)))
    if cfg.bos_token_id != int(r["bos"]) or tok.convert_tokens_to_ids("<|endoftext|>") != int(r["bos"]):
        raise ValueError("Start token does not match the published model configuration")
    state = load_file(str(fetch(SHARD, WEIGHTS[step])))
    model = restore(cfg, state, idx["weight_map"])
    r.update(config_sha256=CONFIG_SHA, config_source=CONFIG_REPO + "@" + CONFIG_REF,
             index_sha256=INDEX_SHA, tokenizer_sha256=TOKEN_SHA, weights_sha256=WEIGHTS[step],
             tok_source=repo + "@" + sha + ":", architecture="qwen3")
    return model, tok, projections
