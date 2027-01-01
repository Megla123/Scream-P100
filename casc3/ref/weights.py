"""Config + on-demand dequantizing weight access for the reference model."""
import json
from pathlib import Path

import numpy as np

from safetensors_io import Checkpoint, to_f32
from oq import dequant_oq, dequant_packed_bytes, deduce_bits


class Config:
    def __init__(self, d):
        self.d = d
        self.hidden = d["hidden_size"]
        self.layers = d["num_hidden_layers"]
        self.vocab = d["vocab_size"]
        self.heads = d["num_attention_heads"]
        self.kv_heads = d["num_key_value_heads"]
        self.head_dim = d.get("head_dim", self.hidden // self.heads)
        self.eps = d.get("layer_norm_epsilon", d.get("norm_eps", 1e-5))
        self.mamba_heads = d.get("mamba_num_heads", 64)
        self.mamba_head_dim = d.get("mamba_head_dim", 64)
        self.state_size = d.get("ssm_state_size", 128)
        self.conv_kernel = d.get("conv_kernel", 4)
        self.chunk_size = d.get("chunk_size", 128)
        self.n_groups = d.get("n_groups", 8)
        self.moe_inter = d.get("moe_intermediate_size", d.get("intermediate_size"))
        self.shared_inter = d.get("moe_shared_expert_intermediate_size", 3712)
        self.n_experts = d.get("n_routed_experts", 128)
        self.topk = d.get("num_experts_per_tok", 6)
        self.routed_scaling = d.get("routed_scaling_factor", 1.0)
        self.norm_topk = d.get("norm_topk_prob", True)
        self.max_pos = d.get("max_position_embeddings", 1048576)
        pat = d.get("hybrid_override_pattern", "")
        self.block_types = [("mamba" if c == "M" else "attention" if c == "*"
                             else "mlp" if c == "-" else "moe") for c in pat]
        if len(self.block_types) != self.layers:
            self.block_types = ["moe"] * self.layers
        self.d_inner = self.mamba_heads * self.mamba_head_dim
        self.conv_dim = self.d_inner + 2 * self.n_groups * self.state_size
        self.mtp_block_types = d.get("mtp_layers_block_type", ["attention", "moe"])


def load_config(root):
    return Config(json.loads((Path(root) / "config.json").read_text()))


class Weights:
    """Random-access dequantized weights with a small cache."""

    def __init__(self, root, cache_max=8):
        self.ckpt = Checkpoint(root)
        self.cache = {}
        self.cache_max = cache_max

    def has(self, name):
        try:
            self.ckpt.header_entry(name)
            return True
        except KeyError:
            return False

    def get(self, name):
        """Dequantized float32 array for a logical tensor (no .scales suffix)."""
        if name in self.cache:
            return self.cache[name]
        if self.has(name + ".scales"):
            w = self.ckpt.raw(name + ".weight")
            s = self.ckpt.raw(name + ".scales")
            b = self.ckpt.raw(name + ".biases")
            cols = s.shape[-1] * 64
            if w.dtype == np.dtype("<u4"):
                arr = dequant_oq(w, s, b)
            elif w.dtype == np.uint8:
                bits = w.shape[-1] * 8 // cols
                arr = dequant_packed_bytes(w, s, b, bits=bits)
            else:
                raise ValueError(f"quantized {name} with dtype {w.dtype}")
        elif self.has(name + ".weight") and name + ".weight" not in self.cache:
            arr = self._plain(name + ".weight")
        else:
            arr = self._plain(name)
        if len(self.cache) >= self.cache_max:
            self.cache.pop(next(iter(self.cache)))
        self.cache[name] = arr
        return arr

    def _plain(self, name):
        ent = self.ckpt.header_entry(name)
        raw = self.ckpt.raw(name)
        if ent["dtype"] == "BF16":
            return to_f32(raw)
        if ent["dtype"] == "F16":
            return raw.astype(np.float32)
        if ent["dtype"] == "F32":
            return raw.astype(np.float32)
        return raw

    def linear(self, x, prefix, bias=True):
        w = self.get(prefix)  # [out, in]
        y = x @ w.T
        if bias and self.has(prefix + ".bias"):
            y = y + self._plain(prefix + ".bias")
        return y

    def get_expert(self, name, e):
        """Dequantize only expert e of a fused quantized tensor [E, out, cols]."""
        if not self.has(name + ".scales"):
            return self._plain(name + ".weight")[e]
        w = self.ckpt.raw(name + ".weight")[e]
        s = self.ckpt.raw(name + ".scales")[e]
        b = self.ckpt.raw(name + ".biases")[e]
        cols = s.shape[-1] * 64
        if w.dtype == np.dtype("<u4"):
            return dequant_oq(w, s, b)
        bits = w.shape[-1] * 8 // cols
        return dequant_packed_bytes(w, s, b, bits=bits)

    def clear(self):
        self.cache.clear()

    def close(self):
        self.ckpt.close()
