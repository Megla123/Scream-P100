"""Config + on-demand dequantizing weight access for the reference model."""
import json
from pathlib import Path

import numpy as np

from safetensors_io import Checkpoint, to_f32
from oq import dequant_oq, dequant_packed_bytes, deduce_bits


class Config:
    # Raw JSON key -> cap. Checked FIRST, before any arithmetic, list
    # multiplication (["moe"] * layers), or derived-size computation.
    _RAW_CAPS = {"hidden_size": 1_000_000, "num_hidden_layers": 4096,
                 "vocab_size": 10_000_000, "num_attention_heads": 65536,
                 "num_key_value_heads": 65536, "head_dim": 1_000_000,
                 "mamba_num_heads": 1_000_000, "mamba_head_dim": 1_000_000,
                 "ssm_state_size": 1_000_000, "conv_kernel": 1024,
                 "chunk_size": 1_000_000, "n_groups": 1_000_000,
                 "moe_intermediate_size": 100_000_000,
                 "moe_shared_expert_intermediate_size": 100_000_000,
                 "n_routed_experts": 1_000_000, "num_experts_per_tok": 1_000_000}

    def __init__(self, d):
        self.d = d
        for k, cap in self._RAW_CAPS.items():
            if k in d:
                v = d[k]
                if not isinstance(v, int) or isinstance(v, bool) or not (0 < v <= cap):
                    raise ValueError(f"config {k}={v!r} out of range (1..{cap})")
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
        self._validate()

    def _validate(self):
        """Fail closed on absurd/zero config values before anything allocates
        state from them (config.json is file input, not trusted constants)."""
        caps = {"hidden": 1_000_000, "layers": 4096, "vocab": 10_000_000,
                "heads": 65536, "kv_heads": 65536, "head_dim": 1_000_000,
                "mamba_heads": 1_000_000, "mamba_head_dim": 1_000_000,
                "state_size": 1_000_000, "conv_kernel": 1024,
                "chunk_size": 1_000_000, "n_groups": 1_000_000,
                "n_experts": 1_000_000, "topk": 1_000_000,
                "moe_inter": 100_000_000, "shared_inter": 100_000_000}
        for k, cap in caps.items():
            v = getattr(self, k)
            if not isinstance(v, int) or isinstance(v, bool) or not (0 < v <= cap):
                raise ValueError(f"config {k}={v!r} out of range (1..{cap})")
        if not (0 < self.eps):
            raise ValueError(f"config eps={self.eps!r} must be positive")
        if self.hidden % self.heads or self.heads % self.kv_heads:
            raise ValueError("config heads/kv_heads must evenly divide hidden/heads")
        if self.mamba_heads % self.n_groups:
            raise ValueError("config n_groups must divide mamba_heads")
        if self.topk > self.n_experts:
            raise ValueError("config topk exceeds n_experts")
        # Cap the products that actually drive allocations (per-field caps
        # alone allow e.g. 10^6 x 10^6).
        if self.d_inner > 10_000_000 or self.conv_dim > 10_000_000:
            raise ValueError("config mamba dims product too large")
        if self.heads * self.head_dim > 10_000_000:
            raise ValueError("config attention dims product too large")
        if self.layers * self.d_inner > 1_000_000_000:
            raise ValueError("config layers*mamba product too large")


def _u32_bits(w, s, b, name):
    """Mirror of _u8_bits for U32-packed triples: bits exactly {4,8} and
    packed width == cols*bits/32."""
    if s.ndim == 0 or b.shape != s.shape or w.shape[:-1] != s.shape[:-1]:
        raise ValueError(f"{name}: scales/biases/packed row shapes disagree")
    cols = s.shape[-1] * 64
    pw = w.shape[-1]
    if cols <= 0 or pw <= 0 or (pw * 32) % cols:
        raise ValueError(f"{name}: packed width {pw} is not a whole number of codes for {cols} cols")
    bits = pw * 32 // cols
    if bits not in (4, 8) or pw != cols * bits // 32:
        raise ValueError(f"{name}: invalid U32 bit width {bits} (packed {pw}, cols {cols})")
    return bits


def _u8_bits(w, s, b, name):
    """Validate a U8-packed quantized triple and return its bit width.
    Packed width must be exactly ceil(cols*bits/8) with bits in {4,6,8}."""
    if s.ndim == 0 or b.shape != s.shape or w.shape[:-1] != s.shape[:-1]:
        raise ValueError(f"{name}: scales/biases/packed row shapes disagree")
    cols = s.shape[-1] * 64
    pw = w.shape[-1]
    if cols <= 0 or pw <= 0 or (pw * 8) % cols:
        raise ValueError(f"{name}: packed width {pw} is not a whole number of codes for {cols} cols")
    bits = pw * 8 // cols
    if bits not in (4, 6, 8) or pw != -(-cols * bits // 8):
        raise ValueError(f"{name}: invalid U8 bit width {bits} (packed {pw}, cols {cols})")
    return bits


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
                _u32_bits(w, s, b, name)
                arr = dequant_oq(w, s, b)
            elif w.dtype == np.uint8:
                bits = _u8_bits(w, s, b, name)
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
            _u32_bits(w, s, b, name)
            return dequant_oq(w, s, b)
        bits = _u8_bits(w, s, b, name)
        return dequant_packed_bytes(w, s, b, bits=bits)

    def clear(self):
        self.cache.clear()

    def close(self):
        self.ckpt.close()
