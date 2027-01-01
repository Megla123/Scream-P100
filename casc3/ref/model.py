"""NumPy reference forward for Nemotron-Labs-Cascade-3-30B-A3B (batch=1).

Mirrors transformers `modeling_nemotron_h.py` semantics (torch_forward):
pre-norm RMSNorm blocks; Mamba2 mixer with gated grouped RMSNorm
(norm_before_gate=False: norm(x*silu(z))); NoPE GQA attention; DeepSeek-style
sigmoid-router MoE (top-6, weights renormalized x routed_scaling) + shared
expert. Prompt path processes a whole sequence; step path used for decode
keeps per-layer SSM/conv state and per-attention-layer KV cache.
MTP head wiring follows the EAGLE-style layout implied by the tensor names
(scout-verified shapes); its accuracy affects only draft quality, never
verified output correctness.
"""
import numpy as np

from weights import Weights, load_config


def rmsnorm(x, w, eps, group=None):
    x32 = x.astype(np.float32)
    if group is None:
        r = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
        return (x32 / r * w).astype(np.float32)
    shape = x32.shape
    xg = x32.reshape(*shape[:-1], -1, group)
    r = np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + eps)
    xg = (xg / r).reshape(shape)
    return (xg * w).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def relu2(x):
    r = np.maximum(x, 0.0)
    return r * r


class MambaState:
    def __init__(self, cfg):
        self.ssm = np.zeros((cfg.mamba_heads, cfg.mamba_head_dim, cfg.state_size), np.float32)
        self.conv = np.zeros((cfg.conv_dim, cfg.conv_kernel - 1), np.float32)  # last BC rows


class RefModel:
    def __init__(self, root):
        self.cfg = load_config(root)
        self.w = Weights(root)
        c = self.cfg
        assert c.block_types and len(c.block_types) == c.layers, "bad pattern"
        self.mamba_states = [MambaState(c) if t == "mamba" else None for t in c.block_types]
        self.kv = [None if t != "attention" else (np.empty((0, c.kv_heads, c.head_dim), np.float32),
                                                  np.empty((0, c.kv_heads, c.head_dim), np.float32))
                   for t in c.block_types]
        self.reset()

    def reset(self):
        c = self.cfg
        self.mamba_states = [MambaState(c) if t == "mamba" else None for t in c.block_types]
        self.kv = [None if t != "attention" else (np.empty((0, c.kv_heads, c.head_dim), np.float32),
                                                  np.empty((0, c.kv_heads, c.head_dim), np.float32))
                   for t in c.block_types]
        self.pos = 0

    # ---- pieces ---------------------------------------------------------
    def _mlp(self, x, prefix):
        return self.w.linear(relu2(self.w.linear(x, prefix + ".up_proj", bias=False)),
                             prefix + ".down_proj", bias=False)

    def _moe(self, x, prefix):
        c = self.cfg
        gate_w = self.w.get(prefix + ".gate.weight") if self.w.has(prefix + ".gate.weight") \
            else self.w.get(prefix + ".gate")
        logits = x.astype(np.float32) @ gate_w.T.astype(np.float32)
        scores = 1.0 / (1.0 + np.exp(-logits))
        corr = self.w.get(prefix + ".gate.e_score_correction_bias")
        biased = scores + corr
        idx = np.argsort(-biased, axis=-1)[:, :c.topk]
        top_scores = np.take_along_axis(scores, idx, axis=1)
        wts = top_scores / (top_scores.sum(axis=-1, keepdims=True) + 1e-20) * c.routed_scaling
        out = np.zeros_like(x)
        for t in range(x.shape[0]):
            for j in range(c.topk):
                e = int(idx[t, j])
                up = self.w.get_expert(prefix + ".switch_mlp.fc1", e)
                dn = self.w.get_expert(prefix + ".switch_mlp.fc2", e)
                h = relu2(up @ x[t])
                out[t] += wts[t, j] * (dn @ h)
        out += self._mlp(x, prefix + ".shared_experts")
        return out

    def _attention(self, x, li):
        c = self.cfg
        p = f"backbone.layers.{li}.mixer"
        L = x.shape[0]
        q = self.w.linear(x, p + ".q_proj", bias=False).reshape(L, c.heads, c.head_dim)
        k = self.w.linear(x, p + ".k_proj", bias=False).reshape(L, c.kv_heads, c.head_dim)
        v = self.w.linear(x, p + ".v_proj", bias=False).reshape(L, c.kv_heads, c.head_dim)
        K, V = self.kv[li]
        K = np.concatenate([K, k], axis=0)
        V = np.concatenate([V, v], axis=0)
        self.kv[li] = (K, V)
        rep = c.heads // c.kv_heads
        Ke = np.repeat(K, rep, axis=1)   # [T, kv, d] -> per q-head via head//rep grouping
        Ve = np.repeat(V, rep, axis=1)
        # q: [L,H,d]; scores[l,h,t] = q[l,h].Ke[t,h]/sqrt(d), causal t<=pos+l
        scores = np.einsum("lhd,thd->lht", q, Ke) / np.sqrt(c.head_dim)
        tpos = np.arange(K.shape[0])[None, :][:, :]  # [1,T]
        qpos = (self.pos + np.arange(L))[:, None]     # [L,1]
        scores = np.where((tpos > qpos)[:, None, :], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        ex = np.exp(scores)
        attn = ex / ex.sum(axis=-1, keepdims=True)
        o = np.einsum("lht,thd->lhd", attn, Ve).reshape(L, c.heads * c.head_dim)
        return self.w.linear(o, p + ".o_proj", bias=False)

    def _mamba(self, x, li):
        c = self.cfg
        p = f"backbone.layers.{li}.mixer"
        proj = self.w.linear(x, p + ".in_proj", bias=False)
        gate = proj[:, :c.d_inner]
        bc = proj[:, c.d_inner:c.d_inner + c.conv_dim]
        dt_raw = proj[:, c.d_inner + c.conv_dim:]
        L = x.shape[0]
        # depthwise causal conv (kernel 4, left pad 3), SiLU
        cw = self.w.get(p + ".conv1d.weight")
        if cw.ndim == 3 and cw.shape[1] == 1:
            cw = cw[:, 0, :]
        elif cw.ndim == 3 and cw.shape[2] == 1:
            cw = cw[:, :, 0]
        cb = self.w.get(p + ".conv1d.bias")
        st = self.mamba_states[li]
        hist = np.concatenate([st.conv, np.zeros((c.conv_dim, 0), np.float32)], axis=1) \
            if st is not None else np.zeros((c.conv_dim, c.conv_kernel - 1), np.float32)
        bc_ext = np.concatenate([hist, bc.T], axis=1)  # [C, (K-1)+L]
        bc_conv = np.zeros((L, c.conv_dim), np.float32)
        for kk in range(c.conv_kernel):
            bc_conv += bc_ext[:, kk:kk + L].T * cw[None, :, kk]
        bc_conv = silu(bc_conv + cb)
        if st is not None:
            st.conv = bc_ext[:, -(c.conv_kernel - 1):].copy() if c.conv_kernel > 1 else st.conv
        xs = bc_conv[:, :c.d_inner].reshape(L, c.mamba_heads, c.mamba_head_dim)
        B = bc_conv[:, c.d_inner:c.d_inner + c.n_groups * c.state_size].reshape(L, c.n_groups, c.state_size)
        C = bc_conv[:, c.d_inner + c.n_groups * c.state_size:].reshape(L, c.n_groups, c.state_size)
        B = np.repeat(B, c.mamba_heads // c.n_groups, axis=1)   # [L,H,N]
        C = np.repeat(C, c.mamba_heads // c.n_groups, axis=1)
        dt = np.logaddexp(0.0, dt_raw + self.w.get(p + ".dt_bias"))  # softplus
        dt = np.clip(dt, 0.0, None)
        A = -np.exp(self.w.get(p + ".A_log").astype(np.float32))     # [H]
        D = self.w.get(p + ".D").astype(np.float32)
        state = st.ssm if st is not None else np.zeros((c.mamba_heads, c.mamba_head_dim, c.state_size), np.float32)
        ys = np.empty((L, c.mamba_heads, c.mamba_head_dim), np.float32)
        for t in range(L):
            dA = np.exp(dt[t] * A)                                    # [H]
            state = state * dA[:, None, None] + (dt[t][:, None] * B[t])[:, None, :] * xs[t][:, :, None]
            ys[t] = np.einsum("hpn,hn->hp", state, C[t]) + D[:, None] * xs[t]
        if st is not None:
            st.ssm = state
        y = ys.reshape(L, c.d_inner)
        y = rmsnorm(y * silu(gate), self.w.get(p + ".norm.weight"), c.eps,
                    group=c.d_inner // c.n_groups)
        return self.w.linear(y, p + ".out_proj", bias=False)

    # ---- trunk ----------------------------------------------------------
    def trunk(self, ids):
        c = self.cfg
        emb = self.w.get("backbone.embeddings")
        x = emb[np.asarray(ids)].astype(np.float32)
        for li in range(c.layers):
            p = f"backbone.layers.{li}"
            h = rmsnorm(x, self.w.get(p + ".norm.weight"), c.eps)
            t = c.block_types[li]
            if t == "mamba":
                m = self._mamba(h, li)
            elif t == "attention":
                m = self._attention(h, li)
            elif t == "mlp":
                m = self._mlp(h, p + ".mixer")
            else:
                m = self._moe(h, p + ".mixer")
            x = x + m
        self.pos += len(ids)
        return rmsnorm(x, self.w.get("backbone.norm_f.weight"), c.eps)

    def logits(self, hidden):
        return hidden @ self.w.get("lm_head").T

    def next_logits(self, ids):
        h = self.trunk(ids)
        return self.logits(h[-1:])[-1], h

    def step(self, token_id):
        h = self.trunk([token_id])
        return self.logits(h[-1:])[-1], h

    # ---- MTP head (draft only; verification keeps output correct) -------
    def mtp_draft_logits(self, next_token_id, backbone_hidden_normed):
        c = self.cfg
        emb = self.w.get("backbone.embeddings")
        e = rmsnorm(emb[int(next_token_id):int(next_token_id) + 1], self.w.get("mtp.layers.0.enorm.weight"), c.eps)
        h = rmsnorm(backbone_hidden_normed.reshape(1, -1), self.w.get("mtp.layers.0.hnorm.weight"), c.eps)
        u = self.w.linear(np.concatenate([e, h], axis=-1), "mtp.layers.0.eh_proj", bias=False)
        # sub-block 0: attention over the single fused position (NoPE)
        p0 = "mtp.layers.0"
        hh = rmsnorm(u, self.w.get(p0 + ".norm.weight"), c.eps)
        q = self.w.linear(hh, p0 + ".mixer.q_proj", bias=False).reshape(1, c.heads, c.head_dim)
        k = self.w.linear(hh, p0 + ".mixer.k_proj", bias=False).reshape(1, c.kv_heads, c.head_dim)
        v = self.w.linear(hh, p0 + ".mixer.v_proj", bias=False).reshape(1, c.kv_heads, c.head_dim)
        rep = c.heads // c.kv_heads
        o = np.repeat(v, rep, axis=1).reshape(1, c.heads * c.head_dim)  # softmax over 1 pos = v
        u = u + self.w.linear(o, p0 + ".mixer.o_proj", bias=False)
        # sub-block 1: MoE
        p1 = "mtp.layers.1"
        hh = rmsnorm(u, self.w.get(p1 + ".norm.weight"), c.eps)
        u = u + self._moe(hh, p1 + ".mixer")
        hf = rmsnorm(u, self.w.get(p1 + ".final_layernorm.weight"), c.eps)
        return self.logits(hf)[-1]
