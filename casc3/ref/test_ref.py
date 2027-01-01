"""Tiny synthetic-config test for the reference forward.

Checks: prompt forward == token-by-token step forward (cache/conv/SSM state
continuity), MTP draft path runs. Run: python3 -I casc3/ref/test_ref.py
"""
import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import numpy as np  # noqa: E402

from quantize6 import pack_u32_8bit  # noqa: E402
from model import RefModel  # noqa: E402

R = np.random.default_rng(7)


def bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype("<u2")


def write_ckpt(root):
    cfg = {
        "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16,
        "layer_norm_epsilon": 1e-5, "mamba_num_heads": 4, "mamba_head_dim": 16,
        "ssm_state_size": 8, "conv_kernel": 4, "chunk_size": 16, "n_groups": 2,
        "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "routed_scaling_factor": 2.5,
        "norm_topk_prob": True, "n_group": 1, "topk_group": 1,
        "hybrid_override_pattern": "MM*E", "max_position_embeddings": 4096,
        "num_nextn_predict_layers": 1, "mtp_layers_block_type": ["attention", "moe"],
    }
    tensors = {}

    def add(name, arr, dtype):
        tensors[name] = (dtype, arr)

    def rnd(*shape, s=0.05):
        return (R.standard_normal(shape) * s).astype(np.float32)

    def addq(name, arr):
        p, sc, bi = pack_u32_8bit(arr)
        tensors[name + ".weight"] = ("U32", p)
        tensors[name + ".scales"] = ("BF16", sc)
        tensors[name + ".biases"] = ("BF16", bi)

    def addb(name, arr):
        tensors[name] = ("BF16", bf16(arr))

    H, V = 64, 128
    addb("backbone.embeddings.weight", rnd(V, H))
    addb("backbone.norm_f.weight", np.ones(H, np.float32))
    addb("lm_head.weight", rnd(V, H))
    for li, t in enumerate(["mamba", "mamba", "attention", "moe"]):
        p = f"backbone.layers.{li}"
        addb(p + ".norm.weight", np.ones(H, np.float32))
        if t == "mamba":
            addq(p + ".mixer.in_proj", rnd(164, H))
            addb(p + ".mixer.conv1d.weight", rnd(96, 4, 1))  # stage-1 layout
            addb(p + ".mixer.conv1d.bias", rnd(96, s=0.01))
            addb(p + ".mixer.dt_bias", rnd(4, s=0.1))
            addb(p + ".mixer.A_log", np.log(np.arange(1, 5)).astype(np.float32))
            addb(p + ".mixer.D", np.ones(4, np.float32))
            addb(p + ".mixer.norm.weight", np.ones(64, np.float32))
            addb(p + ".mixer.out_proj.weight", rnd(H, 64))
        elif t == "attention":
            addb(p + ".mixer.q_proj.weight", rnd(64, H))
            addb(p + ".mixer.k_proj.weight", rnd(16, H))
            addb(p + ".mixer.v_proj.weight", rnd(16, H))
            addb(p + ".mixer.o_proj.weight", rnd(H, 64))
        else:
            addb(p + ".mixer.gate.weight", rnd(4, H))
            tensors[p + ".mixer.gate.e_score_correction_bias"] = ("F32", rnd(4, s=0.01))
            addq(p + ".mixer.shared_experts.up_proj", rnd(64, H))
            addq(p + ".mixer.shared_experts.down_proj", rnd(H, 64))
            addq(p + ".mixer.switch_mlp.fc1", rnd(4, 64, H))
            addq(p + ".mixer.switch_mlp.fc2", rnd(4, H, 64))
    # MTP (plain bf16 linears; experts quantized 8-bit triples)
    addb("mtp.layers.0.enorm.weight", np.ones(H, np.float32))
    addb("mtp.layers.0.hnorm.weight", np.ones(H, np.float32))
    addb("mtp.layers.0.norm.weight", np.ones(H, np.float32))
    addb("mtp.layers.0.eh_proj.weight", rnd(H, 2 * H))
    addb("mtp.layers.0.mixer.q_proj.weight", rnd(64, H))
    addb("mtp.layers.0.mixer.k_proj.weight", rnd(16, H))
    addb("mtp.layers.0.mixer.v_proj.weight", rnd(16, H))
    addb("mtp.layers.0.mixer.o_proj.weight", rnd(H, 64))
    addb("mtp.layers.1.norm.weight", np.ones(H, np.float32))
    addb("mtp.layers.1.final_layernorm.weight", np.ones(H, np.float32))
    addb("mtp.layers.1.mixer.gate.weight", rnd(4, H))
    tensors["mtp.layers.1.mixer.gate.e_score_correction_bias"] = ("F32", rnd(4, s=0.01))
    addq("mtp.layers.1.mixer.shared_experts.up_proj", rnd(64, H))
    addq("mtp.layers.1.mixer.shared_experts.down_proj", rnd(H, 64))
    addq("mtp.layers.1.mixer.switch_mlp.fc1", rnd(4, 64, H))
    addq("mtp.layers.1.mixer.switch_mlp.fc2", rnd(4, H, 64))

    header, body, off = {}, [], 0
    for name, (dt, arr) in tensors.items():
        data = np.asarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(np.asarray(arr).shape),
                        "data_offsets": [off, off + len(data)]}
        body.append(data)
        off += len(data)
    hj = json.dumps(header).encode()
    (Path(root) / "model.safetensors").write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(body))
    (Path(root) / "config.json").write_text(json.dumps(cfg))


def main():
    with tempfile.TemporaryDirectory() as td:
        write_ckpt(td)
        m = RefModel(td)
        ids = [3, 17, 42, 9, 100]
        lg_prompt, h_prompt = m.next_logits(ids)
        assert lg_prompt.shape == (128,) and np.isfinite(lg_prompt).all()
        m.reset()
        lg = None
        h = None
        for tok in ids:
            lg, h = m.step(tok)
        diff = float(np.abs(lg - lg_prompt).max())
        print(f"prompt-vs-step max logit diff: {diff:.3e}")
        assert diff < 1e-3, diff
        d = m.mtp_draft_logits(int(np.argmax(lg)), h[-1])
        assert d.shape == (128,) and np.isfinite(d).all()
        print("test_ref OK")
        m.w.close()


if __name__ == "__main__":
    main()
