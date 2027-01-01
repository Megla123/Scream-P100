#!/usr/bin/env python3
"""Cascade-3 stage-2 quantizer.

Input : nvidia/Nemotron-Labs-Cascade-3-30B-A3B bf16 safetensors tree
        (+ stage-1 tree for the MTP head shard, copied verbatim).
Output: packed safetensors tree in the stage-1 (oQ) layout family:
  - routed experts (fused fc1/fc2): 6-bit affine group-64, codes as a
    U8 LSB-first byte stream [.., ceil(cols*6/8)]  (.weight/.scales/.biases)
  - selective 8-bit classes (embeddings, lm_head, mamba in/out_proj,
    attention q/k/v/o, shared experts): 8-bit affine group-64, codes U32
    [.., cols/4] exactly like stage 1.
  - everything else copied as-is (norms, routers, conv, A_log/D/dt_bias).
  - mtp.* tensors copied byte-for-byte from the stage-1 head shard.
Streaming: one output tensor at a time via mmap; ~14 GB peak RAM.
"""
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ref"))
from safetensors_io import Checkpoint, to_f32  # noqa: E402
from oq import pack_bytes  # noqa: E402

GROUP = 64
EXPERT_BITS = 6
SELECTIVE_BITS = 8
SHARD_CAP = 2_500_000_000

DT = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "U32": "<u4", "U8": np.uint8, "I64": "<i8"}


def f32_to_bf16bits(x):
    return (x.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype("<u2")


def pack_u32_8bit(values_f32):
    """Affine group-64, 8-bit codes packed 4-per-U32 (stage-1 compatible)."""
    cols = values_f32.shape[-1]
    ng = cols // GROUP
    v = values_f32.reshape(*values_f32.shape[:-1], ng, GROUP)
    lo = v.min(axis=-1)
    hi = v.max(axis=-1)
    scale = np.where(hi > lo, (hi - lo) / 255.0, np.float32(1.0))
    codes = np.clip(np.round((v - lo[..., None]) / scale[..., None]), 0, 255)
    codes = codes.reshape(*values_f32.shape[:-1], cols).astype(np.uint32)
    packed = (codes.reshape(*codes.shape[:-1], cols // 4, 4) <<
              (np.array([0, 8, 16, 24], dtype=np.uint32))).sum(axis=-1).astype("<u4")
    return packed, f32_to_bf16bits(scale), f32_to_bf16bits(lo)


def pack_6bit(values_f32):
    return pack_bytes(values_f32.astype(np.float32), bits=EXPERT_BITS, group=GROUP)


class Writer:
    def __init__(self, outdir: Path, cap=SHARD_CAP):
        self.outdir = outdir
        self.cap = cap
        self.shard_idx = 0
        self.tensors = {}          # name -> (shard_file, dtype, shape, offset)
        self.buf = {}              # name -> (dtype, shape, bytes)
        self.buf_bytes = 0
        self.cur = self._new_shard()

    def _new_shard(self):
        self.shard_idx += 1
        return self.outdir / f"model-{self.shard_idx:05d}-of-XXXXX.safetensors"

    def add(self, name, dtype, shape, data: bytes):
        if self.buf_bytes + len(data) > self.cap and self.buf:
            self.flush()
        self.buf[name] = (dtype, shape, data)
        self.buf_bytes += len(data)

    def flush(self):
        if not self.buf:
            return
        header = {}
        offset = 0
        body = []
        for name, (dtype, shape, data) in self.buf.items():
            header[name] = {"dtype": dtype, "shape": list(shape),
                            "data_offsets": [offset, offset + len(data)]}
            self.tensors[name] = (self.cur.name, dtype, shape)
            body.append(data)
            offset += len(data)
        hj = json.dumps(header).encode()
        # safetensors pads header to 8-byte alignment is not required; keep raw
        with open(self.cur, "wb") as f:
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            for b in body:
                f.write(b)
        self.buf = {}
        self.buf_bytes = 0
        self.cur = self._new_shard()

    def finish(self):
        self.flush()
        n = self.shard_idx - 1 if not self.buf else self.shard_idx
        # rename shards with the real count
        files = sorted(self.outdir.glob("model-*-of-XXXXX.safetensors"))
        weight_map = {}
        for p in files:
            real = p.name.replace("XXXXX", f"{len(files):05d}")
            p.rename(self.outdir / real)
        for name, (fname, dtype, shape) in self.tensors.items():
            weight_map[name] = fname.replace("XXXXX", f"{len(files):05d}")
        index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
        total = 0
        for _nm, (_fn, _dt, _sh) in self.tensors.items():
            n = 1
            for d in _sh: n *= int(d)
            total += n * {"BF16":2,"F16":2,"F32":4,"U32":4,"U8":1,"I64":8}[_dt]
        index["metadata"]["total_size"] = total
        (self.outdir / "model.safetensors.index.json").write_text(json.dumps(index))
        return total


def quantize_tensor(w: Writer, name, values_f32, bits):
    if bits == 8:
        packed, scales, biases = pack_u32_8bit(values_f32)
        w.add(name + ".weight", "U32", packed.shape, packed.tobytes())
    else:
        packed, scales, biases = pack_6bit(values_f32)
        w.add(name + ".weight", "U8", packed.shape, packed.tobytes())
    w.add(name + ".scales", "BF16", scales.shape, scales.tobytes())
    w.add(name + ".biases", "BF16", biases.shape, biases.tobytes())


def is_selective8(name):
    return ("embeddings" in name or name.startswith("lm_head")
            or "mixer.in_proj" in name or "mixer.out_proj" in name
            or "mixer.q_proj" in name or "mixer.k_proj" in name
            or "mixer.v_proj" in name or "mixer.o_proj" in name
            or "shared_experts" in name)


def main(src_dir, stage1_dir, out_dir):
    src = Checkpoint(src_dir)
    s1 = Checkpoint(stage1_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = Writer(out)
    names = src.names()
    expert_prefixes = {}
    for n in names:
        if ".experts." in n and n.endswith(".up_proj.weight"):
            expert_prefixes.setdefault(n.rsplit(".experts.", 1)[0], []).append(n)
    done = set()
    report = {"quant8": 0, "quant6": 0, "copied": 0, "bytes_in": 0, "bytes_out": 0}
    for name in names:
        if name in done:
            continue
        if ".experts." in name and (name.endswith(".up_proj.weight") or name.endswith(".down_proj.weight")):
            base = name.rsplit(".experts.", 1)[0]
            kind = "fc1" if name.endswith(".up_proj.weight") else "fc2"
            ups = [src.f32(f"{base}.experts.{e}.up_proj.weight") for e in range(128)]
            downs = [src.f32(f"{base}.experts.{e}.down_proj.weight") for e in range(128)]
            quantize_tensor(w, f"{base}.switch_mlp.fc1", np.stack(ups), EXPERT_BITS)
            quantize_tensor(w, f"{base}.switch_mlp.fc2", np.stack(downs), EXPERT_BITS)
            for e in range(128):
                done.add(f"{base}.experts.{e}.up_proj.weight")
                done.add(f"{base}.experts.{e}.down_proj.weight")
            report["quant6"] += 256
            print(f"[6bit] {base} experts fused", flush=True)
            continue
        if name.endswith(".weight") and is_selective8(name):
            quantize_tensor(w, name[:-len(".weight")], src.f32(name), SELECTIVE_BITS)
            report["quant8"] += 1
            continue
        ent = src.header_entry(name)
        raw = src.raw(name)
        w.add(name, ent["dtype"], raw.shape, np.asarray(raw).tobytes())
        report["copied"] += 1
    # MTP head: copy stage-1 tensors verbatim (raw storage bytes)
    for name in s1.names():
        if name.startswith("mtp."):
            ent = s1.header_entry(name)
            raw = s1.raw(name)
            w.add(name, ent["dtype"], raw.shape, np.asarray(raw).tobytes())
            report["copied"] += 1
    total = w.finish()
    for aux in ["config.json", "tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "chat_template.jinja", "generation_config.json"]:
        p = Path(src_dir) / aux
        if p.exists():
            shutil.copy(p, out / aux)
    cfgp = out / "config.json"
    if cfgp.exists():
        cfg = json.loads(cfgp.read_text())
        cfg["num_nextn_predict_layers"] = 1
        cfg["mtp_layers_block_type"] = ["attention", "moe"]
        cfg["quantization"] = {"stage2": "experts6bit_group64_selective8bit_group64_mtp_copy"}
        cfgp.write_text(json.dumps(cfg, indent=2))
    print("REPORT", report, "total_bytes", total)
    (out / "quant_report.json").write_text(json.dumps({**report, "total_bytes": total}, indent=2))
    return report


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
