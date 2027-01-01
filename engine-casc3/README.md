# engine-casc3 — Nemotron-Labs-Cascade-3-30B-A3B on 2× Tesla P100

Custom CUDA engine (sm_60) for NVIDIA's Cascade-3 30B-A3B: a Nemotron-H
hybrid (23 Mamba-2 + 23 MoE layers with 128 routed experts, top-6, ReLU²,
+ 6 GQA attention layers; hidden 2688, vocab 131072, 1M max position),
with the grafted MTP draft head. Two stages:

- **Stage 1** — run the existing optimized tree
  `MrKingLollipop/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e-MTP`
  (MLX-style affine group-64 safetensors: selective classes 8-bit, routed
  experts + MTP linears 4-bit; 19.62 GB, shard 5 = MTP head).
- **Stage 2** — run our own requantized tree built by
  `../casc3/tools/quantize6.py` from NVIDIA's bf16 release: routed experts
  6-bit group-64 (byte-packed), selective classes 8-bit, MTP head copied
  verbatim from stage 1.

## Memory (verified from checkpoint headers)

| | Stage 1 | Stage 2 |
|---|---:|---:|
| packed weights | 18.28 GiB | ≈25.8 GiB (tool reports exact) |
| KV cache @512k (fp16, 6 attn layers) | 3.00 GiB | 3.00 GiB |
| Mamba state (23 layers) | 0.03 GiB | 0.03 GiB |
| **Total @512k** | **≈21.3 GiB** | **≈28.8 GiB** |
| Total @1M | ≈24.3 GiB | ≈31.8 GiB (tight; use `--temp` single-token steps) |

Both fit 2×16 GiB. Placement: layers alternate cards, MoE experts split
64/64, lm_head split by vocab halves, embeddings host-resident.

## Install (on the P100 host)

Requirements: Linux, 2× Tesla P100 16 GB, CUDA 12 toolkit (`nvcc`),
g++ 13+, ~70 GB free disk (stage 1) / ~95 GB (stage 2 incl. bf16 source).

```bash
# Stage 1 weights (19.6 GB)
huggingface-cli download MrKingLollipop/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e-MTP \
  --local-dir /data/cascade3-stage1

# Stage 2 weights: requantize NVIDIA's bf16 release (once, ~63 GB source)
huggingface-cli download nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --local-dir /data/cascade3-bf16
python3 ../casc3/tools/quantize6.py /data/cascade3-bf16 /data/cascade3-stage1 /data/cascade3-stage2

# Build + run (512k context is the default)
bash build.sh
./casc3 --model /data/cascade3-stage1 --ctx 524288 --gen 64 --prompt-ids 1,9707,25
./casc3 --model /data/cascade3-stage2 --ctx 524288 --gen 64 --prompt-ids 1,9707,25
```

Prompt input: `--prompt-ids 1,2,3` or `--tokens ids.bin` (raw int32 LE).
To encode text, dump ids on the host with the HF tokenizer, e.g.:

```bash
python3 - <<'PY'
from transformers import AutoTokenizer
import struct
tok = AutoTokenizer.from_pretrained("/data/cascade3-stage1")
ids = tok("Hello, world!", add_special_tokens=True)["input_ids"]
open("ids.bin", "wb").write(struct.pack("<%di" % len(ids), *ids))
print(ids)
PY
./casc3 --model /data/cascade3-stage1 --tokens ids.bin --gen 64
```

Options: `--temp T` (0 = greedy argmax; >0 samples on host),
`--mtp-test` (also print MTP draft tokens; drafts are computed but v1
generation follows trunk logits token-by-token — batched verification
is a follow-up, so MTP is a correctness-neutral speed feature later).

## Status

- **Reference (CPU/NumPy)**: `../casc3/ref/` — loader + oQ dequant +
  full forward validated by prompt-vs-step equivalence tests and by
  dequant-vs-bf16 ground-truth comparisons (embeddings corr 0.99997).
- **This CUDA engine**: compiles clean for sm_60 with nvcc 12.8
  (`-arch=sm_60`, only unused-variable warnings); **GPU execution
  pending on a P100 host** (the dev box used for development has no
  NVIDIA GPU). First run on the P100 host should be small:
  `--ctx 8192 --gen 8` with a short prompt, compare tokens against the
  NumPy reference on the same prompt ids, then scale ctx to 512k.
- Prefill is token-by-token in v1 (correct, not fast at 512k); chunked
  prefill is the main follow-up optimization.
