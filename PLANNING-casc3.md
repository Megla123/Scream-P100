# PLANNING — Cascade-3 on 2× P100 (Scream-P100 fork)

Goal: run `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (NemotronH hybrid:
52 layers = 23 Mamba2 + 23 MoE(128 experts, top-6) + 6 GQA attention,
hidden 2688, vocab 131072, 1M maxpos) on two Tesla P100 16 GiB (32 GiB total),
512k context first, in two stages. Stage 1 first, then Stage 2.

## Hard constraints (verified 2027-01-01 on this box)
- This dev box has **no NVIDIA GPU and no nvcc** (`/dev/nvidia*` absent, no sudo).
  GPU run/test must happen on the P100 host; here we can do CPU reference
  correctness + host compile checks only. Never claim a GPU run without evidence.
- RAM 62 GiB, disk ~374 GiB free: full bf16 (63 GB) + stage-1 (19.6 GB) downloads fit.
- Target host: 2× P100 sm_60, CUDA 12, 125 W/card default (repo convention).
- Stage-1 checkpoint = `MrKingLollipop/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e-MTP`
  (MLX-style safetensors, affine group-64 `.weight/.scales/.biases` triples,
  5 shards, shard 5 = 34-tensor MTP head). Stage-2 source = nvidia bf16 13 shards.
- No commits/pushes without explicit user approval (CLAUDE.md).

## Stage 1 — MTP-first reference tree (existing oQ4e-MTP)
- [x] S1.1 Checkpoint census: headers of all 5 shards; bits per tensor class
      deduced from packed width vs scales; exact shapes; memory split.
      Result: 763 tensors, 19,624,108,672 B; selective 8-bit, routed+MTP 4-bit.
- [x] S1.2 Python loader: safetensors reader (mmap, no torch) + oQ affine
      dequant (group 64, bits from S1.1). Unit tests on synthetic packed data.
      PLUS ground-truth vs nvidia bf16: embeddings corr 0.99997,
      in_proj corr 0.99998, conv layout exact (`casc3/ref/test_oq.py`).
- [x] S1.3 NumPy reference forward for the trunk (Mamba2 mixer, GQA attn,
      MoE top-6 ReLU2 + shared expert, norms, lm_head) matching
      `modeling_nemotron_h.py` semantics; tiny-config test vs naive port.
      Evidence: prompt-vs-step diff 0.0 (`test_ref.py`); REAL weights:
      "The capital of France is" -> " Paris. 100% correct. The capital"
      (greedy, CPU, ~11 s/token) via `casc3/tools/run_ref.py`.
- [x] S1.4 MTP head forward in the reference (eh_proj/enorm/hnorm + its
      attention and MoE layers) producing draft logits for tokens t+1..t+3.
      Runs on real shard 5 (finite logits); wiring inferred from tensor
      names — draft quality does not affect verified output correctness.
- [x] S1.5 `engine-casc3/` CUDA engine for sm_60 (pattern follows
      `engine-mg/`): split across 2 cards, packed-weight GEMV/GEMM kernels
      with on-the-fly dequant, Mamba2 scan kernel, paged KV for attention
      layers only, 512k default. Compile-check with user-local nvcc if
      obtainable; GPU execution VERIFICATION PENDING on P100 host.
      Evidence: nvcc 12.8 (micromamba env) `-arch=sm_60` build OK
      (213K binary, only unused-var warnings); `--help` path runs.
      GPU execution still PENDING-P100-HOST (no NVIDIA device here).
- [ ] S1.6 `engine-casc3/README.md` + build/run scripts: exact install and
      run commands for the P100 host (download stage-1 tree, build, run,
      512k check first-token + continuation sanity).

## Stage 2 — own 6-bit trunk + Stage-1 head inserted
- [x] S2.1 Quantizer `casc3/tools/quantize6.py`: nvidia bf16 safetensors →
      packed safetensors in the same affine layout family: routed experts
      6-bit group-64, selective classes (mamba in/out, attention, shared
      experts, embeddings, lm_head) 8-bit group-64, rest bf16/fp32 as in
      stage 1. Streaming shard-by-shard (fits 62 GiB RAM). Round-trip
      error tests on synthetic + real tensors.
      Evidence: 6-bit expert corr 0.99974 / rmse 0.00038 vs bf16
      (stage-1's 4-bit imatrix fc1 was 0.913); 8-bit selective corr 0.99998.
- [x] S2.2 Run quantizer over all 13 bf16 shards; copy config/tokenizer and
      **copy the 34 MTP-head tensors verbatim** from stage-1 shard 5;
      emit index. Verify header census + exact VRAM total ≤ 32 GiB with
      512k cache (mamba state + attn KV), 1M optional.
      Evidence: 763 tensors, total 26,967,810,688 B (25.11 GiB) packed;
      +3.0 GiB KV@512k = 28.1 GiB fits; @1M ≈31.1 GiB (tight).
- [x] S2.3 Reference loader + engine load the 6-bit byte-packed format;
      spot-check dequantized tensors against bf16 source (max/rel error).
      Evidence above + ref generation on stage-2 tree: first token
      6993 " Paris" matches stage 1.
- [x] S2.4 Quant report (sizes per class, error stats) + update
      `engine-casc3/README.md` with stage-2 install/run commands.
      (`quant_report.json` in output tree; README has both stages.)

## Close-out (2027-01-01)
- Stage 1: reference implementation VERIFIED on real weights (text gen);
  CUDA engine compile-verified sm_60, GPU run PENDING-P100-HOST.
- Stage 2: quantizer run complete (3rd attempt after 2 naming bugs +
  1 OOM kill fixed by uint8 codes + smaller shard cap); output tree
  verified by census + dequant-vs-bf16 + reference generation.
- Not committed (no user approval to commit in this session).

## Verification gates
- Every number quoted must come from a run on this box (header census,
  tests, python arithmetic) or be labeled PENDING-P100-HOST.
- `git diff` must stay surgical: new `engine-casc3/` + `casc3/` + docs only;
  no changes to existing engines.

## Log
- 2027-01-01: created in worktree `casc3-stage1`. Scouts launched for
  engine-mg template, NemotronH/MTP spec, checkpoint header census.
- 2027-01-01: census complete — 763 tensors, 19,624,108,672 B data;
  everything 8-bit group-64 except routed experts + all MTP linears at
  4-bit. MTP block = attention sub-block + MoE sub-block, shared lm_head.
- 2027-01-01: ground-truth packing check PASSED — stage-1 dequant vs
  nvidia bf16: embeddings corr 0.99997, mamba in_proj corr 0.99998,
  conv layout [c,k,1] exact. fc1 corr 0.913 = imatrix quantization
  error, not a layout bug (fc2 corr 0.9946).
- 2027-01-01: CORRECTION — 512k KV cache is 3.0 GiB fp16 (6 attn layers
  × 2 KV × 128 × 2(K+V) × 2B × 524288), not 1.5 GiB. Stage-1 total
  21.28 GiB; stage-2 (selective scheme, ~27.7 GB packed) ≈ 28.8 GiB
  at 512k fp16 KV — fits 32 GiB, tighter than earlier drafts claimed.
  8-bit KV option halves KV.
- 2027-01-01: env has NO NVIDIA GPU/nvcc and no sudo; CUDA 12.9 toolkit
  runfile being extracted user-locally for compile-checks only.
  GPU execution remains PENDING-P100-HOST.
- Deviation: earlier "24.26 GiB stage-2" figure assumed uniform 6-bit with
  no scale overhead; S2.2 must recompute for the selective 8-bit classes.
