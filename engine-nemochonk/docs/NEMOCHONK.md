# NemoChonk fast P100 engine — plan

## Why
Current live engine (`~/Projects/Strata-nemochonk`, Strata fork) is correct but carries
Strata's generic execution model:

| metric (2×P100, live config) | current Strata-nemochonk |
|---|---:|
| decode (MTP depth 3, live) | ~44–49 tok/s |
| bench pp128 / tg64 (MTP 3) | 189 / 44 tok/s |
| decode profile per call | 46.2 ms total — `moe_finish` 27.7 ms, `mix_gdp` 11.5 ms, `moe_begin` 2.2 ms, `mix_dsa` 1.8 ms, `dense` 1.7 ms |
| VRAM experts | 7626 / 14848 (51.4%), 87% hit on bench prompt; misses run on CPU |
| GPU use | blocks split 21/19 between cards → one card active per layer in decode |
| prompt path | generic Q8→FP16 scratch/cuBLAS, ~189 tok/s |

Scream-P100's engines reach Qwen4 35B-A3B at 155 tok/s fresh / 300+ edits / 1,800+ prompt
tok/s by running **both cards on every layer (expert-parallel)**, keeping experts in a
pinned-RAM cache with VRAM/CLOCK slots and DMA overlap, and using P100-specific decode and
prompt kernels plus MTP + n-gram lookup drafts.

## Strategy
Create `engine-nemochonk` as a lean P100-native engine for Nano (Scream style, separate
from Qwen4 engines). Reuse the proven NemoChonk model math/loader/tokenizer/server protocol
from the current Strata fork as the **correctness oracle**, and replace the execution backend
with a Scream-P100 architecture:

1. **Two-card expert-parallel every layer**
   - Dense/router/GDP/DSA work split across the two P100s where dimensions allow (output rows /
     heads), small vectors exchanged through mapped pinned/peer memory; both cards execute every
     layer so one card is never idle during decode.
   - Routed experts partitioned across cards (balanced by route profile / hash so each token's
     top-10 usually splits ~5/5). Both cards run their expert halves concurrently and sum the
     latent contributions.
   - P100 P2P works on this box (both cards P2P capable); exchange sum/partial hidden vectors
     through mapped host/peer mailbox like Scream q4e/q35.

2. **Pinned-RAM expert cache + async DMA (no CPU compute in the fast path)**
   - Keep all routed experts in pinned host RAM (28×512 + MTP ≈ 48 GiB; box has 110 GiB) or
     page-cache-backed file reads for low-RAM mode later.
   - Per-card VRAM pools (uniform 3.344 MiB MXFP4 expert blobs) seeded with the route-profile
     hottest experts; CLOCK/LRU eviction tuned like Scream (`FNX_CLOCK_K`), per-layer slots.
   - Missing experts are copied host→VRAM with the copy engine (DMA), overlapped with
     compute and next-layer prefetch; remove the CPU MXFP4 expert fallback from decode.
   - Keep the optional exact CPU fallback only as a debug/low-VRAM mode.

3. **P100-native kernels (sm_60)**
   - **MXFP4 MoE experts**: rewrite around Scream's P100 row-kernel patterns (row-per-warp or
     subwarp, vectorized `uint4` weight loads, activations in shared/L1, weights decoded once
     and reused across window rows; fused gate/up + clamp-ReLU² + down for **M=1..4** decode
     windows and a tiled prompt kernel for M=64..512). Avoid one-block-per-expert-row overhead
     and repeated activation fetches.
   - **Q8_0 dense** (already native in VMEM): retune GEMV for M=1..4 and add P100 prompt GEMM
     tiles (no per-prefill Q8→FP16 full-matrix conversion); fuse projections where possible.
     Consider pre-dequant dense Q8→FP16 at load where memory/layout allows.
   - **GDP mixer** (currently 11.5 ms/call): fuse six projections / split, conv1d+SiLU,
     Householder recurrence, o_norm+gate and wo into fewer P100 kernels; keep recurrent/conv
     state on-card; CUDA graph the 32-layer loop.
   - **DSA mixer** (1.8 ms/call): optimize MQA attention/indexer top-k for P100, keep KV/indexer
     caches in VRAM, fuse q/k/v/norm/rope append.
   - **Wide residual / RMSNorm / output head**: fuse read/write and head+argmax; 262k vocab Q8
     output is a significant decode cost (~805 MB read/token).
   - **Graphs**: capture decode windows by row count (MTP verify T=1..4/5, and lookup windows)
     to remove ~hundreds of small launches per token.

4. **Exact drafting**
   - Keep MTP (`blk.40`, depth 3) drafted/verified in one window (already correct in baseline).
   - Add prompt n-gram lookup drafting (Scream `lookup 15`, exact verified) — large edits win.
   - Single conversation first; multi-chat/batching later if useful.

5. **Server / parity / live switch**
   - Speak the same Strata engine line protocol (`READY/PP/T/DONE/STOP`) so the existing
     Strata v0.2.9 server + NemoChonk family/parser/tool calls/tokenizer stay unchanged; new
     config/service points at `engine-nemochonk/build/scream-nc`.
   - Parity harness: same prompts greedy vs `strata-nemochonk` (and llama.cpp PR #35028 as
     independent oracle): first-token logits/argmax, greedy outputs, tool calls, streaming,
     STOP. Target cos/argmax parity before live switch.
   - Keep `strata-nemochonk.service` as rollback; switch only when faster and parity passes.

## Milestones / targets
| phase | work | target |
|---|---|---|
| **M0 (started)** | branch/scaffold, baseline profile + parity harness, design doc | baseline captured (46.2 ms/call, 44 tok/s, 189 pp) |
| **M1** | expert-parallel both-card MoE + pinned RAM/VRAM cache + DMA, no CPU decode fallback | decode ≥ 80–90 tok/s; `moe_finish` halved; CPU path eliminated |
| **M2** | P100 MXFP4 decode/prompt expert kernels, Q8 dense prompt GEMM, fused GDP/DSA, graphs | prefill ≥ 600 tok/s; decode ≥ 110 tok/s |
| **M3** | MTP window + prompt lookup + output/head fusion + tuning | fresh ≥ 130–150 tok/s; edits ≥ 200 tok/s; prefill ≥ 800–1000 |
| **M4** | parity harness, tool/stream/stop validation, new service/profile, live switch, docs | live fast engine with rollback |

## First steps (in progress)
1. Scaffold `engine-nemochonk/` in Scream-P100 (`feat/nemochonk` branch), copied baseline
   as parity oracle, build as `scream-nc` for sm_60.
2. Add sub-phase timing inside `finish_moe_routed` (GPU expert kernels vs CPU wait vs DMA/peer)
   and `run_gdp_mixer` to measure the exact hot spots before rewriting.
3. Implement M1: all-host pinned expert arena + per-card expert-parallel pools and DMA copy
   path; keep current math/kernels initially, measure speedup; then swap kernels in M2.
   - First prototype (`NC_GPU_EXPERT_CACHE=1`): all experts in pinned host RAM, decode misses
     DMA-swapped into VRAM slots instead of CPU. Serialized copy on the compute stream gave
     35.6 ms/call copies and 30.3 tok/s (was 49.8), because MTP T=4 verify has ~13% miss per
     lookup and copies block compute. Next: dual-card expert split (both PCIe links + HBM) and
     copy/compute overlap, then cache/prefetch tuning; flip it on by default once it wins.


## Serve prefix reuse (implemented 2026-12-19)

`scream-nc --serve` now reuses the resident context between requests (the Strata server's `RESUME` / `DONE ... reused` protocol):

- **Extension** — a prompt that extends the resident tokens (previous prompt + what it generated, minus the
  last token that was never fed) continues from there; no re-read of the shared prefix.
- **Prompt-boundary rewind** — a checkpoint of the GDP conv/ssm states, last hidden state and MTP pos is
  saved right after each prompt read (`save_checkpoint`). If the next prompt diverges inside the last generated
  turn but extends the previous prompt (e.g. a client that strips the model's thinking from the assistant
  message, or an edited last turn), the state rewinds to that checkpoint and only the new suffix is read.
  Anything sharing less than the previous prompt resets (the recurrent state cannot be rewound further).
- MTP KV cache stays aligned across continuations (`m.pos == cur_pos_ - 1`): boundary pair written for
  multi-token continuations and for single-token continuations (sampled decode / one-token suffix).
- `GEN` protocol: prints `RESUME <n>` before `PP`; `PP <total> <total> <ms> <tok/s>` (tok/s on the tokens
  actually read); `DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <accepted> <offered> <reused> 0 0 0 0 0 <prompt_read>`;
  `INFO ... session_reuse=1`. Unknown `key=value` GEN keys are ignored.

Test (`bench/test_serve_reuse.py`, needs the GPUs): fresh determinism, extension both turns, rewind, sampled
decode, 2790-token prompt prefill 11.94 s → 0.18 s (~65×), cancel — all PASS, outputs match fresh runs.
Live via the server: 4440-token conversation — fresh prompt read 15.9 s, follow-up turns 190 ms / 178 ms
(`reused` 4440 / 4452, `cached_tokens` in usage), total turn 1.0–1.2 s. `nc_unit_test` ALL PASS.

## Supported GGUF and parity (2026-12-22 review follow-up)

- **Target file:** the MXFP4_MOE GGUF with Q8_0 dense weights
  (`foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF`, `*-MXFP4_MOE-*.gguf`).
  The `ggml-org` preview file has **BF16 dense** weights; on sm_60 they are rounded to
  FP16, which is lossy. `upload_linear` now refuses a BF16-dense GGUF with an explicit
  message (`NC_ALLOW_BF16_DENSE=1` forces the lossy fallback for experiments).
- **Build:** `build.sh` has no hard-coded CUDA path, compiler or Ninja requirement; it
  auto-detects `nvcc`/host compiler/generator and accepts `CUDA`, `CUDACXX`, `CXX_`,
  `CUDAHOSTCXX`, `CMAKE_GENERATOR`, `ARCH`, `BUILD`, `JOBS`.
- **Parity harness:** `bench/parity_check.py` checks determinism, greedy `--mtp 0` vs
  `--mtp 1` token-id equality (with and without `NC_LOOKUP`), and optional llama.cpp
  reference logits (top-1/top-16, symmetric KL). `--dump-ids FILE` and the existing
  `--dump-taps DIR` provide the inputs.
- **Hardware note:** these code changes were built/checked on a box without P100s
  (only a GTX 1070 was installed at the time), so the full parity run on 2×P100 still
  needs to be executed on the P100 box with the supported Q8_0-dense GGUF.

## Notes
- Current live service stays `strata-nemochonk.service` on :8082; rollback
  `strata-qwen-scream-q5.service` untouched.
- Model files: `~/data/nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-0000{1,2}-of-00002.gguf`;
  tokenizer `~/.local/share/strata-nemochonk/tokenizer`; route profile
  `~/.local/share/strata-nemochonk/route-profile.txt`.
- Box: i9-9820X 10C/20T, 109.7 GiB RAM, P100 #1 x8 `18:00.0`, P100 #2 x16 `65:00.0`, P2P OK.


## Progress 2026-12-17 ~23:15 EST (live on :8082)

**Live service:** new `strata-nemochonk-fast.service` (enabled) runs `engine-nemochonk/build/scream-nc`
with config `~/.local/share/strata-nemochonk/strata-nemochonk-fast.json`:
`--gpus 1 --peer-device 1 --ctx 32768 --promote 0 --mtp 1 --mtp-depth 2 --chunk 512
--vram-reserve-gb 0.75 --cpu-threads 10`, env `STRATA_PEER_DIRECT_SIGNAL=1`,
`NC_ROUTE_FILE=.../route-profile.txt`. Old `strata-nemochonk.service` disabled as rollback;
`strata-qwen-scream-q5.service` still untouched fallback.

**Completed so far**
- P100 MXFP4 fast decode kernels (`nc_fast_kernels.cu`): shared half activations, 256-entry E2M1
  half2 LUT, templated group count 1..4, sorted group dispatch; ~2.4x faster than old grouped.
- P100 Q8_0 dense fast path: Q8_1 activation quantization + software DP4A, 4 rows/warp; ~1.8-2.2x
  at M=4; supports output stride `ldc` for split lm_head.
- AVX-512 CPU MXFP4 kernels with runtime dispatch; CPU pool defaults to physical cores (10) on AVX-512.
- GDP recurrence rewritten warp-per-(head,2 dv rows), 4 dk/lane, no shared/sync.
- Split lm_head across both P100s (half rows each) with P2P A copy and peer logits gather; main/peer
  compute concurrently; `NC_NO_SPLIT_OUTPUT=1` fallback.
- Peer mode: main CUDA device 0 (P100 x8) holds dense/router/GDP/DSA/output half, peer device 1
  (P100 x16) holds expert tier + output half; expert tasks use both cards concurrently.
- Detailed MTP profiling added (`[nc mtp prof]`).

**Measured (2×P100, bench pp128/tg64 unless noted)**
| | Strata baseline | Scream-NC now |
|---|---:|---:|
| decode bench tg64 (MTP3) | 49.8 tok/s | ~65–76 tok/s |
| decode bench tg64 (MTP2) | — | **88.6 tok/s** |
| live chat math (depth2) | ~49 tokens/s (historical) | **~112–115 tok/s** |
| live streaming short reply | — | ~92 tok/s |
| prefill pp128 | 190 tok/s | ~230 tok/s |
| decode call profile (trunk verify) | 41.7 ms (moe_finish 23, mix_gdp 11.5) | ~21–25 ms (moe_finish ~11, mix_gdp ~6.8) |
| step profile depth2 | — | 26.6 ms/step: verify_fwd 21.6, draft_mtp 1.3, draft_head 1.9, verify_head 1.2 |
| live tool call / stream | working | working (`get_weather {"city":"Paris"}`, streaming) |

**Remaining ideas**
- Split GDP fused projection/recurrence and DSA/dense across both cards for another ~10–20%.
- Tune/vary per-layer expert slot allocation and MTP layer cache; optimize CPU miss path further.
- Prompt prefill: cold experts are CPU-bound (22 GiB experts not in 32 GiB VRAM); add faster CPU
  kernels/staging or mixed CPU/GPU prefill (~230 tok/s now; theoretical PCIe/CPU bound ~2–4x lower
  than Qwen4 which fits VRAM).
- MTP depth tuning per prompt/task; prompt n-gram lookup drafting for edits.
- Parity/quality validation on broader prompt set vs baseline; keep rollback service ready.
