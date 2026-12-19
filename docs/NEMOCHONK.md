# Scream P100 · Mistral 5 Nano: `engine-nemochonk` on two Tesla P100

> ⚠️ Built and measured on **one machine** (2× Tesla P100 16 GB: one on PCIe 3.0 x16 watercooled,
> one on x8 air, 109.7 GiB RAM, i9-9820X), 17-19 Dec 2026, branch `feat/nemochonk`. Nobody else has
> run it yet. Reports are welcome.

**Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95.2B total, 6.7B active; 40 blocks
of 32 GDP + 8 DSA, 28 latent-shortcut MoE layers with 512 experts top-10, 4 dense, MTP block
`blk.40`, 262,144-token vocabulary) on the same two P100s, on an **engine of its own**,
`engine-nemochonk` (`bash engine-nemochonk/build.sh` → `scream-nc`). It lives beside the Qwen4
engines and does not touch them.

The model was first brought up on a Strata fork (phase 1, ~44-49 tok/s decode, 190 tok/s
prefill, layer split 21/19 blocks). `engine-nemochonk` keeps that engine's NemoChonk math, GGUF
reader, tokenizer, MTP loader and Strata serve protocol as the correctness oracle, and replaces
the execution backend with a Pascal-native, **peer expert-parallel** design:

- **Both P100s run every MoE layer** — hot experts on the peer card, expert work overlapped with
  the main card's mixer/dense path; split `lm_head` over P2P.
- **P100-native MXFP4 expert kernels** — E2M1 `half2` LUT, shared half activations, 512-thread
  W1/64 rows, sorted group dispatch.
- **Native Q8_0 dense on `sm_60`** — Q8_1 activation quant + software DP4A (no tensor cores/BF16
  on P100), 4 rows per warp, stride-aware for the split head.
- **GDP recurrence rewrite**, MoE launch/plan overlap, MTP depth 2 and exact-verified prompt
  n-gram lookup drafting.
- **AVX-512 CPU expert fallback** — sequential-row MXFP4 GEMV, 15 threads, contiguous ~24 GiB host
  arena for the experts that do not fit in the two 16 GB pools.
- **256K context** — costs only ~1.66 GiB over 128K on the main card.

## Speed

Same two P100s, model **MXFP4_MOE GGUF** (`foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF`,
51.4 GiB, 2 shards, SHA-256 verified), 256K context, MTP depth 2, greedy:

| | Strata phase-1 baseline | **engine-nemochonk** | Improvement |
|---|---:|---:|---:|
| Decode · engine bench tg64 | 49.8 tok/s | **108.9 tok/s** | **2.19×** |
| Prefill · engine bench pp128 | 190 tok/s | **276.6 tok/s** | **1.46×** |
| Decode call profile | 41.7 ms | **~17.3 ms** | **2.4× faster** |
| Live smoke (`17*23 → 391`, short) | ~44-49 tok/s | **~130 tok/s** | **~2.8×** |

Clean bench repeats (pp128 / tg64, 15 threads, 262144 ctx): **108.25 / 108.93 tok/s** decode,
**274.0 / 276.6 tok/s** prefill. `nc_unit_test`: **ALL PASS**; OpenAI streaming, tool calls and
STOP verified through the Strata server.

(The table above is the engine's own `--bench` plus a short live smoke. The fresh-answer /
code-edit / 36k-read suite used for the Qwen4 and Inkling rows in the main README has not been
run for this engine yet.)

Per-call decode profile (`NC_PROFILE=1`, final config): total ~17.3 ms (`moe_finish` 6.2,
`mix_gdp` 6.0, `mix_dsa` 1.32, `moe_begin` 1.69, `dense` 0.75, `wide_read` 0.98, `wide_write`
0.43); MTP step ~22.9 ms at ~2.41 tok/step (~64-70% acceptance).

### VRAM / RAM at 262,144 context

| | main (CUDA 0, x16 watercooled) | peer (CUDA 1, x8 air) | total |
|---|---:|---:|---:|
| dense / KV / scratch / head | 6.85 + 0.76 GiB | `lm_head` half | |
| expert slots per MoE | **79 / 512** (15.4%) | **164 / 512** (32.0%) | **243 / 512** (47.5%) |
| expert pool | 7.13 GiB | 14.80 GiB | 21.93 GiB |

~15.9 GiB used per card with `--vram-reserve-gb 0.35`; 7,047 / 14,848 total expert slots in VRAM;
host expert arena **24.3 GiB**; route-profile top-243 slots cover ~87% of the profile's route mass.
`NC_EXPERT_BALANCE=0.05` (default) greedily assigns selected slots by expected route mass so the
peer takes the hot tier and overlaps the main card's mixer path.

## Run it

Needs 2× Tesla P100 16 GB (sm_60) with P2P, ~110 GiB host RAM (24.3 GiB arena plus page cache;
this layout was only measured on 109.7 GiB), CUDA 12.9, `g++-14`, CMake ≥ 3.24, Ninja. sm_60 build
only.

**Model files** are not included. Download both `MXFP4_MOE` shards from
`foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF` under the Mistral 5 Ecosystem Open-Weight
License and check its `SHA256SUMS.txt` (a helper script is in the standalone repo below, or use
`hf download`). The engine reads shard 1; it finds shard 2 by filename.

```bash
bash engine-nemochonk/build.sh          # -> engine-nemochonk/build/scream-nc (sm_60)
```

`build.sh` picks CUDA 12.9.2 at `~/Projects/Strata-build/cuda-12.9.2-glibc244` if present;
override with `CUDA=/opt/cuda`, `CXX_=g++-14`, `BUILD=...`, `ARCH=60`, `JOBS=8`.

Direct CLI smoke:

```bash
engine-nemochonk/build/scream-nc \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \
  --chat "What is 17*23? Reply with the number only." --reasoning low --gen 32 --temp 0 \
  --gpu-ids 0 --peer-device 1 --ctx 262144 --promote 0 --mtp 1 --mtp-depth 2 \
  --chunk 512 --vram-reserve-gb 0.35 --cpu-threads 15
# -> 391
```

Benchmark (pp128 / tg64):

```bash
engine-nemochonk/build/scream-nc --model /path/to/...00001-of-00002.gguf \
  --bench --pp 128 --tg 64 --repeats 2 \
  --gpu-ids 0 --peer-device 1 --ctx 262144 --promote 0 --mtp 1 --mtp-depth 2 \
  --chunk 512 --vram-reserve-gb 0.35 --cpu-threads 15
```

Serve (same Strata line protocol `READY/PP/T/DONE/STOP` as the phase-1 engine):

```bash
engine-nemochonk/build/scream-nc --serve --model /path/to/...00001-of-00002.gguf \
  <same flags>
```

The OpenAI HTTP server, tokenizer auto-generation, tool-call parser and reasoning-effort mapping
come from the phase-1 Strata fork (`patches/strata-phase1.patch` in the standalone repo); the
server config, systemd unit and Pi entry examples are there too.

GPU pinning on the reference box (`nvidia-smi 0 = GTX 1070, 1 = P100 18:00 x8, 2 = P100 65:00 x16`):

```text
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=2,1        # watercooled x16 -> CUDA0/main, air x8 -> CUDA1/peer
--gpu-ids 0 --peer-device 1
NC_ROUTE_FILE=configs/route-profile.txt
STRATA_PEER_DIRECT_SIGNAL=1
```

`NC_ROUTE_FILE` seeds the static VRAM expert slots from a 28×512 route-profile count table;
`NC_ROUTE_DUMP=<file>` exports counts at unload, and a merge helper blends captures into a
profile.

### Switches (`NC_*`, environment of the engine)

| Switch | What it does |
|---|---|
| `NC_EXPERT_BALANCE` | Slot placement bias for peer vs main, default `0.05`; `0` restores sequential placement |
| `NC_LOOKUP` / `NC_LOOKUP_N` | Prompt n-gram lookup drafter, default on / `6`; `NC_LOOKUP=0` disables |
| `NC_ROUTE_FILE` / `NC_ROUTE_DUMP` | Expert route-profile in / out |
| `NC_PROFILE=1` | Decode phase timers |
| `NC_NO_SPLIT_OUTPUT=1` | Disable split `lm_head` (fallback to main card) |
| `NC_P100_NO_Q8=1`, `NC_P100_FP16_DENSE=1`, `NC_P100_BF16=1` | Dense-weight path opt-outs |
| `NC_SPLIT_GDP=1` | Split-GDP experiment (gated off; regressed) |
| `NC_GPU_EXPERT_CACHE=1` | Pinned-host DMA expert cache prototype (gated off; regressed) |
| `NC_EXPERT_S2K` | Lossy S2_K expert sidecar (research only; default exact MXFP4) |

## What moved the needle

| Change | Effect |
|---|---|
| Fast P100 MXFP4 expert kernels (E2M1 `half2` LUT, shared half activations, group count 1-4, W1 512-thread/64 rows, sorted dispatch) | ~2.4× faster than the old grouped kernels |
| Peer expert-parallel both cards every layer + split `lm_head` over P2P | 49.8 → 72.7 tok/s stage |
| Q8_0 dense with Q8_1 activation quant + software DP4A, 4 rows/warp | ~1.8-2.2× at M=4; `gdp_fused` 0.27 → 0.146 ms |
| GDP recurrence warp rewrite (`nc_gdp_recurrence_fast`) | `mix_gdp` 11.5 → ~6.0 ms |
| MoE launch/plan overlap (router/down before mixer, host plan during mixer) | `moe_begin` 2.7 → 1.7 ms |
| AVX-512 CPU experts, sequential-row GEMV, 15 threads | `cpu_sync` ~11.3 → 6.7 ms |
| MTP depth 3 → 2, `--promote 0`, route profile | 76 → 88.6 tok/s |
| Prompt n-gram lookup drafting (exact-verified) | copy-heavy prompt 78 → 86.3 tok/s (+10.7%) |
| Balanced peer experts + 0.35 GiB reserve | 96.4 → **108.9 tok/s**; prefill 240 → **276.6 tok/s** |

**Tried and rejected** (kept gated/opt-in or removed):

- **Lossy S2_K / S3_K / S4_K expert sidecars** (`nc-quant-experts`, `NC_EXPERT_S2K`): S2 fit 99.7%
  of experts in VRAM but row cos ~0.87-0.92 → gibberish; S3 (cos ~0.97) still garbled; S4 (cos
  ~0.9926) had no VRAM win. Default stays exact MXFP4.
- **GPU DMA expert cache** (`NC_GPU_EXPERT_CACHE=1`): serialized copies on the compute stream,
  35.6 ms copy wait, 30.3 tok/s (down from 49.8). Gated off.
- **Split GDP** (`NC_SPLIT_GDP=1`): peer loses expert slots + per-layer sync, no net gain. Gated off.
- **`--promote 3` LRU promotions**: slower due to PCIe copies and the larger host arena;
  `--promote 0` wins.
- **MTP depth 3**: slower than depth 2 on the fast engine.
- **16 / 18 CPU threads**: slower decode than 15 (which keeps a core free for the desktop).

## Notes / limitations

- **sm_60 only**, tuned for P100; no tensor cores/BF16/dp4a on the card, so MXFP4 experts and Q8_0
  dense are the fast formats. The engine also carries math/loader paths for the larger
  NemoChonk Flash-422B family, but only Nano on 2×P100 is validated.
- **One request at a time** in the fast path; no multi-chat slots yet.
- **Serving** needs the phase-1 Strata server patch (`patches/strata-phase1.patch` in the
  standalone repo) for the OpenAI API, tokenizer auto-generation, tool calls and the v15
  alternation fix; the engine speaks the line protocol standalone.
- **Exactness:** MXFP4 expert weights and Q8_0 dense weights are kept exact (no lossy codec);
  validation here is `nc_unit_test` (12/12), greedy smokes vs phase 1, tool calls and streaming.
  A full logit/KL parity sweep against llama.cpp PR #35028 has not been run.
- **Tested on one box only**; a third P100 (multi-peer tier, ~80% expert residency, est.
  ~130-145 tok/s) is the next lever.

## Provenance

The NemoChonk model math, GGUF reader, Tekken tokenizer and MTP loader come from the phase-1
Strata fork (`RubenTorney/Strata` branch `feat/nemochonk-nano-95b`, on `Niko1221/Strata`, MIT);
the P100 execution backend (peer expert-parallel, fast MXFP4/Q8_0 kernels, AVX-512 CPU experts,
GDP rewrite, overlap, lookup/MTP drafting) is ours. Benchmarks, deployment configs, phase-1
patch and extra docs: **<https://github.com/blackttc55/scream-nc>**. Licence: MIT, like Strata.
Model weights/tokenizer are not included and remain under their own licences.
