# Scream-P100 on Kepler: the Quadro K6000 (sm_35) and the Tesla K80 (sm_37)

The first Kepler port of Scream-P100. It runs the q4e engine — Qwen4-35B-A3B — on a pair of
**Quadro K6000** (GK110, compute capability 3.5, 2012-era professional cards), plus whatever
else shares that architecture, such as the Tesla K40 (GK110). The **Tesla K80** (GK210, sm_37) has builds of its own for
six engines since 1 January 2027: [below](#tesla-k80-sm_37-builds-for-six-engines).
The Quadro K5000 is GK104 (`sm_30`), which CUDA 11 no longer builds for.

The port is **additive**: the sm_60/sm_61 (P100/P5000) and sm_52 (M40) paths are untouched.
Four files, +48/−8 lines.

## Hardware and software this was verified on

| | |
|---|---|
| GPUs | 2× Quadro K6000 12 GB (GK110, sm_35), P2P works (2.13 µs card-to-card round trip) |
| CPU / RAM | Xeon E5-2697 v2 (Ivy Bridge — AVX but **no AVX2**), 128 GB DDR3 ECC |
| OS / kernel | Ubuntu 20.04.6, kernel 5.4.0-216-generic (GA kernel held) |
| Driver | NVIDIA 470.256.02 (R470 — the last driver branch for Kepler) |
| Toolkit | CUDA 11.8 (the last nvcc that compiles `sm_35`) |

## Why Kepler is a different beast

- **CUDA 12+ refuses `compute_35`** (minimum `sm_50`), and R470 is the last Kepler driver —
  so the toolkit is pinned to 11.8 and the repo's CUDA-12-only toolchain check has to be
  relaxed for this path.
- **CUDA 11.8's `cuda_fp16.h` emulates none of the four half2 ops on sm_35**
  (`__hfma2`, `__hadd2`, `__hmul2`, `__hsub2`). CUDA 12.x on sm_52 emulates three of them —
  which is why the upstream M40 shim supplies only `__hfma2`. The Kepler shim supplies all four.
- **CUDA 12's 3-argument `cudaGraphInstantiate(exec, graph, flags)` does not exist in 11.8**
  (the 5-argument form is what 11.8 has; `cudaGraphInstantiateWithFlags`, added in 11.4,
  takes the same flags). One version-guarded compat macro bridges the two.
- **The base window graph carried a latent misaligned-access bug.** It was not Kepler's: it
  faults on any card, and a 12 GB Kepler profile was the first to launch that graph. More below —
  the port's only real code fix works around it.
- **compute-sanitizer does not support Kepler** ("Device not supported"). Runtime debugging
  on sm_35 goes through standalone bisection (`q4e --model … --prompts … --greedy N` with
  `Q4E_GRAPH=0` / `Q4E_GRAPH_T=n` / `Q4E_XCHG=host`), not the sanitizer.

## The changes (4 files, +48/−8)

1. **`scripts/toolchain.sh`** — accept CUDA 11.8, but only for `ARCH=sm_35`; gcc ceiling
   for 11.x set to 11 (the rig builds with g++-9).
2. **`engine-q4e/build.sh`** — `ARCH=sm_35` maps to the same `-DQ4E_TITAN` f32 prompt path
   the sm_52/M40 build uses, plus `-Wno-deprecated-gpu-targets` (nvcc 11.8 warns on sm_35).
3. **`engine-q4e/src/q4e_sm52.cuh`** — the f16 shim extended: for `__CUDA_ARCH__ < 370`
   (Kepler), all four half2 ops are supplied in f32 (two FMAs / one add / one mul / one sub,
   rounded to f16 once). Guarded to pre-370 archs: CUDA 12 cannot build sm_35 at all, and
   sm_52 builds keep the header's own emulation (redefinition would be a compile error).
4. **`engine-q4e/src/q4e.cu`** — two changes:
   - a `#if CUDART_VERSION < 12000` macro mapping `cudaGraphInstantiate(e, g, f)` onto
     `cudaGraphInstantiateWithFlags(e, g, f)` — the four call sites stay untouched;
   - **the base-graph fix** in `window()`: when a window's `T` exceeds `Q4E_GRAPH_T`, the
     base graph is no longer launched — the window's parts run directly (the path the
     no-graph config has always used) with `s_T = T`, so the specialized kernels
     (`with_T` covers s_T = 1..16 = TS = TMAX) run instead of the generic ones.

### About the base-graph bug

The base window graph is captured at `s_T=0`: its kernels are the *generic* variants that
read the window size from device memory. Upstream never launches it — the default
(`Q4E_GRAPH_T` unset → TS) builds a graph per window size, so the base graph is dead code
in every upstream configuration. With UD-Q3_K_XL those generic kernels hit a misaligned access.
A memory-constrained profile (`Q4E_GRAPH_T=1` on 2×12 GB) is the first configuration ever
to launch the graph — and it faults on the first request. The fix above routes oversized
windows to the parts-direct path; specialized graphs (T ≤ GRAPH_T) and the direct path
both run clean on sm_35 (verified: standalone `--greedy` at 50.3 tok/s).

The root cause was found in review, on a GTX 1660 Super (`sm_75`), where the same kernel stops
with "misaligned address" too. The generic expert kernel `k_w_moe_gu` stages x with one pad
float after every 64 values (`stage_padded`: chunk c at 65·c), and `dotq2` hands an IQ3_S or
IQ4_XS quarter to `iq_dot64` at `xc + 65 * q`, where `iq_qdot` read x with 16-byte `float4`
loads. UD-Q3_K_XL's gate|up experts are IQ3_S / IQ4_XS, so the base graph faulted with that
model on every card. The exact-T kernels stage x 68 floats apart in an `__align__(16)` array
(`stage68`), and the MTP layer's experts are K-quants, so neither ever hit it. Since the merge,
`iq_qdot` reads x there with four plain loads (`iq_x4`), and the generic kernel gives the same
bits as `k_w_moe_gu3` for IQ3_S and IQ4_XS. The parts-direct path above stays: it is the
engine's own no-graph fallback, and it gives the same bits on every architecture.

## Running on 2×12 GB (the profile values that fit)

The maintainer's profiles assume 2×16 GB. On 2×12 GB these four values change
(`profile-one.json` / env):

| setting | value | why |
|---|---|---|
| `--max-context` | `40960` | 786432 is the 2×16 GB value; the card-KV reservation must fit the ~2 GB free per card after weights. 40960 still covers the 36k-token bench read. |
| `Q4E_GRAPH_T` | `1` | the default builds 2×(TS+1) graphs per family — instantiation OOMs on 12 GB cards. |
| `Q4E_PF_CHUNK` | `1024` | the chunked-read buffer scales with the half-chunk `(chunk+1)/2+4` tokens: 4096 → a ~575 MB allocation that does not fit; 1024 → ~145 MB. |
| `Q4E_FOLD` | `0` | the MTP fold needs its window graph at the generation window size; `GRAPH_T=1` caps graph building. Verification falls back to `batch_commit` — slightly slower generation, everything else unchanged. |

P2P stays on (the P2P self-check passes at 2.13 µs). With q3_k_xl (30.9 GB, ~10.5 GB
host-offloaded through the engine's RAM tier — by design), the engine loads in ~25 s and
serves with ~794 MB free per card.

In two-tier mode, `Q4E_KV_KEEP_TIER_MIB` reserves space on each GPU for the
reader, graphs and other allocations. Raising it shrinks the GPU block cache.
The pooled index keys still scale with `--max-context`. The current engine
needs a cache of at least `4 * (1024 + Q4E_PF_CHUNK)` positions.

## Results — Qwen4-35B-A3B UD-Q3_K_XL, 2× K6000

One-shot `bench/bench.py` run right after load (the expert cache adapts to traffic; this
protocol matters), P2P + MTP drafting + prompt-lookup on:

| test | K6000 pair (this port, UD-Q3_K_XL) | P100 pair (q4e, UD-Q4_K_XL) |
|---|---|---|
| fresh (generation, 12 prompts × 300) | **55.8 tok/s** | 152.7 |
| edit py (1205-token generations) | **76.2 tok/s** | 291.2 |
| edit md (1226-token generations) | **78.9 tok/s** | 303.0 |
| long read (38,844-token cold read) | **134.6 tok/s** | 1,731 |
| long write (200 tokens after the read) | **50.8 tok/s** | 127.3 |

The P100 column is `bench.py`'s reference for q4e (`--ours qwen4_35b_q4e`: UD-Q4_K_XL, 125 W a card,
7 Dec 2026, a 36,406-token long read). The K6000 pair runs the smaller UD-Q3_K_XL.

- Draft acceptance on the edit test: **~97%** (1098 of 1131 draft tokens) — MTP + lookup
  speculation working as designed.
- The 36k-token cold read completes in ~4.8 minutes — the chunked-read architecture keeps
  memory bounded where a non-chunked engine would stall.
- Numbers are conservative: the fold is off (`FOLD=0`) and the read is host-spill bound.

### Comparison against llama.cpp on the same rig

llama.cpp (PR #30727 legacy-GPU patches), Qwen4-35B-A3B UD-IQ3_S, tensor split:
**110.5 tok/s pp512 / 15.6 tok/s tg128**. The q4e port generates at **3.6×** that rate
(55.8 vs 15.6), and ~5× with speculation (79 vs 15.6). Prompt processing is comparable at
short prompts (llama 110.5 tok/s pp512 vs q4e ~82 tok/s on a ~30-token prompt — the
chunking machinery's small-prompt overhead), but q4e sustains 134.6 tok/s on a 36k-token
read, a workload the baseline never demonstrated at scale on this rig.

## Reproducing

```bash
# driver + toolkit (R470 + CUDA 11.8; blacklist nouveau first — see below)
CUDA=/usr/local/cuda-11.8 ARCH=sm_35 bash engine-q4e/build.sh   # ~20 min, one core

# model + profiles (Python >= 3.10 required; uv works root-free)
bash setup.sh <data> --model qwen4_35b --quant q3_k_xl --models <models-dir> --no-pictures
# hard-link the shared shard-2 blob to the UD-Q4_K_XL name first — all UD quants share it

# serve (apply the four profile values from above)
bash run.sh <data> --config <data>/profile-one.json
```

Two environment gotchas on this hardware, learned the hard way:

- **Blacklist nouveau before installing R470** — it owns the GPUs at boot, and the nvidia
  module then fails with ENODEV ("No such device") even though DKMS built fine.
- **Disable suspend** (`systemctl mask sleep.target suspend.target hibernate.target
  hybrid-sleep.target`). On this rig the S3 resume path is broken (nvidia-resume service
  conflicts, xHCI errors) — an idle suspend is effectively a hard reset, and it will kill
  long builds and benchmarks mid-run.

## Known limitations

- The bench `medium` test's 72k-char step grows the conversation past the 40960 context
  cap (400). It needs a larger context window than 2×12 GB comfortably fits; everything
  else in the suite passes.
- `FOLD=0` costs a little generation speed versus the fold-enabled numbers.
- The Tesla K40 (GK110, sm_35) should work identically (theIvanR's llama.cpp legacy work
  field-tested K40c at ~35→55 tok/s with CUDA graphs). The Tesla K80 (`sm_37`, GK210) has builds of
  its own for six engines, see the section below.
- Since 1 January 2027 the IQ3_S and IQ4_XS experts of a prompt are decoded straight to f32 (they went through f16 before):
  closer to the file's weights, so a reply can part from an older build's where two words are close.

---

## Tesla K80 (sm_37): builds for six engines

> ⚠️ **A contributor's runs.** The port is SocketSmith's ([#163](https://github.com/Megla123/Scream-P100/pull/163), [#166](https://github.com/Megla123/Scream-P100/pull/166), [#167](https://github.com/Megla123/Scream-P100/pull/167), [#168](https://github.com/Megla123/Scream-P100/pull/168), [#169](https://github.com/Megla123/Scream-P100/pull/169), [#170](https://github.com/Megla123/Scream-P100/pull/170)).
> We have no K80: we check that the builds compile and that the P100's kernels stay what they were, not how a K80 runs. If something is wrong
> on yours, open an issue and mention SocketSmith there.

Verified on **one Tesla K80** (a single dual-GPU card with **2× 12 GB GK210 dies**, `sm_37`, `11,441 MiB` usable per die, exposed as two CUDA devices with P2P over the internal PLX bridge, R470 driver, CUDA 11.8, `g++-11`, 130 W per die / 260 W card) with dual Xeon E5-2680 v3 (AVX2), temperature 0.

> **1M context is host-RAM-tiered / host-RAM-bound:** The 24 GB total VRAM across both K80 dies does not hold 1M tokens of KV cache by itself. Each 1M-capable engine keeps the recent/active KV tier (and/or pooled index) in VRAM and spills the remaining KV cache into mapped host RAM (requiring ~24 GB host RAM for `ink2`, ~64 GB for `m5n`, ~96 GB for `q4e`, and ~140–147 GB for `hy41`/`ds4` V4.1), so capacity and long-context attention past the VRAM tier are host-RAM-bound.

### Building for `sm_37` (CUDA 11.8 + `g++-11`)

```bash
CUDA=/usr/local/cuda-11.8 HOSTCXX=g++-11 ARCH=sm_37 CUBLAS=1 bash engine-q4e/build.sh
CUDA=/usr/local/cuda-11.8 HOST_CXX=g++-11 bash engine-inkling2/build.sh --k80
CUDA=/usr/local/cuda-11.8 ARCH=sm_37 bash engine-mg/build.sh
CUDA=/usr/local/cuda-11.8 ARCH=sm_37 bash engine-m5n/build.sh
CUDA=/usr/local/cuda-11.8 ARCH=sm_37 AVX2=1 bash engine-hy41/build.sh
CUDA=/usr/local/cuda-11.8 ARCH=sm_37 MODEL=v41 VNNI=0 AVX2=1 bash engine-ds4/build.sh   # or MODEL=v4
```

Give it time: the optimizer of CUDA 11.8 works on one core. On our old Xeon E5-1620, beside other builds, `q4e` took 54 minutes and Muse Glimmer more than
half an hour, the others 3 to 10 minutes each.

### Results — 1× Tesla K80 (2× 12 GB GK210 dies, 130 W/die)

| Engine | Model & Quant | Context | Key K80 Switches | Reading (Prefill) | Writing (Fresh / After Long) |
|---|---|---:|---|---:|---:|
| **`engine-q4e`** | Qwen4-35B-A3B `UD-Q3_K_XL` + MTP | **1M** | `Q4E_KPOOL_Q8=1` (**lossy**), `Q4E_GRAPH_T=1`, `Q4E_GRAPH_SHORT_T=3` | **231.62 tok/s** *(38.8k)* | **54.23** / **45.38 tok/s** |
| **`engine-m5n`** | Mistral 5 Nano 95B `MXFP4` + MTP | **1M** | `M5N_KI_Q8=1` (**lossy**), `M5N_CHUNK=4096` | **204.60 tok/s** *(35.4k)* | **43.03** / **28.97 tok/s** |
| **`engine-inkling2`** | Inkling 2 Mini 26.4B `NVFP4` + DFlash 2 | **1M** | `INK2_KV_HOST=1`, `INK2_PF_TILE=1` (`KV8` from 65,536, **lossy**) | **160.02 tok/s** *(39.6k)* | **26.49** / **18.09 tok/s** |
| **`engine-mg`** | Muse Glimmer 1.5 30B `INT4-Q4_K` | **384k–512k** | `MG_K80_PF=1`, `MG_LR=0`, `MG_FA=0` | **52.2 tok/s** | **10.4–10.7 tok/s** |
| **`engine-hy41`** | Hy4.1 Flash 220B `INT4` + Engram + DFly 2.1 | **1M** | `HY41_KV_HOST=-1`, `HY41_KV_VRAM=65536`, `HY41_SEQ_LOAD=1` | **88.67 tok/s** *(35.6k)* | **17.99** / **15.75 tok/s** |
| **`engine-ds4`** | DeepSeek V4.1 Flash 552B `IQ1_M` + Engram | **1M** | `DS4_KV_HOST=-1`, exact index keys, `AVX2=1` | **89.7 / 138.0 tok/s** *(4k/16k)*; **43.5** *(1M)* | **12.76** *(fresh)* / **6.32** *(1.04M)* |

The split engine, `strata-split-2`, is not among them: its K80 port is a pull request of its own ([#165](https://github.com/Megla123/Scream-P100/pull/165)).

### What only these builds have

1M of context on 12 GB cards takes a few things that change the kernels of reading and writing. They are compiled in for cards before Maxwell
(DeepSeek: before Pascal) only, so that the kernels of the others do not carry them. A switch that needs them stops with a message in a build
that does not have them. Most of them can be built in on any card, for whoever wants to try:

| What | Builds that have it | To have it in another build |
|---|---|---|
| `q4e`: index keys in int8 (`Q4E_KPOOL_Q8`, **lossy**) | `ARCH=sm_37` | `Q4E_NVFLAGS=-DQ4E_KPQ8=1 bash engine-q4e/build.sh` |
| `m5n`: index keys in int8 (`M5N_KI_Q8`, **lossy**) | `sm_35`, `sm_37` | `M5N_NVFLAGS=-DM5N_KIQ8=1 bash engine-m5n/build.sh` |
| `hy41`: the older rows of the conversation in RAM (`HY41_KV_HOST`) | `sm_35`, `sm_37` | no switch: it goes with the K80's f32 kernels |
| `ds4`, V4.1: the older rows in RAM (`DS4_KV_HOST`), index keys in int8 (`DS4_KI_Q8`, **lossy**), and a list of candidate blocks instead of bits | `sm_35`, `sm_37`, `sm_52` | `NVCC_APPEND_FLAGS=-DDS4_V41X=1 MODEL=v41 bash engine-ds4/build.sh` |

The index keys that stay exact but lie in RAM (`Q4E_KPOOL_HOST`, `M5N_KI_HOST`) are there on every card. All the int8 index keys are off unless you ask for them.
`KV_INT8=1` (q4e's K/V cache in int8) is refused on Kepler: nobody has run it there.

### K80 `q4e` switches and accuracy cost

- `Q4E_KPOOL_Q8=1` (default `0`, **lossy**): quantizes pooled QSA index keys to symmetric per-block int8 + f32 scale, halving 1M Kpool VRAM (~2.6 GiB/card saved). The 1M K80 numbers above were measured with `Q4E_KPOOL_Q8=1`; `6/6` passed on 50k multi-needle, but top-k passage selection can differ slightly from exact fp16 keys.
- `Q4E_KPOOL_HOST=0|1|mtp|N` (default `0`, **exact**): keeps pooled index keys in mapped host RAM (`mtp` = MTP layer only, `1`/`all` = all QSA layers, `N` = last `N` layers) with zero quantization loss.
- `Q4E_GRAPH_SHORT_T=N` (default `Q4E_GRAPH_T`, **exact**): captures short-context (`pos < QSA_LONG`) verification graphs up to `N` tokens while keeping long-context graphs capped at `Q4E_GRAPH_T`, fitting 2×12 GB VRAM. With `3` instead of `1` on a K80 (2× GK210), a window of two tokens takes 29.07 ms (was 32.05) and one of three 37.69 ms (was 40.16); the other widths stay within 0.8 %. The first token's logits and 64 greedy tokens of four prompts came out the same.
- `Q4E_K80_HUGEPAGE=1` (default `0`, **exact**): aligns `>= 2 MiB` host allocations to 2 MiB with `MADV_HUGEPAGE`.

See [SWITCHES.md](SWITCHES.md#tesla-k80-sm_37-switches) for the full list, and each engine's own section:
[m5n](../engine-m5n/README.md#tesla-k80-12-gb-sm_37), [ink2](INKLING2.md#tesla-k80-2-12-gb-sm_37), [mg](../engine-mg/README.md#tesla-k80-2-12-gb-sm_37),
[hy41](../engine-hy41/README.md#tesla-k80-2-12-gb-sm_37), [ds4](../engine-ds4/README.md#tesla-k80-2-12-gb-sm_37-and-v41-at-1m-context).

### Attribution & License

The native `sm_37` / Tesla K80 port of these engines is contributed by SocketSmith under the repository's MIT license. Where ideas were adapted from earlier MIT-licensed `llama.cpp` Kepler experiments (`llama-exp3.5`), the upstream sources are:

- **[`dogkeeper886/ollama37`](https://github.com/dogkeeper886/ollama37)** (MIT): Kepler `vmad` `dp4a` single-block fallback (`5d53ba8`, `#522`), FP32-decode Kepler `Q4_K` mat-vec design (`mmvq-k80.cu`), and chunked quantized F32 cuBLAS scratch concept (`257c4ab`, `#684`).
- **[`leloch/llama.cpp`](https://github.com/leloch/llama.cpp)** (MIT): opt-in 2 MiB `posix_memalign` + `MADV_HUGEPAGE` on Linux (`87f6085`, `thp-alloc`).
- **`llama.cpp` PR #35018** (MIT, Oliver Heard): inspired the host-wait yield check (implemented here only as an opt-in `cudaSetDeviceFlags(cudaDeviceScheduleYield)` toggle).
- **Personal patches by SocketSmith** (MIT): vectorized `Q8_0`/`Q4_K` → F32 dequantizers (`__byte_perm`), narrow subwarp `Q4_K` decode tuning, one-shot `*_K80_TRACE` logging, and all Scream-P100-specific 12 GB / 1M tiering, AVX2 CPU expert, and Strata web UI integrations.
