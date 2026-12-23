# engine-nemochonk — fast P100 engine for Mistral-5-Nano (NemoChonk 95B-A7B)

A dedicated, P100-native execution engine for **Mistral 5 Nano**
(`NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active) on **2× Tesla P100 (sm_60)**.
It lives beside Scream-P100's Qwen4 engines (`engine-q4e`, `engine`, `engine-inkling2`) and
does not touch them.

It keeps the exact GGUF math, tokenizer, MTP and Strata serve protocol from the phase-1
Strata NemoChonk fork, and replaces the execution backend with a Pascal-native,
peer-parallel design:

- **Both P100s run every MoE layer** — peer expert-parallel + split `lm_head` over P2P.
- **P100-native MXFP4 kernels** — E2M1 `half2` LUT, shared half activations, 512-thread W1,
  sorted dispatch.
- **Q8_0 dense with Q8_1 activation quant + software DP4A** on `sm_60`.
- **GDP recurrence rewrite**, MoE launch/plan overlap, MTP depth 2, exact-verified n-gram
  lookup drafting.
- **Balanced expert placement** — hot experts on the peer card overlap the main mixer path.
- **AVX-512 CPU expert fallback** — sequential-row MXFP4 GEMV, 15 threads, contiguous host arena.
- **256K context** — costs ~1.66 GiB over 128K on the main card.

Measured on 2× Tesla P100 (109.7 GiB RAM, i9-9820X), MXFP4 GGUF, 256K context, MTP depth 2:

| | Strata phase-1 baseline | **engine-nemochonk** | Improvement |
|---|---:|---:|---:|
| Decode · tg64 bench | 49.8 tok/s | **108.9 tok/s** | **2.19×** |
| Prefill · pp128 | 190 tok/s | **276.6 tok/s** | **1.46×** |
| Live smoke (`17×23 → 391`) | ~44–49 tok/s | **~130 tok/s** | **~2.8×** |
| Decode call profile | 41.7 ms | **~17.3 ms** | **2.4× faster** |

`nc_unit_test`: ALL PASS.

## Supported GGUF

This engine is built and benchmarked for the **MXFP4_MOE** GGUF with **Q8_0 dense**
weights, e.g. `foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF`
(`...-MXFP4_MOE-00001-of-00002.gguf`).

The `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` file ships **BF16 dense** weights.
On sm_60 a BF16 dense weight can only be rounded to FP16 (lossy), which changes the
logits and can change greedy output versus llama.cpp. The engine **refuses** a
BF16-dense GGUF at load with a clear error; set `NC_ALLOW_BF16_DENSE=1` if you
explicitly want the lossy FP16 fallback (do not use it for parity tests).

`NC_P100_BF16=1` / `NC_P100_FP16_DENSE=1` switch dense storage back to BF16 / FP16 on
cards that support it; `NC_Q8_DENSE_ALL=1` re-quantises BF16 dense weights to Q8_0.

## Build

```bash
bash engine-nemochonk/build.sh            # -> engine-nemochonk/build/scream-nc (sm_60)
```

Nothing is hard-coded to one machine. `build.sh` discovers the CUDA toolkit (`$CUDA`,
`$CUDACXX`, `nvcc` on `PATH`, `/usr/local/cuda*`), the host compiler (`$CXX_`/`$CXX`,
then `g++`, `c++`, `clang++`) and the generator (Ninja if available, else Unix
Makefiles). Override any of them via the environment: `CUDA=/path/to/cuda`,
`CUDACXX=/path/to/nvcc`, `CXX_=g++-13`, `CUDAHOSTCXX=...`, `CMAKE_GENERATOR=...`,
`ARCH=60`, `BUILD=...`, `JOBS=8`. Needs CMake >= 3.24 and CUDA 12.

## Parity verification

`bench/parity_check.py` runs a fixed prompt set and checks:
1. determinism (the same command twice gives the same greedy token IDs);
2. greedy output is identical with `--mtp 0` and `--mtp 1` (also with `NC_LOOKUP=0`);
3. optionally, KL divergence and top-1/top-16 agreement against llama.cpp logits.

```bash
python engine-nemochonk/bench/parity_check.py \
  --bin engine-nemochonk/build/scream-nc \
  --model /data/nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \
  --args "--gpu-ids 0 --peer-device 1 --ctx 8192 --promote 0 --chunk 512 \
          --vram-reserve-gb 0.35 --cpu-threads 15" --gen 48

# against a llama.cpp float32 reference logits file for prompt 'qa':
python engine-nemochonk/bench/parity_check.py ... --ref-logits ref_logits.bin --max-kl 0.01
```

`--dump-taps DIR` writes `last_logits.bin` (float32 vocab logits of the last prefill
position) and `logits_top32.txt`; `--dump-ids FILE` writes the generated token IDs as
comma-separated integers, which `parity_check.py` uses for the MTP/determinism checks.
Use `--ids 1,2,3` instead of `--prompt` when comparing against llama.cpp tokenisation.

## Run

```bash
engine-nemochonk/build/scream-nc --model /path/to/NemoChonk-Nano-...-00001-of-00002.gguf \
  --gpu-ids 0 --peer-device 1 --ctx 262144 --promote 0 --mtp 1 --mtp-depth 2 \
  --chunk 512 --vram-reserve-gb 0.35 --cpu-threads 15 --serve
```

The engine speaks the same Strata line protocol (`READY/PP/T/DONE/STOP`) as the phase-1
NemoChonk engine, so the existing Strata v0.2.9 server + NemoChonk family/parser/tool-call
and tokenizer support can launch it unchanged.
`NC_ROUTE_FILE=<route-profile.txt>` seeds the VRAM expert slots from a route profile, and
`STRATA_PEER_DIRECT_SIGNAL=1` enables the peer-direct path.

## Docs

- [docs/NEMOCHONK.md](docs/NEMOCHONK.md) — design, benchmarks, tuning history, rejected ideas.

## Related

- Standalone project page, benchmarks, deployment configs/scripts/systemd/Pi templates,
  phase-1 Strata patch and artwork: <https://github.com/blackttc55/scream-nc>.
- Built on the NemoChonk core from the Strata fork (`RubenTorney/Strata`,
  `Niko1221/Strata`) and the P100 engineering playbook of **Scream-P100**
  (`Megla123/Scream-P100`). See the repository `NOTICE.md` for provenance.

Model weights/tokenizer are **not** included; download the GGUF from its Hugging Face
repository under the Mistral 5 Ecosystem Open-Weight License.
