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

## Build

```bash
bash engine-nemochonk/build.sh            # -> engine-nemochonk/build/scream-nc (sm_60)
```

Needs CUDA 12.9 (set `CUDA=/path/to/cuda`), a host compiler (`CXX_=g++-14`), CMake, Ninja.
`ARCH=60` by default.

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
