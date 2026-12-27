# engine-nh: Nemotron Labs Cascade 3 30B-A3B on two Tesla P100

Written with AI: Claude (Anthropic's Opus 5.5, in Claude Code) wrote the code, tests and docs; superslor directed the work, made the design calls (tensor split, 512k by default) and tested it on his two P100s.

`nh` runs NVIDIA's Nemotron Labs Cascade 3 30B-A3B, a Nemotron-H hybrid (Mamba-2, mixture of experts and a few attention
layers), from its Q8_0 GGUF on two Tesla P100 16 GB, with every block split over both cards. **Not a Strata fork.** It was
written from scratch for this model, on pieces of this repository and ideas from Strata and sFNX: the card-to-card exchange
after Strata's `k_ring_a2a_push` (`engine/src/kernels.cu`), the routing profile that picks which experts stay on the cards after
sFNX's and Strata's `data/expert-routes.bin`, engine-m5n's Q8_0 mat-vec (`k_mv3q`), its on-card top-k, its server (adapted as
`serve/nh_server.py`), its line protocol (`engine-m5n/src/q4e_serve.*`) and its tokenizer (`engine-m5n/serve/m5n_tok`), and the
experts in page-locked RAM with a cache on the cards as engine-q4e and engine-m5n keep them. The model's math follows llama.cpp's
`src/models/nemotron-h.cpp` and `mamba-base.cpp` and is checked against llama.cpp's CPU build; the K/V cache rows are ggml's
q8_0 / q4_0, rounded as `quantize_row_q8_0` / `quantize_row_q4_0` do.

Status: **test build** (26 Dec 2026). Built and measured on one machine: two P100 16 GB with P2P, 75 GiB of RAM.

## Speed (26 Dec 2026, two P100 at 1328 MHz)

The server's default: 512k context, V cache q4_0, the coldest 2.6 GiB of experts in RAM, the rest of the cards as expert-cache
slots (~46 a card), 4096-row prompt chunks.

| context | V cache | experts in RAM | cache slots a card | reading 7k / 30k tokens (tok/s) | writing (tok/s) |
|---|---|---:|---:|---:|---:|
| 128k | q8 | 1.5 GiB | 26 | 1,764 / 1,481 | 141.4 |
| **512k (default)** | **q4** | **2.6 GiB** | **46** | **1,528 / 1,278** | **129.3** |
| 512k | q4 | 2.2 GiB | 5 | 1,590 / 1,319 | 120.3 |
| 512k | q8 | 2.6 GiB | 8 | 1,526 / 1,279 | 114.7 |
| 1M | q4 | 4.1 GiB | 71 | 1,310 / 1,133 | 113.2 |
| 1M | q4 | 3.7 GiB | 30 | 1,362 / 1,170 | 108.4 |
| llama.cpp, the same file (3 expert layers on the CPU) | f16 | | | 423 (20k) | 52-60 |

Reading: the test program on a 7k and a 30k-token prompt (docs, C++ and prose; no expert cache). Writing: `serve/test_profile.py B`
through the server (6 prompts, greedy, thinking on, ~1,200-token replies). Writing deep into a long conversation is slower (each
token reads the whole K/V cache): not measured.

Against llama.cpp's CPU build on the same file: 65 tokens, mean KL 0.0095 (V q8) / 0.014 (V q4), the same top-1 on 58 of 65;
2,048 tokens, KL 0.026, the same top-1 on 240 of the last 256, next-token NLL 1.717 against llama.cpp's 1.713. The prompt's
products run in half2 (f16 products, sums of 8 folded into f32), as llama.cpp's Pascal kernels do.

## Requirements

- Two Tesla P100 16 GB **with P2P between them**: the token step writes into the other card's memory, and `nh` stops with
  "the cards cannot reach each other (P2P)" without it (no host-memory fallback yet). Other Pascal cards: untested. GP102 / GP104
  cards (P40, Titan Xp) run f16 at 1/64 of their f32 rate; `ARCH=sm_61` with `NH_F16=0 NH_H8=0` (f32 prompt tiles) is the
  place to start.
- CUDA 12 (nvcc), g++-13 (or `CXX=...`). RAM: the experts kept in RAM, page-locked (2.6 GiB by default), plus room for the
  model file's page cache while it loads (33.6 GB).
- The model: `Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf` (33.6 GB) from bartowski's `Nemotron-Labs-Cascade-3-30B-A3B-GGUF` on
  Hugging Face (its license: see the model card):

  ```bash
  hf download bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf --local-dir /data
  ```

- For the server: engine-m5n's tokenizer `m5n_tok`, built against a llama.cpp that knows `nemotron_h_moe` (we used `3829b07`,
  24 Dec 2026), and Python 3 with llama.cpp's `gguf-py` and `jinja2` (`numpy` for the tools).

## Build

```bash
bash engine-nh/build.sh                        # -> engine-nh/nh (CUDA=/path/to/cuda, CXX=g++-13, ARCH=sm_60 by default)
L=/path/to/llama.cpp                           # the tokenizer, as in engine-m5n's README
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -o engine-m5n/serve/m5n_tok engine-m5n/serve/m5n_tok.cpp \
    -L$L/build/bin -lllama -Wl,-rpath,$L/build/bin
```

## Run

```bash
# an OpenAI-compatible server on :8080 (under half a minute to load with the file in the page cache); -c 128k to 1m
PYTHONPATH=$L/gguf-py bash engine-nh/serve/run_server.sh \
    --model /data/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf --alias nemotron-cascade3 --host 127.0.0.1 --port 8080 -c 512k
python3 engine-nh/serve/test_http.py http://127.0.0.1:8080   # thinking off and on, a tool call, a stream, a follow-up turn
# the test program: token ids (int32) in, greedy tokens out
engine-nh/nh --model CASCADE3.gguf --tokens prompt.bin --gen 64 [--ctx N] [--chunk 4096] [--expert-ram-gib 2.6] [--v4] [--dump DIR]
```

### Context and memory

The engine sets the whole K/V cache aside on the cards at load, then fills what is left with expert-cache slots. A position
takes 1,632 bytes a card with the V cache in q8_0, 1,248 with `--v4` (q4_0). The server passes `NH_ENGINE_ARGS` to the engine;
`run_server.sh`'s default is `--expert-ram-gib 2.6 --chunk 4096 --reserve-mib 48 --v4`.

- `-c 128k`: the fastest; `NH_ENGINE_ARGS="--expert-ram-gib 1.5 --chunk 4096 --reserve-mib 16"` (V in q8_0).
- `-c 512k` (default): V in q4_0, 2.6 GiB of experts in RAM.
- `-c 1m`: `--expert-ram-gib 3.7` leaves 30 cache slots a card, `4.1` leaves 71 (the table above).

More experts in RAM leave more of the cards for cache slots. The cache wins back most of what the RAM tier costs in chat; the
test program's reading has no cache. `--reserve-mib` is card memory kept outside the engine's arena for CUDA (graphs and the
page tables of the page-locked RAM): 16 is enough at 128k, 48 past it.

## How it works

### The model (`nemotron_h_moe` in GGUF)

52 blocks, each `x + mixer(rmsnorm(x))`, the mixer one of (M = Mamba-2, E = MoE, A = attention):

    MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME     23 M, 23 E, 6 A

- n_embd 2688, vocab 131072, rms eps 1e-5, final `output_norm` then `output` (not tied).
- **Mamba-2:** `ssm_in` 2688 -> 10304 = z (4096) | xBC (6144 = x 4096 + B 8x128 + C 8x128) | dt (64).
  Causal depthwise conv1d, 4 taps (state: last 3 xBC), + bias, SiLU. 64 heads of 64, state 128, 8 groups (8 heads a group).
  Per head: s = softplus(dt + dt_bias); dA = exp(s * A); S = S * dA + (x * s) outer B; y = S . C; y += D * x.
  y = y * silu(z); RMS norm in 8 groups of 512 (`ssm_norm`); `ssm_out` 4096 -> 2688. State per layer 64x64x128 f32 = 2 MiB.
- **Attention:** q 2688 -> 32x128, k, v 2688 -> 2x128 (GQA 16:1), **no RoPE** (the llama.cpp graph applies none),
  scale 1/sqrt(128), `attn_output` 4096 -> 2688.
- **MoE:** router `ffn_gate_inp` (F32) 2688 -> 128, sigmoid; pick top 6 by sigmoid + `exp_probs_b`; weights are the
  sigmoids (without the bias), normalized to sum 1, times 2.5. Expert: `ffn_up_exps` 2688 -> 1856, relu^2,
  `ffn_down_exps` 1856 -> 2688 (no gate). Shared expert: up 2688 -> 3712, relu^2, down 3712 -> 2688, added.
- Types: every matrix Q8_0 (34 bytes a 32-block), norms / router / conv / A / D / dt bias F32.

### Tensor split: both cards on every block

Card c holds half of every block: Mamba heads 32c.. (groups 4c..: its rows of z/x/B/C/dt, conv channels, half of
`ssm_out`'s columns), attention KV head c with query heads 16c.., every expert's half FF width (928 of 1856), half the
shared expert, half the vocabulary of the head. The router runs on both. After each block the two partials are summed
in card order on both cards (the same bits on both) with the next block's RMS norm:
- **one token:** each card stores its partial as tagged 64-bit words straight into the other card's memory and spins on its
  own (after Strata's `k_ring_a2a_push`); the token is one CUDA graph over both cards.
- **prompt chunks (`--chunk`, up to 4096 rows):** DMA copies of the partials (f16) + an event, then the add.

Weights: Q8_0 as Scream keeps them (int8 rows + f16 scales), decoded exactly (d * q). Routed experts go through per-layer
pointer tables: the coldest `--expert-ram-gib` GiB, ranked by `data/expert-routes.bin`, sit in mapped page-locked host RAM and
are read over PCIe when a token picks one; the rest and everything else are on the cards, in one allocation a card. In the
server, an expert cache promotes the experts the conversation uses from RAM into free card memory (on-card routing counts,
checked every 128 tokens and after each prompt). K/V cache: Q8_0 rows (llama.cpp's q8_0 cache layout), V in q4_0 with `--v4`.
Mamba state f32.

`data/expert-routes.bin` ([52][128] u32, each layer normalized; the idea and the name from sFNX / Strata): our routing counts from 30k tokens of docs, C++ and prose read
as a prompt and 14k tokens of chat replies the model wrote through the server (`serve/profile_run.sh`), equal weight. The text
is not included. `NH_ROUTES=file` counts a run's routes into a file to make your own; `--expert-profile file` uses it.

Kernels by job:
- one token: `k_mv3q` (rows a warp by shape, `bench/mv_bench.cu`), experts by pick (8 picks with the shared expert), `k_xsum`
  (sum + norm), `k_scan_step` (512 lanes a head), `k_attn_part` / `k_attn_comb` (split over positions).
- prompt chunk: half2 tiles `k_q8gemm_h8` (128 x 64) and `k_q8gemm_h` (64 x 64) for the dense matrices and the routed experts
  (64-token tiles, load-balanced; down in two groups of three picks, added in pick order), `k_q8gemm_t16` when an expert has
  few tokens, the shared expert's down step in f32, `k_conv_batch` / `k_scan_batch` stepping through the chunk, `k_attn_tile3`
  (half2, q in registers), `k_xadd16`.

## Serving

`serve/run_server.sh --model M.gguf --alias A --host H --port P [-c 512k]` starts `serve/nh_server.py` (OpenAI chat completions
with streaming, /health, /props, /slots, /tokenize, /apply-template, /metrics, /v1/models), which starts `nh --serve` and the
tokenizer.
- Nemotron's own template (ChatML). Thinking by `chat_template_kwargs.enable_thinking` (or `reasoning_effort` none / off /
  minimal: off; the template has no effort levels); `<think>` as `reasoning_content`; Qwen3-Coder XML tool calls as `tool_calls`.
  Sampling default: temperature 0.6, top_p 0.95 (`NH_TEMP`, `NH_TOP_P`).
- One conversation at a time; a new prompt that starts with the last one reuses it from a copy of the Mamba states taken after
  each prompt read (a follow-up turn read 21 of 352 tokens). Sampled picks take their candidates from an on-card top-k.
- Drafts (`NH_LOOKUP=3`: prompt-lookup windows of 4) are verified by a T-row version of the token step: the same text as without
  them, 90-99 % of drafts accepted on code rewrites, and no faster (135.5 against 141.5 tok/s): a window reads the union of its
  tokens' experts, and its graphs take memory from the expert cache. Off by default.

## Checking a change

```bash
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -o engine-m5n/ref/ref_dump engine-m5n/ref/ref_dump.cpp \
    -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin    # llama.cpp's CPU logits
python3 engine-nh/tools/compare_nh.py REF_DIR OUT_DIR                   # KL, top-1, NLL against nh --dump
python3 engine-nh/serve/test_http.py http://127.0.0.1:8080
python3 engine-nh/serve/test_profile.py http://127.0.0.1:8080 B         # writing speed, greedy: two runs write the same text
python3 engine-nh/serve/test_drafts.py http://127.0.0.1:8080 out.json   # code rewrites (drafts on or off)
```

## Switches

`NH_PROF=1` (every step timed), `NH_GRAPH=0`, `NH_STEP_PROMPT=1` (the prompt one token at a time), `NH_ATTN_TILE=0..3`,
`NH_EXPT_MIN=n`, `NH_ROUTES=file`, `NH_F16=0`, `NH_F16_DOWN=0`, `NH_F16_SH=1`, `NH_H8=0`, `NH_SPLIT=1`, `NH_SWAP16=0`,
`NH_ROUTER_GEMM=0`, `NH_CACHE=0` (no expert cache), `NH_CACHE_SLOTS=n`, `NH_CACHE_KEEP_MIB=n`.

## Next

The prompt's attention and expert tiles (most of a long prompt's time); a host-memory fallback for cards without P2P.
