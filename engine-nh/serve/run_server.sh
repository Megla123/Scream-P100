#!/bin/bash
# run_server.sh: start nh_server.py the way an OpenAI-style launcher starts a model:
#   run_server.sh --model CASCADE3-Q8_0.gguf --alias A --host H --port P [-c 512k]
# The server starts the engine (engine-nh/nh --serve) and the tokenizer (m5n_tok, engine-m5n's: llama.cpp's tokenizer, any GGUF).
# NH_ENGINE_ARGS: the engine's own options - the coldest experts in RAM (GiB), prompt chunk rows, card memory kept for CUDA.
# PY: a Python with gguf-py (PYTHONPATH) and jinja2.
D=$(cd "$(dirname "$0")/.." && pwd)
# The default: 512k context, V cache q4_0, the coldest 2.6 GiB of experts in RAM (the rest of the cards as expert-cache
# slots, ~46 a card): reads 7k / 30k at ~1,528 / 1,278 tok/s, writes ~129 tok/s (README, Numbers). 48 MiB outside the arena: the
# pinned RAM tier's page tables and the token graph; drafts (NH_LOOKUP=3) want ~30 MiB more.
if [ "${NH_LOOKUP:-0}" -gt 0 ]; then RES=80; else RES=48; fi
export NH_ENGINE_ARGS="${NH_ENGINE_ARGS:---expert-ram-gib 2.6 --chunk 4096 --reserve-mib $RES --v4}"
exec "${PY:-python3}" "$D/serve/nh_server.py" "$@" --engine "${NH_BIN:-$D/nh}" --tok "${NH_TOK:-$D/../engine-m5n/serve/m5n_tok}"
