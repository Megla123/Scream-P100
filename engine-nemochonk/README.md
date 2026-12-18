# engine-nemochonk — fast P100 engine for Mistral-5-Nano (NemoChonk 95B-A7B)

This is the dedicated, P100-native execution engine for **Mistral 5 Nano**
(`NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active) on **2× Tesla P100 (sm_60)**.
It lives beside Scream-P100's Qwen4 engines (`engine-q4e`, `engine`) and does not touch them.

Status: **scaffold** — baseline CUDA core copied from the working
`~/Projects/Strata-nemochonk` engine (arch loader, GGUF reader, tokenizer, MTP and
serve protocol) as the parity oracle while the P100 execution backend is replaced.

Plan and benchmarks: [docs/NEMOCHONK.md](docs/NEMOCHONK.md).

Build:

```bash
bash engine-nemochonk/build.sh            # -> engine-nemochonk/build/scream-nc (sm_60)
```

The existing live service `strata-nemochonk.service` stays on
`~/Projects/Strata-nemochonk/build-nc/strata-nemochonk` until the fast engine beats it
and passes parity; rollback remains `strata-qwen-scream-q5.service`.
