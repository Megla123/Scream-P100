# Unified engine comparison cases

Use the pinned standalone sources in [source-pins.json](source-pins.json) with the same hardware, models, weights, context, batching and seed on both sides. Run the original implementation against itself before attributing a timing difference to the unified build. Keep raw runs, exact commands, binary fingerprints and per-case parity together.

| Area | Paired workload | Evidence to record |
| --- | --- | --- |
| Inkling attention | `attention.py`, Megla one- and two-card rotation on/off and Strata gate on/off, small and large split counts | Output bits, per-launch timing, GPU and compiler |
| Flash-Next attention | `flash_attention.py`, split global/local kernels and Strata compact/batched-load QSA at different row and chunk counts | Output bits, per-launch timing, GPU and compiler |
| Expert selection | `expert_routing.py`, Megla standalone and fused selectors, Strata Inkling selector, Strata layer single/batched selectors, split fast picker and forced fallback with and without resident-expert prior | Expert IDs, weights, job ordering where applicable, prefill and decode times in a real model |
| ShortConv and state | `shortconv.py`, Inkling static and dynamic taps and serial and row-parallel paths, Flash-Next per-layer and batched history commits; real model continuation, batch, and speculative windows | Output and history bits, per-launch timing, accepted prefix and token parity |
| Gated delta rule | `gated_delta.py` and fixed-residency Flash-Next model runs at batch widths one and two | State and output bits, CUDA event timing, prompt/decode rates, token parity and cache position |
| RMS | `row_norm.py`, Megla and split scalar layouts, Strata Inkling F32/BF16, Strata layer row layouts | Output bits, per-launch timing, GPU and compiler |
| DFlash 2 | `dflash_kernels.py`, Megla and Strata convolution and attention, including Strata's fused quantization paths; draft-on real model and draft-off control | Convolution, residual and attention bits, packed codes and scales, per-launch timing and accepted/offered counters |
| Prompt lookup and speculative commit | `model_pairs.py`, lookup off/on, plain decode, DSpark, DFlash 2 and MTP where supported, early hold and warm continuation | Response or native token parity, cache prefix, matched draft counters and decode rate |
| Prompt checkpoint and cache state | Native Flash layer prefill and the serial model-serving workload, matching cache budgets, cold, repeated and extended prompts | Prefill times, cache reuse, first output and continuation correctness |
| Adaptive Flash-Next | `flash_prefill.py`, fixed and automatic chunk selection, default and explicit blocking expert swaps; short, decode-then-prefill, multichunk and two-slot batch cases | Startup and prompt/decode times, emitted tokens, actual prefill chunk size, streamed-expert counts and baseline variation |
| Packed rows and layer schedule | Same real models and quantizations in each standalone/unified pair; vary Inkling pass count where both sides accept it | Token and cache parity, model startup and GPU placement, prefill/decode rates, tensor reading and layer-plan unit results |
| Split storage paths | Scream split normal and `--32g`, same binary build options, same expert data, cache budgets and RAM tier | Initial resident memory, prompt/decode rates, cache hit parity and batch response equality |
| Loader, scheduler and lifecycle | Cold startup, repeated startup, serial/batch requests, cancel, warm continuation, idle model exit | Ready time, request timing, VRAM, cancellation and resource cleanup |
| Selection and serving | Select the original and Unified workers using the existing executable field or Inkling launcher; exercise OpenAI text, reasoning, tool SSE, vision and parallel workloads | Worker identity, response signature, output counts, first SSE/output/argument timing, max frame gap and VRAM |
| Qwen 4 serving | `make_qwen4_plans.py` for Q4E and tensor split, with one, two and four concurrent requests, a long prompt, a warm prefix extension and an image | Exact output and reasoning, prompt and draft work, cache reuse, startup, first output, throughput and VRAM |
| Qwen 4 native generation | Run the same token prompts through the standalone line worker and the Unified native settings, including the legacy Q4E generation flag | Exact generated token IDs, prompt hash, generation budget and successful worker exit |

## Runtime combinations

Run the workload on each applicable standalone/unified model pair. Record limits and pending coverage with the report. A pairing with different weights, output or effective settings cannot qualify a slowdown or a pass.

- **Megla Inkling 2 Mini**. One- and two-P100 native specializations of the same worker, with the same model GGUF, native window settings and KV format as the corresponding originals. Exercise plain, DSpark and DFlash 2 separately. The one-card comparison includes the standalone expert priority plan and VRAM cache defaults.
- **Strata Inkling 2 Mini**. Standalone Strata Inkling and the unified Inkling worker, with the same native model, cache settings, draft weights and vision inputs. Exercise supported CPU/GPU placement, continuation and batch cases separately.
- **Scream split**. Match normal and `--32g` variants against equivalent unified builds. Exercise Flash-Next with MTP, prompt lookup, parallel slots and expert residency. Use a host with enough RAM for the ordinary non-SSD profile.
- **Strata layer**. Match the original Strata layer worker to the unified layer worker. Cover Flash-Next fixed and adaptive expert residency, QSA, batching and applicable draft profiles. Use the shared native prompt fixture as the initial parity check. Use `flash-layer-http.json` to compare cold and warm streaming and multichunk prefill through the HTTP adapter.
- **Qwen 4 35B A3B**. Compare Q4E with Unified Q4E and the normal split worker with Unified split using the same checkpoint shards, tokenizer, projector and adapter. Run the stock profile on a host with enough RAM. Record any reduced context or cache budget alongside diagnostic results and preserve the stock profile for hardware qualification.
- **Dense Qwen 3.8 27B**. Verify that the existing launcher still selects llama-server. The optional engine supplies Flash-Next and Inkling workers, so there is no paired Unified worker for the dense model.

Check the [comparison commands](README.md) before collecting runtime evidence. The status of a suite stays open until its final candidate build is measured against its matching standalone control.
