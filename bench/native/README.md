# Native engine performance comparisons

The comparison branch starts at Scream's upstream main revision in [source-pins.json](source-pins.json). The Scream main pin supplies Flash-Next and its split/32 GB variant. Build standalone Megla Inkling at the `megla_inkling` pin, which now points to the same upstream main commit. Use the Niko1221/Strata pin for standalone Strata Inkling and Strata layer-split. The comparison branch keeps the original engine sources intact. Use the same benchmark files on the comparison and unified branches.

## Run the performance suite

The same runner is available on the comparison and unified branches. Copy [the example plan](performance-plan.example.json) and supply the pinned source checkouts, GPU UUIDs and model launch paths for the tests you want to run. Relative paths are resolved from the plan directory. The plan uses the same hardware and workloads on both sides of each comparison. Use `nvidia-smi -L` to look up physical GPU UUIDs.

```sh
python3 bench/native/run_performance.py --list
python3 bench/native/run_performance.py --list --plan performance-plan.json
python3 bench/native/run_performance.py --all --plan performance-plan.json --results /tmp/perf-all
python3 bench/native/run_performance.py --suite cuda --plan performance-plan.json --results /tmp/perf-cuda
python3 bench/native/run_performance.py --test shortconv --test packed-rows \
  --plan performance-plan.json --results /tmp/perf-selected
```

The list groups test names under CUDA kernels, host CPU, and real models. Entries under `model_serving` appear as `serve-<name>` in the list. Select repeated suites with more than one `--suite`, or individual tests with more than one `--test`. Use a new results directory for each run. Each selected test runs its original-versus-original control and its original-versus-unified comparison. The runner records an independent test's command failure and continues with the other selected tests.

Pass `--nsys /path/to/nsys` to the performance runner to add a diagnostic model replay using the same binaries and requests. It captures Discrete and Unified in both launch orders after the ordinary timing comparisons. For the Pascal P100 qualification host, use Nsight Systems 2025.1.3. Its CUDA kernel and copy capture passed on both cards. The 2025.3.2 build loaded CUPTI 13.1 and failed to capture this workload. The per-test `nsight/report.json` and top-level `summary.json` record the profiler version, timeline and SQLite filenames, CUDA kernel or graph counts and copy counts, and summed activity durations for each arm. Durations can overlap across threads and devices and are not elapsed times. The ordinary unprofiled comparisons remain the source of performance verdicts. Keep the `.nsys-rep` and SQLite files for timeline inspection.

### Z97 console isolation

The Z97 benchmark unit uses [z97_console_notice.py](z97_console_notice.py) to pause the display and its collectors during the workload. Install the helper as a root-owned file at `/opt/pamjr-ai/z97-console-notice.py`. Add these hooks to the benchmark unit's drop-in and run `systemctl daemon-reload`.

```ini
[Service]
ExecStartPre=+/usr/bin/python3 -B /opt/pamjr-ai/z97-console-notice.py suspend
ExecStopPost=+/usr/bin/python3 -B /opt/pamjr-ai/z97-console-notice.py restore
```

The start hook paints a static notice on tty1; the stop hook thaws only a monitor the benchmark froze. Both hooks log monotonic time, Linux memory pressure, and compaction counters to the unit journal. The HTTP harness reports per-request host monotonic start and finish times so host-monitor samples can be aligned with timed work.

Set `flash_prefill.dflash_pack` and `flash_prefill.dflash_vocab` to add `flash-prefill-dflash2`. This test runs the standalone and unified Flash-Next layer workers with the same drafter files and fixed expert-cache budget. It records cold, repeated and extended prompts, finish reasons, checkpoint reuse and draft counts. The reports retain short replies and variable baseline output for diagnosis.

Set `flash_prefill.dflash_capped_expert_profile` to an existing reduced expert profile to also register `flash-prefill-dflash2-capped`. Both arms use this profile with the same model and drafter as the ordinary DFlash 2 case. The expert profile controls the cap. The runner checks that the report records the actual expert-cache capacity on each card before comparing timing. With these fields set, both DFlash 2 cases are available under `--suite models`, `--all`, or as individual `--test` selections.

For a continuation correctness investigation, add `--diagnostic-continuation-prefix TOKEN TOKEN` to a direct `flash_prefill.py --mode dflash2` command. For another prefix length, repeat `--diagnostic-continuation-token TOKEN` for each shared leading token in order. The fixture runs the ordinary cold and warm requests, appends those IDs to the continuation prompt, and requests one greedy token. The output includes per-arm request records and first-window FP32 logits in files named `ROUND-ROLE-logits.N`, numbered from zero within each worker. The continuation row is `N=2`. This supplied prefix exercises prompt replay, so a matching next-token decision leaves the original speculative commit path to be checked separately. The diagnostic omits the normal correctness and timing comparison because token budget and work differ.

Use `--trace-dflash2` to preserve the original continuation workload and capture proposal IDs, accepted prefix lengths, and committed tokens in an independent `ROUND-ROLE.spec-trace` file for each arm. This diagnostic excludes timings from performance qualification. Run it separately from the supplied-prefix probe.

The Flash-Next layer tests record a natural `stop` with its actual token count. Comparisons still require matching tokens, finish reasons and work counts. The batch case stays inconclusive when either slot ends before decoding in a batch window.

Each results directory contains `run.json` for the commands, exit codes and log paths, raw reports in the test directories, and `summary.json` for per-case medians and paired ratios. Preserve the whole results directory to keep the original telemetry and correctness evidence.

```sh
python3 bench/native/run_performance.py --compare /tmp/perf-old/summary.json /tmp/perf-new/summary.json
python3 bench/native/run_performance.py --compare /tmp/perf-old/summary.json /tmp/perf-new/summary.json \
  --show degradations --slight-degradation-percent 3 --comparison-output /tmp/perf-degradations.json
python3 bench/native/run_performance.py --compare /tmp/perf-old/summary.json /tmp/perf-new/summary.json \
  --output-comparison report
```

The terminal and JSON use the same filter and indicators. `--show all` is the default. Use `--show improvements` for green rows or `--show degradations` for yellow and red rows. Yellow indicates a slowdown within the display margin (2% by default). Red indicates a larger slowdown. Gray covers unchanged or unmatched measurements. Set `--color always` or `--color never` to override automatic terminal color detection.

The comparison creates `comparison-<filter>.json` beside the current summary unless you provide a new `--comparison-output` path. Every emitted row has `old`, `new`, `direction`, and `indicator` fields. A yellow row retains `"direction": "degradation"` and adds `"severity": "slight"`.

`--output-comparison` controls how output affects a saved-report comparison.

- `require` is the default. A report row needs matching output evidence to receive a timing classification.
- `report` lists output differences and keeps timing classification available when the recorded work matches. These timings are diagnostic for a changed response.
- `ignore` omits output status from the comparison and classifies timing using the remaining evidence.

Every mode requires matching workload, hardware, token and cache counts, any reported draft counts, and available measurements. HTTP comparisons record missing token or cache usage and require both draft counts on every replay if any replay provides them. An interrupted model comparison retains its completed pairs and marks timing changes from those results as incomplete. `report` and `ignore` add the mode name to their default JSON filenames. The option applies only when comparing saved reports. Runs still perform their ordinary correctness checks and can fail when results differ or baseline behavior varies.

The comparison aligns test, control or candidate mode, hardware, worker variant, case and metric. It reports the change in the candidate-to-original ratio for comparable rows. Each raw CUDA and CPU report retains timings for every paired sample. The fixtures compare actual buffers bit for bit and identify the first mismatch in the log. Native model records keep token IDs. The paired HTTP captures keep response text, reasoning, reconstructed tool names and JSON arguments, finish reasons, and counts. Comparisons identify the first changed text character or tool-call index when both captures contain the output. A standalone `parity.py capture` adds that content when passed `--include-output`.

HTTP results can be compared after changing the candidate executable path. The workload fingerprint includes baseline executable and artifact hashes, command arguments, environment overrides, and JSON files passed in launch commands. A changed condition leaves the case open for a like-for-like run. Version 2 HTTP workload fingerprints include inherited engine, GPU, thread and loader settings. Older HTTP fingerprints cannot qualify a version 2 comparison automatically. Recheck the older effective environment and work from its capture before using it as diagnostic evidence. List any worker libraries and helper programs in the launch specification's `artifacts` array. The runner records these hashes for each arm and rejects a round if either arm's executable, declared artifacts, configuration files, or requests change while it runs.

Native Flash-Next results record file identities for the model shards and pack, along with a hash of the optional expert profile. The runner checks those identities after every paired round so replacing a file of the same size invalidates the comparison.

The Inkling ShortConv and gated delta fixtures verify both the first operation from initialized state and the warmed state after timing.

## Inkling attention merge

The benchmark extracts the production kernel and its dependencies from Git. It applies the unified Strata integration patch to a fresh upstream archive with zero fuzz. The script stages both versions into a portable, checksummed source bundle that can be moved to a dedicated test host.

```sh
# In either comparison worktree, with the pinned Git objects available
python3 bench/native/attention.py prepare /tmp/attention-candidate \
  --megla "$MEGLA_CHECKOUT" --strata "$STRATA_CHECKOUT" \
  --candidate "$UNIFIED_CHECKOUT" --candidate-revision "$UNIFIED_REVISION"

python3 bench/native/attention.py prepare /tmp/attention-control \
  --megla "$MEGLA_CHECKOUT" --strata "$STRATA_CHECKOUT" --control

# On a quiet test host, select the same physical device for each bundle.
nvidia-smi -L
python3 bench/native/attention.py run /tmp/attention-control /tmp/attention-control.json \
  --arch 60 --device "$P100_UUID"
python3 bench/native/attention.py run /tmp/attention-candidate /tmp/attention-candidate.json \
  --arch 60 --device "$P100_UUID"
```

Set `--nvcc` and `--host-compiler` if the host needs a specific toolkit or compiler. Save the output JSON from each run under a new filename. Repeat independent runs on each supported GPU. Record hardware, clock state and the exact revision with the results. The report includes the commands, source checksums, CUDA versions, raw paired timings and their median and median absolute deviation.

The fixture changes row count and attention split count. Megla uses the original one- and two-card head counts per GPU and tests inverse Walsh-Hadamard rotation on and off. Strata tests the optional gate on and off. Every case checks finite, bit-for-bit identical output in separate buffers, then uses the same output address for both timed kernels. CUDA events time warmed graphs in alternating baseline/candidate order to limit clock drift and launch overhead. The baseline control compares the original with itself. Per-case sign tests flag directional changes for investigation. Compare them to control variability and repeat them in independent runs before confirming a regression. An inconclusive timing stays open.

## Expert routing

Use the same prepare and run commands with `bench/native/expert_routing.py` and separate output paths. The kernel suite covers Megla's block sort, job output and fused router projection, Strata Inkling's eight-expert selection, and Strata's single-row and batched Flash-Next/Qwen native CUDA selectors. It also covers Scream Flash-Next's fast candidate picker and the fallback selector, with the resident-expert score adjustment enabled and disabled. The full Flash-Next route combines selection with projection, expert-cache policy and job ordering and needs real-model coverage.

The fixtures run exact upstream and candidate CUDA functions against shared inputs with tied, clustered and distributed scores. They require exact expert IDs and weights, and compare job data and projected logits where the kernels emit them. The standalone and fused Megla cases include a missing optional expert bias. Strata's Flash-Next native route includes masked expert scores. The Strata native selectors and Scream fallback verify separate outputs and then use the same output address for both timed kernels.

## Flash-Next layer-split prefill

Add `--trace-fixed-prefill` to a direct `flash_prefill.py --mode fixed` run to capture checkpoint and split-verifier timing in each worker's stderr. The runner records the same trace settings on both arms and excludes the resulting timings from release comparisons.

Build the pinned, unpatched Strata checkout for Pascal. The following commands assume CUDA 12.8 and a host compiler supported by it. Match the unified build's toolkit and architecture.

```sh
cmake -S "$STRATA_CHECKOUT/engine" -B "$STRATA_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST_COMPILER" \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_PORTABLE=ON \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=OFF
cmake --build "$STRATA_BUILD" --target strata strata-inkling -j 2
```

Use the same model, expert pack, expert profile, card order and worker flags on both sides. The fixed case uses 32-row prefill chunks and disables adaptive expert swaps. The `adaptive` and `blocking-adaptive` cases select automatic prefill chunks and add a decode turn followed by a 326-token prompt. The adaptive case retains the worker's architecture defaults. The blocking case waits for adaptive swap copies at the next verify window by setting `--adapt-async 0`, `STRATA_ADAPT_NOWAIT=0` and `STRATA_ADAPT_LAG=1` on both arms. Use `--control` in place of `--candidate` to measure standalone-to-standalone variation. Either arm of that control can report `variable_baseline`.

```sh
python3 bench/native/flash_prefill.py \
  --baseline "$STRATA_BUILD/strata" --candidate "$UNIFIED_BIN" \
  --model "$FLASH_NEXT_GGUF" --pack "$FLASH_NEXT_PACK" \
  --expert-profile "$EXPERT_PROFILE" \
  --device-order "$P100_0_UUID,$P100_1_UUID" --mode fixed --rounds 5 \
  /tmp/flash-layer-prefill-fixed
```

The runner starts a fresh worker for each run and alternates comparison order. It captures the exact worker commands, binary checksums, GPU identity, token sequences, finish reasons, cache reuse, draft counters, prompt/decode times, time to the first token and two-slot batch admission. It records the expert-cache slot counts on each GPU, plus the chunk size and streamed-expert count reported by the worker. Timing qualification requires matched cache layouts, even when the output comparison policy is `ignore`. The fixed multichunk case crosses two 32-row boundaries. An adaptive prefill comparison also requires a reported batched read on every replay with matching work counts. Keep baseline token variation open until the source is understood. Repeated divergence from a deterministic baseline fails the test.

## Flash-Next attention

Run `bench/native/flash_attention.py prepare` with the pinned Strata checkout and the unified revision. The only external checkout for this fixture is Strata. Use the same `run` options as for Inkling attention.

The split-worker cases check the full and per-card head layouts. The Strata layer cases measure the compact and batched-load QSA kernels separately. The latter sweeps chunk counts around the unrolled block size and through long capacities. The multi-row cases give each row a different live width, including a completely masked row. Every case verifies bit-identical output in separate buffers, then uses the same output address for both timed kernels.

### Flash-Next QSA block scoring

The optional `flash-qsa-block-scores` CUDA test extracts the five- or eight-query long-context scorer directly from each compiled artifact with `cuobjdump`. It checks bit-identical scores and row boundaries, then times alternating launches with the same output buffer. The eight cases cover block counts from 31 through 131,072, including uneven row lengths. Reports retain the binary and cubin hashes, per-case CUDA timing pairs, and the device properties.

Add a `flash_qsa_block_scores` object to the performance plan. Use the pinned standalone Strata executable for `baseline` and the selected unified Strata module for `candidate`. Set the corresponding physical device UUIDs and cubin architecture in `cuda_devices`. The P100 uses architecture 60. The plan defaults to five queries. Set `queries` to 8 to test the eight-query specialization.

```json
{
  "flash_qsa_block_scores": {
    "baseline": "/opt/baselines/strata",
    "candidate": "/opt/unified/libexec/scream-p100/native/strata.so",
    "cuda_root": "/usr/local/cuda",
    "launches": 8
  }
}
```

The fixture needs the CUDA toolkit's driver stubs, shared runtime, headers, and `nvcc` version command. Set `cuobjdump` in the same object if it is outside `PATH`. With the augmented plan, the case appears under CUDA kernels in `--list` and runs with `--all`, `--suite cuda`, or `--test flash-qsa-block-scores`.

## Row normalization and DFlash kernels

Use the Inkling attention commands with `row_norm.py` or `dflash_kernels.py`, giving each source bundle and report a distinct path. The RMS cases cover Megla and Scream split scalar layouts, Strata Inkling floating-point and BF16 output, and Strata layer head rows. Megla's contiguous cases also verify in-place normalization at the model width. Megla timing uses the same output address on both sides. The DFlash cases cover the grouped two-tap convolution and partial attention merge, including Strata's packed codes, scales and empty chunks.

## Model serving

The OpenAI-compatible harness starts one listener at a time and reuses [parity.py](../parity.py) for OpenAI responses and SSE frames. Generate the request fixtures with `python3 bench/native/make_model_workloads.py /tmp/model-workloads`. Set `--long-repetitions` for the desired context and pass an optional `--image`. Use a dedicated loopback port and the same model alias, token file, model file and context settings on both sides. Start with this JSON structure and set both command vectors to the actual standalone or unified worker launchers for the model being compared.

```json
{
  "url": "http://127.0.0.1:54891",
  "model": "inkling2-mini",
  "devices": "GPU-UUID-OF-FIRST-CARD,GPU-UUID-OF-SECOND-CARD",
  "requests": "model-workloads/serial.json",
  "concurrency": 1,
  "request_timeout_s": 600,
  "ready_timeout_s": 480,
  "baseline": {
    "argv": ["/path/to/standalone-runner", "--host", "127.0.0.1", "--port", "54891"]
  },
  "candidate": {
    "argv": ["/path/to/unified-runner", "--host", "127.0.0.1", "--port", "54891"]
  }
}
```

Use `--worker-only` when both arms use the same adapter command and differ only by the worker selected through `--config` or `--engine`. Set `"worker_only": true` in the model plan to apply the same check through `run_performance.py` as well. For a shared wrapper that takes the worker path as a positional argument, set `worker_argv_index` in each launch specification to its zero-based argument index. The harness checks the working directory, effective environment, adapter arguments, and run-file contents. In a run file, only `exe` and the diagnostic `log` path can differ. Leave the check disabled for intentional settings experiments and treat those timings as comparisons of the complete configurations. Use `--rounds 1 --single-pair-diagnostic` for a correctness capture such as first-token logits. The performance report collector excludes those timings. Recognized Unified worker aliases add the dispatcher, `scream-native.path`, and selected native module to the artifact hashes. Arguments following an explicit worker index are treated as worker arguments for module selection. Declare model, helper, and any modules selected internally by an opaque wrapper explicitly. For workloads expected to draft, set `"require_active_drafts": true` in the model plan. Every arm must record at least one offered draft and valid offered and accepted counts for each request before timings can qualify.

The request and optional `token_file` paths are relative to the plan. Each launcher may set `cwd` and `env`. The report records the SHA-256 of each executable. For wrapper commands, list the underlying worker and launcher files in `artifacts`. Relative artifact paths use the launcher's working directory. The harness uses the same explicit physical device order for each launcher. The launcher must start its listener in the foreground on the plan's loopback address and port. Use isolated test launchers and authorized model files. Set `concurrency` to the worker's batch width for `parallel.json`. For controlled two-request streaming groups, set `"concurrency": 2` and `"admission": "second_after_first_output"`. Each second request starts after the first streams model output. The default starts grouped requests together. Use the same admission setting on both arms. Select drafting, KV and projector settings in the launch arguments or environment the original and unified workers actually use. If comparing prompt lookup separately, a plan may set `lookup` to override it in every request.

For the Strata layer HTTP comparison, use `flash-layer-http.json` with the same fixed native arguments and tokenizer on both sides. The first two requests measure cold and warm text streaming. The third exercises multichunk prefill. Retain the workers' native startup logs to verify their effective options and resident expert-cache slots. For a benchmark that does not exercise persisted draft-cost learning, set `"draft_costs": false` in both run files. The adapter can otherwise reuse the same table filename for different executables, making it possible for one arm to load a table while the other relearns it. The example performance plan includes a `flash-next-strata-layer-http` entry for this workload.

```sh
python3 bench/native/model_pairs.py plan.json /tmp/model-control --control --rounds 7
python3 bench/native/model_pairs.py plan.json /tmp/model-comparison --worker-only --rounds 7
```

To reuse an earlier standalone control, match `baseline_workload_contract_sha256`,
`requests_sha256`, and the recorded GPU identities, order, and driver. The baseline
fingerprint excludes candidate configuration so it can be compared across control
and paired reports. The full `workload_contract_sha256` continues to identify
each comparison. Match the actual output and work counts before comparing timings.

Each round saves the per-request report, per-group throughput if applicable, VRAM observations and the correctness comparison. The summary includes request and group timings with identical responses, token counts and cache counts. It keeps the startup time for each launch and summarizes startup when the responses match.

Each request summary includes `round_results` with the paired status, differing fields and raw timing values. `baseline_stable` records whether the standalone response and work signature stayed the same across rounds. A verified paired mismatch remains a mismatch even if another round has incomplete telemetry or the standalone signature varies. `variable_baseline` describes fully matched pairs whose standalone signatures differ across rounds. These variable workloads do not qualify for a pooled timing comparison.

## ShortConv and gated delta rule

Use `shortconv.py` to compare the Megla and Strata Inkling serial and row-parallel convolution paths with static and dynamic taps. The report covers time across the paired output and history update operations. Use `gated_delta.py`, with the pinned Strata checkout, for the split recurrent step and the Strata layer fused step with sigmoid and SiLU gates. The fixtures check the updated state bit for bit.

The `megla-rollback` variant of `shortconv.py` compares Megla's convolution-history rollback after speculative verification. The `megla-rollback` and `megla-rollback-2c` variants use the one-card and two-card Inkling geometries, respectively. Both test 24, 36, and 48 active slots and several retained-prefix lengths. Each CUDA implementation is checked against independently reconstructed history before timing. The suite runner includes it with `--test shortconv`. Pass `--engine megla-rollback` to `shortconv.py run` to select it directly.

The `flash-commit` variant of `shortconv.py` checks the Flash-Next verifier's per-layer and batched convolution-history commits. It uses 10,240 channels, the six-token DFlash 2 window, and recurrent state laid out as in the model. The fixture covers zero, one, two, three, and six committed rows, with 18 recurrent layers in a split stage and 36 on one device. It checks both implementations against the expected state before timing them on the same history allocation. The suite runner includes this variant with `--test shortconv`. Pass `--engine flash-commit` to `shortconv.py run` to select it directly.

## Packed Flash-Next rows on the host

Run `packed_rows.py` on the same host CPU and with the same compiler for all pairs. The fixture executes the Flash-Next split worker's PLE row selection and decode directly from the pinned source. It uses RAM-resident Q8_0 and IQ4_NL tables, 1 to 256 rows, and sequence boundaries with an EOS and an image token. The fixture supplies synthetic tensor storage and measures the PLE portion of the production function. Use the real-model split profile to measure the complete token embedding path and file-backed tables.

```sh
python3 bench/native/packed_rows.py /tmp/packed-control.json --control --compiler g++-13
python3 bench/native/packed_rows.py /tmp/packed-comparison.json \
  --candidate "$UNIFIED_CHECKOUT" --revision "$UNIFIED_REVISION" --compiler g++-13
```

For repeated CUDA measurements, pass the same `--build-cache` directory to all runs on a host. The cache keys include the sources, compiler identity and build flags. Reports record the executable fingerprint and whether the run compiled that executable.

### Qwen4

Use a Qwen4 profile generated by upstream `setup.sh`, a worker built from
current upstream main, and the corresponding Unified alias. For q4e, build
the upstream worker with `bash engine-q4e/build.sh` and enable
`SCREAM_UNIFIED_Q4E` in the Unified Release build. For the tensor-split
profile, build upstream with `MODEL=q35 bash build.sh` and configure
Unified with `-DSCREAM_MODEL=q35` in a separate build directory.

Point the input profile's `exe` at the upstream binary. The generator
creates a second profile that changes only `exe`. Both arms run the same
Qwen4 adapter, weights, worker arguments, and GPU order.

For Q4E batch workloads expected to draft, use an adapter that reports the
worker's positional `BDONE` draft counts and add
`--require-active-batch-drafts` when generating the plans. The adapter used
for qualification needed [this telemetry patch](q4e-bdone-telemetry.patch).
Apply it only to a separate benchmark adapter copy whose `serve/server.py`
has SHA-256 `c9cc972213e5b844e568966dfae8ae96b210b90585c802b1005f5ab0e91116aa`:

```bash
patch --batch --fuzz=0 -d /path/to/benchmark-strata -p1 \
  < bench/native/q4e-bdone-telemetry.patch
```

Pass that adapter copy as `--strata` for the standalone controls and paired runs.

Q4E's live batch planner updates its cost estimates from verifier timings.
Use `Q4E_BATCH_PROF=1` in a separate diagnostic build to compare window
plans and actual draft work. Apply the
[planner trace patch](q4e-planner-trace.patch) to the diagnostic source copy
to make `planned at` report the selected plan's cost, including any draft
chain steps. Older traces report the cost of the realized row count after
verification, when the timing model may already have changed.

```bash
python3 bench/native/make_qwen4_plans.py /tmp/qwen4-q4e-plans \
  --config /path/to/q4e/profile.json --worker /path/to/unified/bin/q4e \
  --data /path/to/q4e --strata /path/to/strata \
  --model Qwen4-35B-A3B --devices GPU-first-uuid,GPU-second-uuid \
  --source-pins /path/to/build-revisions.json --model-checksums /path/to/SHA256SUMS

python3 bench/native/model_pairs.py /tmp/qwen4-q4e-plans/fresh-4-plan.json \
  /tmp/qwen4-q4e-control --control --rounds 4
python3 bench/native/model_pairs.py /tmp/qwen4-q4e-plans/fresh-4-plan.json \
  /tmp/qwen4-q4e-paired --rounds 4
```

Repeat for fresh loads of 1 and 2 concurrent requests, the long-read plan, and the warm-prefix plan.
Then generate plans for the split profile with `bin/strata-split-2`. For a
vision-enabled Q4E or split profile, pass `--image /path/to/image.jpg` to add a
paired image workload.
Pillow is an optional recipe dependency for vision serving. Install it in the
adapter's Python environment when a test needs EXIF orientation correction or
image conversion for a format the projector cannot read directly. Use the same
adapter environment for both arms. Text-only measurements do not need Pillow.
Use the model ID exposed by the adapter. The harness alternates launch order
and reports exact output and work parity, streaming latency, and aggregate
completion throughput. Treat work-count or output differences as diagnostic.
The published Qwen4 profiles call for two 16 GB P100s and 64 GB of host RAM.
Record any reduced context or slot settings as a separate test profile.
Keep both arms and the standalone control on that same profile, and record
the weights and projector checksums with the reports. Use a verified shard
manifest with `--model-checksums`. Pass the exact source revisions as a JSON
object with `--source-pins`. The plans also fingerprint the adapter,
launcher, tokenizer, and configured projector.

### Qualify a Unified recipe with discrete workers

Use `recipe_launch.py` to resolve a Unified cookbook and recipe, save a discrete
launch specification, and optionally generate a matched HTTP plan. Put Unified
CLI arguments after `--`. The usual profile inheritance, environment
precedence, legacy naming controls, and CLI overrides apply. The script creates
a new private directory with `launch.json` and any required run files.

```sh
python3 bench/native/recipe_launch.py /tmp/q4e-recipe-check \
  --unified-worker /data/unified/bin/q4e \
  --plan-template /data/workloads/fresh-4-plan.json \
  -- --cookbook /data/cookbook.json --recipe qwen4-test \
  --set engine_options.concurrent_requests=4 --port 18080

python3 bench/native/model_pairs.py \
  /tmp/q4e-recipe-check/launch.json /tmp/q4e-recipe-results
```

For a serving pair, both arms use the same adapter, effective startup settings,
and model workload. The generated plan enables `worker_only`. These timings
measure a worker swap behind a shared adapter. Full-launcher qualification
requires plans that run each product's own launcher. The template supplies
`model`, `devices`, `requests`, and optional workload controls. Relative request
and token file paths are resolved from the template directory. The script
generates the URL from the recipe's loopback host and port. List pinned model
and helper files in each template launch specification's `artifacts` to
preserve their hashes in the generated plan. Relative artifact paths resolve
against the template launch's working directory.

Pass `--worker` for a discrete executable. A Strata recipe with an imported
run file can use its existing `exe`. For Megla, select the single-card build
using `--set engine_options.inkling_cards=1` and pass discrete and Unified
`ink2_1c` executables. The default is `ink2_v1` with two cards. Set any
`ink2_1c_*` tuning through the recipe's `env` map as usual.

| Recipe backend | Serving | Native |
| --- | --- | --- |
| `q4e` | External Qwen 4 Strata adapter and run file | Q4E prompt-file JSON input or portable token-ID JSON |
| `strata-split` | Strata adapter and one tensor-split worker, including Qwen 4 split and compatible SSD builds | Native worker argv or portable token-ID JSON |
| `strata` | Strata adapter and one upstream layer worker | Native worker argv or portable token-ID JSON |
| `strata-inkling` | Compatible Strata adapter and one Inkling worker | Native benchmark argv or portable token-ID JSON |
| `ink2_v1` | Shared Megla socket adapter and one- or two-card Megla executable | Binary token file or portable token-ID JSON |

Use a Unified worker alias that matches the recipe and the architecture of
the discrete executable. A recipe's staged-adapter requirements for projector
placement and residency still apply. Plan inputs cover startup settings and start with fresh runtime state.
Use requests to test per-request fields. Configure a single worker when the
saved profile includes `split_fallback`. The translator diagnoses
Unified-only worker sampling flags, reduced Megla passes, shared Megla sampler,
Strata runtime-settings blocks, and Unified-specific Strata tool streaming.

For a discrete launch without an HTTP template, omit `--plan-template` and
`--unified-worker`. Read `baseline.argv`, `baseline.cwd`, and `baseline.env` in
`launch.json`. Execute the argument array from that working directory with the
environment overlay. Use the same ambient model and service environment that
was present at generation. The script records changed values and explicit
process variable removals. Native examples can use the same recipe with
`--mode native` and the corresponding token or prompt-file inputs.

The report records the selected profile, the cookbook file hash when available,
and supplied CLI and environment override names. It includes values for a
small allowlist of numeric and boolean settings. Supply benchmark
authentication using the template's `token_file` path or the adapter's
inherited environment. Keep generated launch and run files private because
they can contain local paths and tuning values.

### Strata Inkling handoff telemetry

For Inkling parity runs that promote a solo request into a batch slot, apply
[strata-draft-handoff-telemetry.patch](strata-draft-handoff-telemetry.patch) to a
separate copy of the benchmark adapter. The patch is for Strata `b28ca95` with
`serve/server_parts/core.py` SHA-256
`4062c1675ed3b9454238d61c44506b4d8f9203420ba6f1e8713da4f4b27bfb28`.

```bash
patch --batch --fuzz=0 -d /path/to/benchmark-strata -p1 \
  < bench/native/strata-draft-handoff-telemetry.patch
```

Use the same patched adapter on both arms. Compare the native admission order,
slot, cache reuse and promotion boundary before interpreting paired timing.
