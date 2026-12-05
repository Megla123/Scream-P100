# Optional Unified Engine

Build this directory separately using the CUDA toolkit used by the regular Scream build.

```sh
cmake -S engine-unified -B build-unified -DCMAKE_BUILD_TYPE=Release
cmake --build build-unified --target scream-p100 --parallel 4
build-unified/scream-p100 --list-backends
```

If multiple CUDA installations are present, set both
`-DCUDAToolkit_ROOT=/path/to/cuda-12.8` and
`-DCMAKE_CUDA_COMPILER=/path/to/cuda-12.8/bin/nvcc` when configuring a fresh
build directory. The compiler and libraries should come from the same toolkit.

If the CUDA libraries are outside the system loader's search path, make
the matching toolkit's library directory available before launching a
worker. For example, with the toolkit above:

```sh
export LD_LIBRARY_PATH="/path/to/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The dispatcher loads CUDA dependencies when it opens the selected worker.
Use `ldd build-unified/native/strata.so` to check resolution for the
Flash-Next layer worker, or check the module for the selected worker in
the same directory.

Use a separate build directory with `-DSCREAM_UNIFIED_32G=ON` for the
SSD-backed tensor-split worker. Keep the entire build directory together
if you move it, including `bin/`, `native/`, and `scream-native.path`.

## Select a worker using the existing launchers

### Flash-Next

The root `run.sh` uses the `exe` field in the existing Strata run JSON.
Leave that field pointing at your existing worker to keep using it. To select
Unified, copy your run JSON and change only `exe` to the absolute path to
`build-unified/bin/strata-split-2` for tensor split or
`build-unified/bin/scream-strata-layer` for layer split. Pass the copy to
`bash run.sh DATA --config FILE`. Keep the arguments and weights appropriate
to the selected backend. The build-provided aliases also expose the selected
worker's option support to the existing Strata adapter.

Both tensor-split variants are included. Build with
`-DSCREAM_UNIFIED_32G=OFF` for the ordinary RAM-backed worker or
`-DSCREAM_UNIFIED_32G=ON` for the SSD-backed worker. Each build provides
`bin/strata-split-2`. Point the run file to the build that matches the
original engine's mode and keep the model and expert-cache settings the
same. The ordinary RAM-backed variant builds, but its full-model runtime
comparison requires a host that can run the original non-SSD profile.

The default Unified tensor-split build targets Flash-Next. To try the
Qwen4-35B-A3B geometry with Unified, use a separate CUDA build directory
with `-DSCREAM_MODEL=q35` and point the Qwen4 run file's `exe` to that
directory's `bin/strata-split-2`. Keep the Qwen4 weights, draft vocabulary
and run arguments. `FNX_DFLASH2` selects the optional drafter, which uses
the model's draft layer even when `--spec 0` disables the MTP chain.
Qwen4 runtime qualification requires the matching model and drafter weights.
The original Qwen4 path still uses `MODEL=q35 bash build.sh` and its
existing run-file selection.

To reproduce that comparison, follow the
[paired model benchmark instructions](../bench/native/README.md#model-serving).
Use the original worker in the baseline run file and the optional worker
in the candidate copy and run the harness with `--worker-only`. Save both run files and the benchmark output with
the results so the model, RAM tier, cache settings, and generated output
can be checked alongside the timing.

### Inkling

The Inkling launcher defaults to its existing worker and still accepts
`INK2_CARDS` and `INK2_MULTI`. To run the Unified Megla backend, pass its
socket-compatible worker path to the optional launcher. Leave `INK2_MULTI`
unset for the Unified Megla worker. Select `INK2_MULTI=tpb` or `INK2_MULTI=pp`
with the original workers for Megla's multi-conversation mode.

```sh
bash engine-unified/run-inkling.sh DATA 512k 8080 --engine /absolute/path/build-unified/bin/ink2_v1
INK2_CARDS=1 bash engine-unified/run-inkling.sh DATA 32768 8080 --engine /absolute/path/build-unified/bin/ink2_1c
```

Select the Unified Strata Inkling executable through the `exe` field of a
Strata Inkling run JSON with a Strata server that supports that worker.
Use `build-unified/bin/strata-inkling` as the executable and keep the Strata
Inkling model, tokenizer and worker arguments in that same run file.

The Unified Megla worker also accepts `--read-experts K1,K2,K3`, `--read-exact N`,
and `--read-split-tail 0|1`. Pass them after selecting it with `--engine`.
These options override the corresponding `INK2_READ_*` environment values.
Full experts and split disabled remain the defaults. Lighter expert counts
are experimental on the two-card worker. They can change the generated
answer, including when the prompt requests an exact format. On two P100s,
split `4,4,8` shortened prefill by 4.6–4.8% on six exact-output samples
across two launch orders. On the other two samples, it returned
`739 packages` where the full-expert worker returned the requested bare
number `739`. Split `3,3,8` shortened prefill by 6.8–7.9% across
the fixture. It preserved the final answer on the same six samples, but
changed the response including reasoning on all eight. Its arithmetic
answer repeated the question and computation after the number.
This fixture does not measure general reasoning quality.

Each executable in `bin/` selects the matching native module by its filename.
For direct native use, invoke `scream-p100 --backend NAME` followed by that
worker's normal arguments. This build adds no Recipe or Cookbook layer.

## Source layout

The optional build stages copies of Scream's existing workers and applies
`workers.patch` to those copies. It also stages the Strata engine snapshot
from Niko1221/Strata v0.2.22 at `b28ca95e3e6847f2d5e317994f253b66716deeaa`
before applying `strata-integration.patch`. The snapshot is committed with its
license. The split worker uses the checked-in llama.cpp headers from
`3cf03257f219afbe7334045ff7c6a06ac68c627d`, the same revision used by the existing build.
CMake performs no network fetch. The original build scripts and
engine source trees remain usable independently.

## Reproduce the performance comparisons

Paul77M prepared this optional build and compared it on two 16 GiB Tesla
P100s. Earlier Megla and tensor-split measurements used Scream main
`60bbae1`. Record the control and candidate revisions with any new
measurements so results remain attributable after upstream updates. The
RAM-backed tensor-split model profile requires a host with enough memory
to run the original non-SSD profile.

Use the pinned standalone Scream revision listed in
[bench/native/source-pins.json](../bench/native/source-pins.json) for the
original Megla and tensor-split workers. The unpatched Strata snapshot in
this tree can also be built directly as the standalone Strata control:

```sh
cmake -S engine-unified/vendor/strata -B build-strata-control \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_PORTABLE=ON \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build-strata-control --target strata strata-inkling --parallel 2
```

Use the same CUDA toolkit and host compiler for both builds. Follow the
[benchmark instructions](../bench/native/README.md) to pair the executables
on the same GPU UUIDs with the same weights and launch settings. The
native Flash-Next prefill harness takes the `scream-p100` dispatcher as
`--candidate`. The HTTP harness uses the worker aliases in run files
as shown above.
