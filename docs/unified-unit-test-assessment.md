# Unified Engine unit-test assessment

The inventory covers **970 candidate function definitions**. It includes the
Unified launchers, configuration system, shared native code, browser reference,
benchmark tooling, and worker functions touched by Unified-specific patches.
Standalone engine source trees, upstream vendor code outside those changes,
and test functions are outside this inventory.

## Current coverage without refactoring

| Candidate area | Definitions | Function entries observed | Executable-line coverage measured |
| --- | ---: | ---: | ---: |
| Configuration, launcher, and documentation tooling | 115 | 107 / 115 (93.0%) | 1,526 / 1,786 (85.4%) |
| Native benchmark tooling | 128 | 72 / 128 (56.3%) | 1,007 / 1,853 (54.3%) |
| Owned C++ host headers, dispatcher, and module entry | 107 | 22 / 107 (20.6%) | 152 / 224 (67.9%) in the instrumented subset |
| Owned CUDA headers | 30 | Unmeasured | Unmeasured |
| Unified patches to staged workers (standard build) | 354 | Unmeasured | Unmeasured |
| Unified patches to staged Strata | 147 | Unmeasured | Unmeasured |
| Native benchmark fixtures and helpers | 82 | Unmeasured | Unmeasured |
| Unified build functions (CMake) | 4 | 4 / 4 exercised during configuration | Unmeasured |
| Interactive configuration page | 3 named functions | 3 / 3 exercised by browser checks | Unmeasured |
| **Total** | **970** | **208 observed (21.4% of the inventory)** | **No repository-wide line percentage established** |

Python branch coverage was 722 / 910 (79.3%) for configuration and 369 / 660
(55.9%) for benchmark tooling. Function entry means the suite reached a function
body. It can leave edge cases, cleanup paths, and error branches untested.

A follow-up measurement after the paired benchmark review fixes covered
355 of 442 statements (80.3%) and 139 of 184 branches (75.5%) in
`bench/native/model_pairs.py`. It used the 64 native benchmark tests and 12
HTTP parity tests with subprocess collection. The inventory above records
the broader assessment snapshot.

Python measurements use coverage.py with subprocess collection and the configuration
and benchmark suites. Native measurements use GCC coverage counters on a dispatcher
and stub module smoke test and three passing host fixtures for lookup, loop traversal,
and sampling-field parsing carried forward from the configuration branch. CUDA
and patched functions were inventoried statically using a C++ parser against
the generated standard build. The counts include a patched function once per
staged source definition when its range intersects a changed hunk. This is an
approximate inventory. CUDA extensions, conditional variants, and templates
can change what the compiler emits. The SSD-specific transformed source is a
separate build variant that still needs instrumentation. The two SSD patch scripts
modified by Unified have changes at module scope, with no changed function
definitions. Their staging behavior is a candidate for process-level tests.

A fourth historical fixture for seeded speculative sampling required a namespace
adjustment against the current headers. It then failed its seeded-sequence
assertion. Its execution is excluded from the numbers above. Before porting it,
compare that expectation with the current verifier's acceptance and RNG
contract. The fixture result alone does not establish a runtime regression.

## What can be tested before refactoring

- Exercise dispatcher selection, relocation, missing modules, invalid arguments,
  and legacy naming with a small fixture shared library. Verify the environment
  the process receives and the final run file seen by the HTTP adapter.
- Add host fixtures for GGUF bounds, overflow and truncation, context geometry,
  integer lists, cache policy, prompt lookup, and sampling boundaries. Use tiny
  synthetic files and deterministic inputs.
- Run CUDA helpers on synthetic buffers without loading a model. Compare output
  against a CPU reference, check boundary widths and in-place operations, and
  run on SM60. Keep kernel unit tests separate from hardware performance runs.
- Add staging checks that build standard and SSD variants from pinned inputs,
  and capture worker protocol with in-process fakes where seams already exist.
  Run scheduler, cache and cancellation checks on small inputs before loading
  full models.
- Add benchmark tests for timing classification, incomplete rounds, manifest
  mismatches, and aggregated concurrent results. Keep browser checks for
  filtering, paging, expanding usage details, and scrolling.

## Refactoring estimate

A simple screen of at least 80 lines and 12 control-flow constructs returned
**66 functions** for inspection. Sixty are in patched worker or Strata functions
and six are in owned host or Python code. This screen queues review. Actual
refactoring should focus on cases where CPU decisions, testable contracts, and
side effects can be separated.

| Area | First-pass functions to split | Estimated replacement functions | Estimated resulting definitions | Estimated function-entry coverage with added tests |
| --- | ---: | ---: | ---: | ---: |
| Configuration and launch | 3 | 9 | 121 | 111–117 / 121 (92–97%) |
| Benchmark tooling | 2 | 6 | 132 | 100–111 / 132 (76–84%) |
| Owned C++ host | 1 | 3 | 109 | 70–86 / 109 (64–79%) |
| Owned CUDA | 0 | 0 | 30 | 20–26 / 30 (67–87%) |
| Staged worker patches | Up to 7 | 21 | 368 | 85–120 / 368 (23–33%) |
| Staged Strata patches | Up to 5 | 15 | 157 | 50–72 / 157 (32–46%) |
| Native benchmark fixtures and helpers | 0 | 0 | 82 | 55–65 / 82 (67–79%) |
| Unified build functions | 0 | 0 | 4 | 4 / 4 (100%) |
| Interactive reference | 0 | 0 | 3 | 3 / 3 (100%) |
| **Total** | **Up to 18** | **54** | **1,006** | **498–604 / 1,006 (50–60%)** |

These are planning estimates for a roughly three-way split per selected
function plus new tests. They assume instrumented CUDA runs, a usable SSD test
build, and representative protocol fixtures. Refactoring by itself does not
increase coverage. For comparable executable-line targets, plan for **90–95%**
in Python configuration and **70–82%** in Python benchmark tooling after the
new tests. Repeat native line instrumentation with all target variants before
setting a native line-coverage target. The 67.9% measured today uses only the
host lines included in the smoke and fixture builds.

Start with configuration argument resolution, the two launcher entry points
that combine validation and process startup, the two benchmark coordinators,
and the GGUF geometry reader. For staged code, identify scheduling policy,
draft selection, GGUF checks and launch-plan construction that can be extracted
without moving CUDA ownership or changing numerical order. Leave large CUDA
execution functions intact until a concrete test seam justifies the change.

**Branch decision:** Keep the narrow startup validation tests with their
behavior change. Put the broader unit tests and any refactors on a follow-up
branch based on this draft. The first six owned functions span a manageable
host-only change. The staged extractions intersect GPU execution paths and need
their own parity and performance review. This assessment does not apply those
refactors.
