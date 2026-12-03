#!/usr/bin/env python3
"""Compare CUDA RMS normalization through the production engine kernels."""
import json
import re

from paired_cuda import HERE, candidate_sources, benchmark_cli, constants, function, git, staged_strata, wrap, write_bundle


MEGLA = "engine-inkling2/src/ink2_kern.cuh"
SPLIT = "engine/src/kernels.cu"
STRATA = (
    "src/inkling2/cuda/ink_kernels.cuh",
    "src/inkling2/cuda/ink_cuda.cuh",
    "src/kernels/cuda/native_gr_norm.cu",
)


def extract(source, names):
    return "".join(function(source, name) for name in names)


def ink(kernels, core):
    epsilon, = re.findall(r"^constexpr float kInkRmsEps[^\n]*;", core, re.MULTILINE)
    return (epsilon + "\n" + extract(core, ("warp_sum", "block_sum")) +
            function(kernels, "k_ink_rms_norm"))


def source_bundle(args):
    pins = json.loads((HERE / "source-pins.json").read_text())
    megla_before = git(args.megla, "show", f"{pins['megla_inkling']}:{MEGLA}")
    split_before = git(args.candidate, "show", f"{pins['scream_main']}:{SPLIT}")
    strata_before = [git(args.strata, "show", f"{pins['strata']}:engine/{path}") for path in STRATA]
    if args.control:
        revision = None
        megla_after, split_after, strata_after = megla_before, split_before, strata_before
    else:
        revision = git(args.candidate, "rev-parse", f"{args.candidate_revision}^{{commit}}").strip()
        megla_after, = candidate_sources(args.candidate, revision, (MEGLA,))
        split_after, = candidate_sources(args.candidate, revision, (SPLIT,))
        strata_after = staged_strata(args, revision, pins["strata"], STRATA)

    header = None if args.control else "rms_norm.cuh"
    megla_names = ("warp_sum", "block_sum", "k_rms")
    split_names = ("wsum", "block_sum", "k_rms_norm_rows", "k_rms_norm_streams")
    native_names = ("norm_warp_sum",)

    def native(source):
        return extract(source, native_names) + "template <int BlockSize>\n" + function(source, "weighted_rms_norm")

    snippets = {
        "megla": wrap(constants(megla_before, ("N",)) + extract(megla_before, megla_names),
                      constants(megla_after, ("N",)) + extract(megla_after, megla_names), header),
        "split": wrap(extract(split_before, split_names), extract(split_after, split_names), header),
        "inkling": wrap(ink(*strata_before[:2]), ink(*strata_after[:2]), header),
        "native": wrap(native(strata_before[2]), native(strata_after[2]), header),
    }
    write_bundle(args, pins, revision, snippets, "rms_under_test.cuh", "rms_norm.cuh", "row_norm.cu")


if __name__ == "__main__":
    benchmark_cli(__doc__, source_bundle, {
        "megla": ("row_norm.cu", ["-O2", "-DNORM=1"]),
        "split": ("row_norm.cu", ["-O3", "--use_fast_math", "-DNORM=2"]),
        "inkling": ("row_norm.cu", ["-O3", "-DNORM=3"]),
        "native": ("row_norm.cu", ["-O3", "-DNORM=4"]),
    })
