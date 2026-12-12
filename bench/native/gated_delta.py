#!/usr/bin/env python3
"""Compare the split and Strata layer gated delta-rule kernels."""
import json
import re

from paired_cuda import HERE, candidate_sources, benchmark_cli, constants, function, git, staged_strata, wrap, write_bundle


SPLIT = ("engine/src/kernels.cu", "engine/src/model.hpp")
STRATA = "src/kernels/cuda/fused_gdn.cu"


def split(kernels, geometry):
    width, = set(re.findall(r"\bHS\s*=\s*(\d+)\b", geometry))
    return f"constexpr int HS = {width};\n" + function(kernels, "k_gdn_step")


def strata(kernels):
    return (constants(kernels, ("S", "RG")) + "constexpr int RPG = S / RG;\n"
            "template <bool SILU>\n" + function(kernels, "gdn_step_norm_kernel"))


def source_bundle(args):
    pins = json.loads((HERE / "source-pins.json").read_text())
    split_before = [git(args.candidate, "show", f"{pins['scream_main']}:{path}") for path in SPLIT]
    strata_before = git(args.strata, "show", f"{pins['strata']}:engine/{STRATA}")
    if args.control:
        revision = None
        split_after, strata_after = split_before, strata_before
    else:
        revision = git(args.candidate, "rev-parse", f"{args.candidate_revision}^{{commit}}").strip()
        split_after = candidate_sources(args.candidate, revision, SPLIT)
        strata_after, = staged_strata(args, revision, pins["strata"], (STRATA,))
    header = None if args.control else "gated_delta_rule.cuh"
    snippets = {
        "split": wrap(split(*split_before), split(*split_after), header),
        "strata": wrap(strata(strata_before), strata(strata_after), header),
    }
    write_bundle(args, pins, revision, snippets, "gdn_under_test.cuh", "gated_delta_rule.cuh", "gated_delta.cu")


if __name__ == "__main__":
    benchmark_cli(__doc__, source_bundle, {
        "split": ("gated_delta.cu", ["-O3", "--use_fast_math", "-DGDN_SPLIT=1"]),
        "strata": ("gated_delta.cu", ["-O3", "--use_fast_math", "-DGDN_SPLIT=0"]),
    }, require_megla=False)
