#!/usr/bin/env python3
"""Compare the production Flash-Next split and QSA attention split-merge kernels."""
import json
import re

from paired_cuda import HERE, candidate_sources, benchmark_cli, constants, function, git, staged_strata, wrap, write_bundle


SPLIT = ("engine/src/kernels.cu", "engine/src/model.hpp")
QSA = "src/kernels/cuda/qsa_decode_attn.cu"


def split(kernels, geometry):
    # Flash-Next and the dense Qwen split variant have the same head count and width.
    dims = []
    for name in ("HD", "NQH"):
        sizes = set(re.findall(rf"\b{name}\s*=\s*(\d+)\b", geometry))
        size, = sizes
        dims.append(f"constexpr int {name} = {size};\n")
    start = kernels.index("struct AttPart {")
    part = kernels[start:kernels.index("};", start) + 2]
    names = ["sigm", "k_attn_local", "k_attn_combine"]
    if "reduce_attention_splits(" in kernels:
        names.insert(0, "reduce_attention_splits")
    return "".join(dims) + constants(kernels, ("ATT_SPLITS",)) + part + "\n" + "".join(
        function(kernels, name) for name in names)


def qsa(source):
    # Fixed compiled geometry of Flash-Next and the public CUDA StepParams layout.
    dimensions = "constexpr int G = 12, kStepWidth = 3, kStepCount = 4;\n"
    start = source.index("__global__ void __launch_bounds__(HD) attn_merge_kernel(")
    end = source.index("#if defined(STRATA_HIP_GFX906)", start)
    return dimensions + constants(source, ("HD", "CHUNK")) + source[start:end]


def source_bundle(args):
    pins = json.loads((HERE / "source-pins.json").read_text())
    split_before = [git(args.candidate, "show", f"{pins['scream_main']}:{path}") for path in SPLIT]
    qsa_before = git(args.strata, "show", f"{pins['strata']}:engine/{QSA}")
    if args.control:
        revision = None
        split_after, qsa_after = split_before, qsa_before
    else:
        revision = git(args.candidate, "rev-parse", f"{args.candidate_revision}^{{commit}}").strip()
        split_after = candidate_sources(args.candidate, revision, SPLIT)
        qsa_after, = staged_strata(args, revision, pins["strata"], (QSA,))
    header = None if args.control else "attention_reduce.cuh"
    snippets = {
        "split": wrap(split(*split_before), split(*split_after), header),
        "qsa": wrap(qsa(qsa_before), qsa(qsa_after), header),
    }
    write_bundle(args, pins, revision, snippets, "flash_attention_under_test.cuh",
                 "attention_reduce.cuh", "flash_attention.cu")


if __name__ == "__main__":
    benchmark_cli(__doc__, source_bundle, {
        "split": ("flash_attention.cu", ["-O3", "--use_fast_math", "-DSPLIT_ATTENTION=1"]),
        "qsa": ("flash_attention.cu", ["-O3", "-DSPLIT_ATTENTION=0"]),
    }, require_megla=False)
