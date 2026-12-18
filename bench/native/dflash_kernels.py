#!/usr/bin/env python3
"""Compare two-tap DFlash convolution and DFlash attention partial merges."""
import json

from paired_cuda import HERE, candidate_header, candidate_sources, benchmark_cli, constants, function, git, staged_strata, wrap, write_bundle


MEGLA = ("engine-inkling2/src/ink2_dflash2.cuh", "engine-inkling2/src/ink2_kern.cuh")
STRATA = (
    "src/kernels/cuda/dflash2.cu",
    "include/strata/kernels/dflash2.hpp",
    "src/kernels/cuda/s26_tsum.cuh",
)


def megla(kernels, core):
    return (constants(core, ("N", "HD")) + constants(kernels, ("D2H", "D2G")) +
            "constexpr int D2NG = N / D2G, D2DYN = 4 * D2NG;\n" +
            "".join(function(kernels, name) for name in ("k_d2_conv", "k_d2_comb")))


def strata(kernels, core):
    names = ("df2_wave_sum", "df2_wave_max", "quant_block", "conv_kernel", "attn_merge_kernel",
             "conv_quant_kernel", "conv_rms_quant_kernel")
    return ("namespace s26ts = strata::kernels::s26ts;\n" +
            constants(core, ("kDf2Hd", "kDf2Kv", "kDf2Gqa", "kDf2MaxChunks")) +
            "constexpr int HD = kDf2Hd;\n" + "".join(function(kernels, name) for name in names))


def source_bundle(args):
    pins = json.loads((HERE / "source-pins.json").read_text())
    original_strata = pins["strata"]
    megla_before = [git(args.megla, "show", f"{pins['megla_inkling']}:{path}") for path in MEGLA]
    strata_before = [git(args.strata, "show", f"{original_strata}:engine/{path}") for path in STRATA]
    headers = {"s26_tsum.cuh": strata_before[2]}
    if args.control:
        revision = None
        megla_after, strata_after = megla_before, strata_before[:2]
    else:
        revision = git(args.candidate, "rev-parse", f"{args.candidate_revision}^{{commit}}").strip()
        megla_after = candidate_sources(args.candidate, revision, MEGLA)
        strata_after = staged_strata(args, revision, original_strata, STRATA[:2])
        headers["attention_reduce.cuh"] = candidate_header(args.candidate, revision, "attention_reduce.cuh")
    common = None if args.control else "dflash_convolution.cuh"
    include = '#include "attention_reduce.cuh"\n' if revision else ""
    snippets = {
        "megla": include + wrap(megla(*megla_before), megla(*megla_after), common),
        "strata": include + '#include "s26_tsum.cuh"\n' +
                  wrap(strata(*strata_before[:2]), strata(*strata_after), common),
    }
    write_bundle(args, pins, revision, snippets, "dflash_under_test.cuh",
                 "dflash_convolution.cuh", "dflash_kernels.cu", headers=headers)


if __name__ == "__main__":
    benchmark_cli(__doc__, source_bundle, {
        "megla": ("dflash_kernels.cu", ["-O2", "-DMEGLA_DFLASH=1"]),
        "strata": ("dflash_kernels.cu", ["-O3", "-DNDEBUG", "-DMEGLA_DFLASH=0"]),
    })
