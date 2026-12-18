#!/usr/bin/env python3
"""Compare native ShortConv execution and Flash-Next history commits."""
import json

from paired_cuda import HERE, candidate_header, candidate_sources, benchmark_cli, constants, function, git, staged_strata, wrap, write_bundle


MEGLA = ("engine-inkling2/src/ink2_kern.cuh", "engine-inkling2/src/ink2_pf.cuh")
STRATA = "src/inkling2/cuda/ink_kernels.cuh"
FLASH_VERIFY = "src/kernels/cuda/verify_kernels.cu"


def megla(kernels, prefill):
    return (constants(kernels, ("NCONV",)) + function(kernels, "k_conv") +
            function(prefill, "k_conv_par") + function(prefill, "k_conv_state"))


def megla_rollback(source, cards):
    return (constants(source, ("N", "NKV", "HD", "NPHYS", "LS", "LE", "NPASS", "MAXT")) +
            f"constexpr int KVC = (NKV / {cards}) * HD, NSLOT = NPHYS + (NPASS - 1) * (LE - LS);\n"
            "constexpr int SLOTST = 6 * KVC + 6 * N, HISTS = 2 * MAXT * (KVC + N);\n" +
            function(source, "k_conv_roll"))


def strata(source):
    names = ("ink_sconv_step", "k_ink_sconv4_seq", "k_ink_sconv4_seq_par", "k_ink_sconv4_save_hist")
    return "".join(function(source, name) for name in names)


def flash_commit(source):
    return "".join(function(source, name) for name in ("gdn_conv_commit_kernel", "gdn_conv_commit_layers_kernel"))


def source_bundle(args):
    pins = json.loads((HERE / "source-pins.json").read_text())
    megla_before = [git(args.megla, "show", f"{pins['megla_inkling']}:{path}") for path in MEGLA]
    strata_before, flash_before = (git(args.strata, "show", f"{pins['strata']}:engine/{path}")
                                   for path in (STRATA, FLASH_VERIFY))
    headers = {}
    if args.control:
        revision = None
        megla_after, strata_after, flash_after = megla_before, strata_before, flash_before
    else:
        revision = git(args.candidate, "rev-parse", f"{args.candidate_revision}^{{commit}}").strip()
        megla_after = candidate_sources(args.candidate, revision, MEGLA)
        strata_after, flash_after = staged_strata(args, revision, pins["strata"], (STRATA, FLASH_VERIFY))
        headers["shortconv_history.hpp"] = candidate_header(args.candidate, revision, "shortconv_history.hpp")
    header = None if args.control else "shortconv.cuh"
    megla_history = '#include "shortconv_history.hpp"\n' if revision else ""
    snippets = {
        "megla": megla_history + wrap(megla(*megla_before), megla(*megla_after), header),
        "megla-rollback": megla_history + wrap(megla_rollback(megla_before[0], 1), megla_rollback(megla_after[0], 1), None),
        "megla-rollback-2c": megla_history + wrap(megla_rollback(megla_before[0], 2), megla_rollback(megla_after[0], 2), None),
        "strata": wrap(strata(strata_before), strata(strata_after), header),
        "flash-commit": wrap(flash_commit(flash_before), flash_commit(flash_after),
                             "shortconv_history.hpp" if revision else None),
    }
    write_bundle(args, pins, revision, snippets, "shortconv_under_test.cuh", "shortconv.cuh", "shortconv.cu",
                 headers=headers)


if __name__ == "__main__":
    benchmark_cli(__doc__, source_bundle, {
        "megla": ("shortconv.cu", ["-O2", "-DMEGLA_SHORTCONV=1"]),
        "megla-rollback": ("shortconv.cu", ["-O2", "-DMEGLA_ROLLBACK=1"]),
        "megla-rollback-2c": ("shortconv.cu", ["-O2", "-DMEGLA_ROLLBACK=1"]),
        "strata": ("shortconv.cu", ["-O3", "-DMEGLA_SHORTCONV=0"]),
        "flash-commit": ("shortconv.cu", ["-O3", "-DFLASH_COMMIT=1"]),
    })
