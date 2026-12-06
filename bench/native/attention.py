#!/usr/bin/env python3
"""Compare the Inkling split-merge kernels from pinned Git sources."""
import json
import re

from paired_cuda import HERE, candidate_sources, benchmark_cli, constants, function, git, staged_strata, wrap, write_bundle


MEGLA_HEADER = "engine-inkling2/src/ink2_kern.cuh"
STRATA_HEADER = "src/inkling2/cuda/ink_attn.cuh"
STRATA_CONSTANTS = "src/inkling2/cuda/ink_cuda.cuh"


def megla(source, *, one_card=False):
    default_cards, = re.findall(r"^#define INK2_NC (\d+)$", source, re.MULTILINE)
    cards = 1 if one_card else int(default_cards)
    return (constants(source, ("NH", "HD")) + f"constexpr int NH_C = NH / {cards};\n"
            + "".join(function(source, name) for name in ("sigm", "fwht128", "k_attn_comb")))


def strata(attn, geometry):
    return (constants(geometry, ("kInkHeadDim", "kInkHeads"))
            + constants(attn, ("kInkAttnSplits",))
            + function(attn, "k_ink_flash_gqa_merge"))


def source_bundle(args):
    pins = json.loads((HERE / "source-pins.json").read_text())
    megla_before = git(args.megla, "show", f"{pins['megla_inkling']}:{MEGLA_HEADER}")
    original_strata = pins["strata"]
    before_attn = git(args.strata, "show", f"{original_strata}:engine/{STRATA_HEADER}")
    before_geometry = git(args.strata, "show", f"{original_strata}:engine/{STRATA_CONSTANTS}")
    if args.control:
        revision = None
        megla_after, after_attn, after_geometry = megla_before, before_attn, before_geometry
    else:
        revision = git(args.candidate, "rev-parse", f"{args.candidate_revision}^{{commit}}").strip()
        megla_after, = candidate_sources(args.candidate, revision, (MEGLA_HEADER,))
        after_attn, after_geometry = staged_strata(args, revision, original_strata, (STRATA_HEADER, STRATA_CONSTANTS))

    header = None if args.control else "attention_reduce.cuh"
    snippets = {
        "megla": wrap(megla(megla_before), megla(megla_after), header),
        "megla-one-card": wrap(megla(megla_before, one_card=True), megla(megla_after, one_card=True), header),
        "strata": wrap(strata(before_attn, before_geometry), strata(after_attn, after_geometry), header),
    }
    write_bundle(args, pins, revision, snippets, "attention_under_test.cuh",
                 "attention_reduce.cuh", "inkling_attention.cu")


if __name__ == "__main__":
    benchmark_cli(__doc__, source_bundle, {
        "megla": ("inkling_attention.cu", ["-O2", "-DMEGLA_ATTENTION=1"]),
        "megla-one-card": ("inkling_attention.cu", ["-O2", "-DMEGLA_ATTENTION=1"]),
        "strata": ("inkling_attention.cu", ["-O3", "-DMEGLA_ATTENTION=0"]),
    })
