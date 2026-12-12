#!/usr/bin/env python3
"""Compare the production Megla and Strata CUDA expert selectors."""
import json
import re

from paired_cuda import HERE, candidate_sources, benchmark_cli, constants, function, git, staged_strata, wrap, write_bundle


MEGLA = ("engine-inkling2/src/ink2_kern.cuh", "engine-inkling2/src/ink2_fuse.cuh")
STRATA = (
    "src/inkling2/cuda/ink_moe_cuda.cuh",
    "src/inkling2/cuda/ink_cuda.cuh",
    "src/kernels/cuda/native_router.cu",
)
FLASH = "engine/src/moe.cuh"


def megla(kernels, fused):
    names = ("warp_sum", "block_sum", "sigm", "k_route", "k_route_jobs")
    job, = re.findall(r"^struct EJob \{[^\n]+\};$", kernels, re.MULTILINE)
    counter, = re.findall(r"^__device__ unsigned g_route_cnt;$", fused, re.MULTILINE)
    route = function(kernels, names[-1])
    helpers = ""
    if "route_jobs<false>" in route:
        cache, = re.findall(r"^struct ECache \{.*?^\};", kernels, re.MULTILINE | re.DOTALL)
        helpers = (cache + "\n" + function(kernels, "cache_assign_rows") +
                   "template <bool AssignCache>\n" + function(kernels, "route_jobs"))
    return (constants(kernels, ("N", "NE", "TOPK", "MAXT")) + job + "\n" + counter + "\n"
            + "".join(function(kernels, name) for name in names[:-1]) + helpers + route +
            function(fused, "k_route2"))


def native(router):
    start = router.index("__device__ __forceinline__ float warp_sum(")
    return router[start:router.index("bool valid(", start)]


def strata(moe, constants_source):
    return (constants(constants_source, ("kInkExperts", "kInkTopK")) +
            function(moe, "k_ink_router_select_topk8"))


def flash(moe):
    # Compile the production fallback loop with a single row and the resident-slot map it reads.
    router = function(moe, "k_router_route")
    start = router.index("        float vb[NEXP / 32];")
    end = router.index("        if (fok)", start)
    return ("constexpr int NEXP = 512, TOPK = 10;\n" + constants(moe, ("RRF_CAP",)) +
            function(moe, "rr_topk_fast") +
            "\n__device__ __forceinline__ void rr_fallback_pick(const float (&v)[NEXP / 32], float lam,\n"
            "                                        const int* slot_of, int lane, int* topi, int* ex, float* topw) {\n"
            "    struct { const int* slot_of; } ec{slot_of};\n"
            "    constexpr int layer = 0, t = 0;\n" +
            router[start:end] + "}\n")


def source_bundle(args):
    pins = json.loads((HERE / "source-pins.json").read_text())
    megla_before = [git(args.megla, "show", f"{pins['megla_inkling']}:{path}") for path in MEGLA]
    strata_before = [git(args.strata, "show", f"{pins['strata']}:engine/{path}") for path in STRATA]
    flash_before = git(args.candidate, "show", f"{pins['scream_main']}:{FLASH}")
    if args.control:
        revision = None
        megla_after, strata_after, flash_after = megla_before, strata_before, flash_before
    else:
        revision = git(args.candidate, "rev-parse", f"{args.candidate_revision}^{{commit}}").strip()
        megla_after = candidate_sources(args.candidate, revision, MEGLA)
        strata_after = staged_strata(args, revision, pins["strata"], STRATA)
        flash_after, = candidate_sources(args.candidate, revision, (FLASH,))
    header = None if args.control else "moe_router.cuh"
    snippets = {
        "megla": wrap(megla(*megla_before), megla(*megla_after), header),
        "inkling": wrap(strata(*strata_before[:2]), strata(*strata_after[:2]), header),
        "native": wrap(native(strata_before[2]), native(strata_after[2]), header),
        "flash": wrap(flash(flash_before), flash(flash_after), header),
    }
    write_bundle(args, pins, revision, snippets, "routing_under_test.cuh",
                 "moe_router.cuh", "expert_routing.cu")


if __name__ == "__main__":
    benchmark_cli(__doc__, source_bundle, {
        "megla": ("expert_routing.cu", ["-O2", "-DROUTER=1"]),
        "inkling": ("expert_routing.cu", ["-O3", "-DROUTER=2"]),
        "native": ("expert_routing.cu", ["-O3", "--use_fast_math", "-DROUTER=3"]),
        "flash": ("expert_routing.cu", ["-O3", "--use_fast_math", "-DROUTER=4"]),
    })
