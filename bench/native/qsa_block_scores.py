#!/usr/bin/env python3
"""Compare a Flash-Next QSA scorer from two compiled CUDA artifacts."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from paired_cuda import HERE, gpu_uuid, output, positive_count, sha256, summarize


DEVICE_FIELDS = "name,uuid,pci.bus_id,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem"


def extract_scorer(binary, directory, cuobjdump, architecture, queries=5):
    symbol_fragment = f"block_scores_dx_kernelILi{queries}E"
    directory.mkdir()
    subprocess.run([cuobjdump, "--gpu-architecture", architecture, "--extract-elf", "all", binary],
                   cwd=directory, check=True, stdout=subprocess.PIPE)
    matches = []
    for cubin in sorted(directory.glob("*.cubin")):
        sections = output(["readelf", "-W", "-S", cubin], stderr=subprocess.DEVNULL)
        matches.extend((cubin, name) for name in re.findall(r"\.text\.(\S+)", sections) if symbol_fragment in name)
    if len(matches) != 1:
        raise ValueError(f"Expected one {architecture} scorer for {queries} queries in {binary}, found {len(matches)}")
    return matches[0]


def benchmark(args):
    before = args.baseline.resolve(strict=True)
    after = before if args.control else args.candidate.resolve(strict=True)
    toolkit = args.cuda_root.resolve(strict=True)
    libraries = [directory for directory in (toolkit / "lib64", toolkit / "lib") if directory.is_dir()]
    if not libraries:
        raise ValueError(f"No CUDA libraries in {toolkit}")
    library_options = [flag for directory in libraries for flag in ("-L", directory, "-L", directory / "stubs")]
    architecture = f"sm_{args.arch}"
    gpu = ["nvidia-smi", "-i", args.device, "--query-gpu=" + DEVICE_FIELDS, "--format=csv,noheader,nounits"]
    env = os.environ | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": args.device,
                        "CUDA_MODULE_LOADING": "LAZY"}
    paths = list(map(str, libraries))
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    fixture = HERE / "qsa_block_scores.cpp"
    sources = {source.name: sha256(source) for source in (fixture, HERE / "kernel_benchmark.cuh")}
    pins = json.loads((HERE / "source-pins.json").read_text())
    inputs = {artifact: sha256(artifact) for artifact in {before, after}}
    runtime = next((path for directory in libraries if (path := directory / "libcudart.so").is_file()), None)
    if runtime is None:
        raise ValueError(f"No shared CUDA runtime in {toolkit}")
    with TemporaryDirectory(prefix="scream-qsa-block-scores-") as temporary:
        root = Path(temporary)
        binary = root / "measure-qsa-block-scores"
        compile_fixture = [args.host_compiler, "-std=c++17", "-O2", "-I", toolkit / "include",
                           fixture, *library_options, "-lcudart", "-lcuda", "-o", binary]
        subprocess.run(compile_fixture, check=True)
        kernel_arguments, identities = [], {}
        for role, artifact in (("baseline", before), ("candidate", after)):
            cubin, symbol = extract_scorer(artifact, root / role, args.cuobjdump, architecture, args.queries)
            kernel_arguments.extend((cubin, symbol))
            identities[role] = {"path": str(artifact), "binary_sha256": inputs[artifact],
                                "cubin_sha256": sha256(cubin), "symbol": symbol}
        workload = {"architecture": architecture, "queries": args.queries, "baseline_binary_sha256": identities["baseline"]["binary_sha256"],
                    "baseline_cubin_sha256": identities["baseline"]["cubin_sha256"], "cuda_module_loading": "LAZY",
                    "fixture_sources": sources, "cuda_runtime_sha256": sha256(runtime)}
        command = [binary, *kernel_arguments, str(args.repeats), str(args.launches), str(args.queries)]
        initial_gpu = output(gpu).strip()
        process = subprocess.run(command, env=env, text=True, capture_output=True)
        if process.returncode:
            raise RuntimeError(process.stderr.strip() or f"Scorer fixture exited with status {process.returncode}")
        cases = summarize(process.stdout, args.repeats)
        if len(cases) != 8:
            raise ValueError("The scorer fixture did not complete all eight cases")
        final_gpu = output(gpu).strip()
        if any(sha256(artifact) != fingerprint for artifact, fingerprint in inputs.items()):
            raise RuntimeError("A QSA benchmark artifact changed during the comparison")
    return {
        "artifacts": identities, "binary_workload": workload, "source_pins": pins, "files": sources,
        "comparison": "baseline_control" if args.control else "baseline_vs_candidate",
        "command": shlex.join([sys.executable, *sys.argv]), "device_before": initial_gpu,
        "nvcc_version": output([toolkit / "bin/nvcc", "--version"]).strip(),
        "host_compiler_version": output([args.host_compiler, "--version"]).strip(),
        "repeats": args.repeats, "launches_per_sample": args.launches,
        "variants": {"strata": {"build_command": shlex.join(map(str, compile_fixture)),
                                "fixture_command": shlex.join(map(str, command)),
                                "fixture_log": process.stderr.strip(), "device_after": final_gpu, "cases": cases}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    arms = parser.add_mutually_exclusive_group(required=True)
    arms.add_argument("--candidate", type=Path)
    arms.add_argument("--control", action="store_true")
    parser.add_argument("--device", type=gpu_uuid, required=True)
    parser.add_argument("--arch", type=int, default=60)
    parser.add_argument("--queries", type=int, choices=(5, 8), default=5)
    parser.add_argument("--cuda-root", type=Path, required=True)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--host-compiler", default="g++")
    parser.add_argument("--repeats", type=positive_count, default=31)
    parser.add_argument("--launches", type=positive_count, default=8)
    args = parser.parse_args()
    if args.results.exists():
        parser.error(f"Results file {args.results} already exists")
    data = benchmark(args)
    with args.results.open("x") as report:
        json.dump(data, report, indent=2)
        report.write("\n")


if __name__ == "__main__":
    main()
