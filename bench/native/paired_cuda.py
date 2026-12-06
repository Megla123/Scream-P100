"""Fixture staging and paired CUDA timing reports."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent


def output(command, **kwargs):
    return subprocess.check_output(list(map(str, command)), text=True, **kwargs)


def git(repo, *args):
    return output(["git", "-C", repo, *args])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def function(source, name):
    # CUDA functions in the pinned headers close with an unindented brace.
    pattern = rf"^__(?:device|global)__ [^\n]*\b{name}\([^\n]*"
    definitions = [match for match in re.finditer(pattern, source, re.MULTILINE)
                   if not match.group().partition("//")[0].rstrip().endswith(";")]
    if len(definitions) != 1:
        raise ValueError(f"Expected one CUDA definition of {name}, found {len(definitions)}")
    start, = definitions
    line = start.group().rstrip()
    if line.endswith("}") and "{" in line:
        return line + "\n"
    end = re.search(r"^\}", source[start.start():], re.MULTILINE)
    if not end:
        raise ValueError(f"Missing end of function {name}")
    return source[start.start():start.start() + end.end()] + "\n"


def flash_model_geometry(source):
    start = source.index("constexpr int N = 2560")
    end = source.index("}  // namespace fnx", start)
    geometry = source[start:end]
    # PLE geometry has a separate Qwen4 override outside the main model branch.
    return re.sub(r"^#if FNX_Q35\n.*?^#else\n(.*?)^#endif", r"\1", geometry,
                  flags=re.MULTILINE | re.DOTALL)


def constants(source, names):
    definitions = []
    for name in names:
        value, = re.findall(rf"\b{name}\s*=\s*(\d+)\b", source)
        definitions.append(f"constexpr int {name} = {value};\n")
    return "".join(definitions)


def wrap(before, after, header):
    include = f'#include "{header}"\n' if header else ""
    return include + "namespace baseline {\n" + before + "}\nnamespace candidate {\n" + after + "}\n"


def isolated_engine(repo, revision):
    return subprocess.run(["git", "-C", repo, "cat-file", "-e", f"{revision}:engine-unified/workers.patch"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def candidate_sources(repo, revision, paths):
    if not isolated_engine(repo, revision):
        return [git(repo, "show", f"{revision}:{path}") for path in paths]
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        archive = stage / "workers.tar"
        git(repo, "archive", "--output", archive, revision, "engine", "engine-32g", "engine-inkling2/src")
        subprocess.run(["tar", "-xf", archive], cwd=stage, check=True)
        for name in ("workers.patch", "loop-controls.patch"):
            patch = subprocess.check_output(["git", "-C", repo, "show", f"{revision}:engine-unified/{name}"])
            subprocess.run(["patch", "-s", "-p1", "--batch", "--forward", "--fuzz=0"],
                           input=patch, cwd=stage, check=True)
        return [(stage / path).read_text() for path in paths]


def candidate_header(repo, revision, name):
    directory = "engine-unified/shared" if isolated_engine(repo, revision) else "shared"
    return git(repo, "show", f"{revision}:{directory}/{name}")


def staged_strata(args, revision, original_strata, paths):
    isolated = isolated_engine(args.candidate, revision)
    directory = "engine-unified" if isolated else "unified"
    patch = subprocess.check_output([
        "git", "-C", args.candidate, "show", f"{revision}:{directory}/strata-integration.patch"
    ])
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        archive = stage / "engine.tar"
        if isolated:
            git(args.candidate, "archive", "--output", archive, f"{revision}:engine-unified/vendor/strata")
        else:
            git(args.strata, "archive", "--output", archive, f"{original_strata}:engine")
        subprocess.run(["tar", "-xf", archive], cwd=stage, check=True)
        subprocess.run(["patch", "-s", "-p1", "--batch", "--forward", "--fuzz=0"],
                       input=patch, cwd=stage, check=True)
        return [(stage / path).read_text() for path in paths]

def write_bundle(args, pins, revision, snippets, snippet_name, shared, fixture, *, headers=None):
    args.bundle.mkdir(parents=True)
    for kind, snippet in snippets.items():
        variant = args.bundle / kind
        variant.mkdir()
        (variant / snippet_name).write_text(snippet)
    if revision:
        common = candidate_header(args.candidate, revision, shared)
        (args.bundle / shared).write_text(common)
    for name, data in (headers or {}).items():
        (args.bundle / name).write_text(data)
    for name in (fixture, "kernel_benchmark.cuh"):
        shutil.copyfile(HERE / name, args.bundle / name)
    manifest = {
        "source_pins": pins,
        "candidate": revision,
        "comparison": "baseline_control" if args.control else "baseline_vs_candidate",
        "prepare_command": shlex.join([sys.executable, *sys.argv]),
        "files": {
            str(path.relative_to(args.bundle)): sha256(path)
            for path in sorted(args.bundle.rglob("*")) if path.is_file()
        },
    }
    (args.bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def sign_probability(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def summarize(rows, repeat_count):
    cases = defaultdict(list)
    for name, index, baseline_us, candidate_us in csv.reader(io.StringIO(rows)):
        pair = float(baseline_us), float(candidate_us)
        samples = cases[name]
        if int(index) != len(samples) or any(not math.isfinite(v) or v <= 0 for v in pair):
            raise ValueError(f"Invalid timing sample for {name}")
        samples.append(pair)

    results = {}
    for name, samples in cases.items():
        if len(samples) != repeat_count:
            raise ValueError(f"Missing paired runs for {name}")
        ratios = [after / before for before, after in samples]
        median = statistics.median(ratios)
        wins = sum(r < 1 for r in ratios)
        losses = sum(r > 1 for r in ratios)
        probability = sign_probability(wins, losses)
        status = "inconclusive"
        if probability < 0.05:
            status = "slower" if losses > wins else "faster"
        results[name] = {
            "baseline_median_us": statistics.median(before for before, _ in samples),
            "candidate_median_us": statistics.median(after for _, after in samples),
            "median_paired_ratio": median,
            "paired_ratio_mad": statistics.median(abs(r - median) for r in ratios),
            "paired_ratio_range": [min(ratios), max(ratios)],
            "candidate_wins": wins,
            "candidate_losses": losses,
            "sign_test_p": probability,
            "status": status,
            "correctness": "bit_exact",
            "paired_samples_us": samples,
        }
    if not results:
        raise ValueError("CUDA fixture returned no samples")
    return results


def run_benchmark(args, variants):
    bundle = args.bundle.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha256(bundle / name) != digest:
            raise ValueError(f"Source bundle checksum mismatch for {name}")
    gpu_cmd = [
        "nvidia-smi", "-i", args.device,
        "--query-gpu=name,uuid,pci.bus_id,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem",
        "--format=csv,noheader,nounits",
    ]
    env = os.environ | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": args.device}
    nvcc_version = output([args.nvcc, "--version"]).strip()
    host_version = output([args.host_compiler, "--version"]).strip()
    report = {
        **manifest,
        "command": shlex.join([sys.executable, *sys.argv]),
        "device_before": output(gpu_cmd).strip(),
        "architecture": f"sm_{args.arch}",
        "nvcc_version": nvcc_version,
        "host_compiler_version": host_version,
        "repeats": args.repeats,
        "launches_per_sample": args.launches,
        "variants": {},
    }
    cache = args.build_cache.resolve() if args.build_cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        for kind in args.engine or variants:
            source, flags = variants[kind]
            command = [args.nvcc, f"-arch=sm_{args.arch}", "-ccbin", args.host_compiler,
                       "-std=c++17", *flags,
                       f"-DBENCHMARK_ARCH={10 * args.arch}", "-I", bundle / kind, "-I", bundle,
                       bundle / source]
            build = [*command, "-o", Path(folder) / kind]
            binary = build[-1]
            if cache:
                identity = json.dumps({
                    "argv": list(map(str, command)), "sources": manifest["files"],
                    "nvcc": nvcc_version, "host": host_version,
                }, sort_keys=True)
                binary = cache / f"{kind}-{hashlib.sha256(identity.encode()).hexdigest()}"
            compiled = not binary.exists()
            if compiled:
                subprocess.run(build, check=True)
                if cache:
                    os.replace(build[-1], binary)
            run = [binary, args.repeats, args.launches]
            samples = output(run, env=env)
            report["variants"][kind] = {
                "build_command": shlex.join(map(str, build)) if compiled else None,
                "compiled": compiled,
                "binary_sha256": sha256(binary),
                "fixture_command": shlex.join(map(str, run)),
                "cases": summarize(samples, args.repeats),
                "device_after": output(gpu_cmd).strip(),
            }

    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def positive_count(value):
    count = int(value)
    if not 1 <= count <= 10000:
        raise argparse.ArgumentTypeError("expected a count between 1 and 10000")
    return count


def gpu_uuid(value):
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", value):
        raise argparse.ArgumentTypeError("expected a physical GPU UUID from nvidia-smi -L")
    return value


def benchmark_cli(description, prepare_bundle, variants, *, require_megla=True):
    cli = argparse.ArgumentParser(description=description)
    commands = cli.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="stage paired sources from exact Git revisions")
    prepare.add_argument("bundle", type=Path, help="new directory for the portable source bundle")
    if require_megla:
        prepare.add_argument("--megla", type=Path, required=True, help="checkout containing the pinned inkling2 commit")
    prepare.add_argument("--strata", type=Path, required=True, help="checkout containing the pinned Strata commit")
    prepare.add_argument("--candidate", type=Path, default=HERE.parent.parent)
    prepare.add_argument("--candidate-revision", default="HEAD")
    prepare.add_argument("--control", action="store_true", help="compare the original kernel with itself")
    prepare.set_defaults(action=prepare_bundle)

    run = commands.add_parser("run", help="compile and time paired kernels on one GPU")
    run.add_argument("bundle", type=Path)
    run.add_argument("output", type=Path, help="new file for exact commands and paired timing samples")
    run.add_argument("--device", type=gpu_uuid, required=True)
    run.add_argument("--arch", type=int, default=60)
    run.add_argument("--nvcc", default="nvcc")
    run.add_argument("--host-compiler", default="g++")
    run.add_argument("--repeats", type=positive_count, default=15)
    run.add_argument("--launches", type=positive_count, default=96)
    run.add_argument("--build-cache", type=Path, help="reuse binaries built with the same sources, flags, and compiler")
    run.add_argument("--engine", choices=list(variants), action="append")
    run.set_defaults(action=lambda args: run_benchmark(args, variants))
    args = cli.parse_args()
    args.action(args)
