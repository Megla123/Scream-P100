#!/usr/bin/env python3
"""Run the native performance comparison, select suites, or select individual tests."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import nsight_capture
from paired_cuda import HERE, gpu_uuid, sha256
from performance_reports import (DEFAULT_SLIGHT_DEGRADATION_PERCENT, OUTPUT_COMPARISONS, SHOW_OPTIONS, compare_summaries,
                                 comparison_lines, read_json, summary)


SUITES = {
    "cuda": "CUDA kernels",
    "host": "Host CPU",
    "models": "Real models",
}
KERNELS = {
    "inkling-attention": ("attention.py", True),
    "flash-attention": ("flash_attention.py", False),
    "expert-routing": ("expert_routing.py", True),
    "row-norm": ("row_norm.py", True),
    "dflash": ("dflash_kernels.py", True),
    "shortconv": ("shortconv.py", True),
    "gated-delta": ("gated_delta.py", False),
}
FLASH_MODES = {f"flash-prefill-{mode}": mode for mode in ("fixed", "adaptive", "blocking-adaptive")}
FLASH_DFLASH_TEST = "flash-prefill-dflash2"
FLASH_DFLASH_CAPPED_TEST = "flash-prefill-dflash2-capped"
QSA_BLOCK_SCORE_TEST = "flash-qsa-block-scores"


@dataclass(frozen=True)
class Job:
    name: str
    argv: tuple


def read_plan(path):
    if path is None:
        return {}, HERE
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict):
        raise ValueError("performance plan must be a JSON object")
    return plan, path.resolve().parent


def registry(plan):
    tests = dict.fromkeys(KERNELS, "cuda")
    if "flash_qsa_block_scores" in plan:
        tests[QSA_BLOCK_SCORE_TEST] = "cuda"
    tests["packed-rows"] = "host"
    tests.update(dict.fromkeys(FLASH_MODES, "models"))
    flash = plan.get("flash_prefill")
    if isinstance(flash, dict) and {"dflash_pack", "dflash_vocab"} & flash.keys():
        tests[FLASH_DFLASH_TEST] = "models"
    if isinstance(flash, dict) and "dflash_capped_expert_profile" in flash:
        tests[FLASH_DFLASH_CAPPED_TEST] = "models"
    for name in plan.get("model_serving", {}):
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
            raise ValueError(f"Invalid model test name {name!r}")
        tests[f"serve-{name}"] = "models"
    return tests


def list_tests(tests):
    for suite, title in SUITES.items():
        print(f"{title} ({suite})")
        for name, group in tests.items():
            if group == suite:
                print(f"  {name}")
        print()


def select_tests(tests, *, all_tests=False, suites=(), names=()):
    unknown = set(names) - tests.keys()
    if unknown:
        raise ValueError(f"Unknown performance tests: {', '.join(sorted(unknown))}")
    return [name for name, suite in tests.items() if all_tests or suite in suites or name in names]


def job(name, script, *args):
    return Job(name, tuple(map(str, (sys.executable, HERE / script, *args))))


def required_path(root, plan, key):
    value = plan.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"The performance plan requires {key}")
    path = root / value
    if not path.exists():
        raise FileNotFoundError(path)
    return path.resolve()


def round_count(value):
    if type(value) is not int or not 2 <= value <= 100:
        raise ValueError("round count must be an integer from 2 to 100")
    return value


def reversed_pair(index):
    return ("control", "candidate") if index % 2 else ("candidate", "control")


def control_flag(role):
    return ("--control",) if role == "control" else ()


def source_options(plan, root, *, megla=False):
    args = ["--candidate", required_path(root, plan, "candidate_repo"),
            "--candidate-revision", plan.get("candidate_revision", "HEAD")]
    if megla:
        args.extend(("--megla", required_path(root, plan, "megla_repo")))
    return args


def cuda_devices(plan):
    devices = plan.get("cuda_devices")
    if not isinstance(devices, list) or not devices:
        raise ValueError("CUDA tests require cuda_devices in the performance plan")
    seen = set()
    for device in devices:
        uuid = gpu_uuid(device["uuid"])
        if uuid in seen:
            raise ValueError(f"CUDA test device is repeated: {uuid}")
        seen.add(uuid)
        yield uuid, device.get("arch", 60)


def qsa_block_score_jobs(plan, root, destination, rounds):
    scenario = plan["flash_qsa_block_scores"]
    if not isinstance(scenario, dict):
        raise ValueError("flash_qsa_block_scores must describe the binaries and CUDA toolkit")
    baseline = required_path(root, scenario, "baseline")
    candidate = required_path(root, scenario, "candidate")
    queries = scenario.get("queries", 5)
    if type(queries) is not int or queries not in (5, 8):
        raise ValueError("flash_qsa_block_scores.queries must be 5 or 8")
    flags = ["--baseline", baseline, "--cuda-root", required_path(root, scenario, "cuda_root"),
             "--queries", queries, "--cuobjdump", scenario.get("cuobjdump", "cuobjdump"), "--host-compiler", plan.get("host_compiler", "g++"),
             "--repeats", plan.get("cuda_repeats", 31), "--launches", scenario.get("launches", 8)]
    jobs = []
    for index, (uuid, architecture) in enumerate(cuda_devices(plan)):
        for run in range(1, rounds + 1):
            for role in reversed_pair(run):
                label = f"device-{index}-{role}-{run}"
                selection = control_flag(role) or ("--candidate", candidate)
                jobs.append(job(label, "qsa_block_scores.py", destination / f"{label}.json", *flags,
                                "--device", uuid, "--arch", architecture, *selection))
    return jobs


def cuda_jobs(name, plan, root, destination, rounds):
    if name == QSA_BLOCK_SCORE_TEST:
        return qsa_block_score_jobs(plan, root, destination, rounds)
    script, needs_megla = KERNELS[name]
    roles = ("control", "candidate")
    args = [*source_options(plan, root, megla=needs_megla), "--strata", required_path(root, plan, "strata_repo")]
    cache = destination / "build-cache"
    jobs = [
        job(f"prepare-{role}", script, "prepare", destination / role, *args, *control_flag(role))
        for role in roles
    ]
    for index, (uuid, architecture) in enumerate(cuda_devices(plan)):
        flags = ["--device", uuid, "--arch", architecture, "--nvcc", plan.get("nvcc", "nvcc"),
                 "--host-compiler", plan.get("host_compiler", "g++"), "--build-cache", cache,
                 "--repeats", plan.get("cuda_repeats", 15), "--launches", plan.get("cuda_launches", 96)]
        for run in range(1, rounds + 1):
            for role in reversed_pair(run):
                label = f"device-{index}-{role}-{run}"
                jobs.append(job(label, script, "run", destination / role, destination / f"{label}.json", *flags))
    return jobs


def host_jobs(plan, root, destination, rounds):
    candidate = required_path(root, plan, "candidate_repo")
    opts = ["--candidate", candidate, "--revision", plan.get("candidate_revision", "HEAD"),
            "--compiler", plan.get("host_compiler", "g++")]
    return [
        job(f"{role}-{run}", "packed_rows.py", destination / f"{role}-{run}.json", *opts,
            *control_flag(role))
        for run in range(1, rounds + 1)
        for role in reversed_pair(run)
    ]


def model_jobs(name, plan, root, destination, rounds, *, nsys=None):
    dflash = name in (FLASH_DFLASH_TEST, FLASH_DFLASH_CAPPED_TEST)
    if name in FLASH_MODES or dflash:
        scenario = plan.get("flash_prefill")
        if not isinstance(scenario, dict):
            raise ValueError("Flash-Next model tests require flash_prefill in the performance plan")
        mode = "dflash2" if dflash else FLASH_MODES[name]
        flags = ["--baseline", required_path(root, scenario, "baseline"), "--model", required_path(root, scenario, "model"),
                 "--pack", required_path(root, scenario, "pack"), "--device-order", scenario["device_order"],
                 "--mode", mode]
        rounds = round_count(scenario.get("rounds", rounds))
        if name == FLASH_DFLASH_CAPPED_TEST:
            flags.extend(("--expert-profile", required_path(root, scenario, "dflash_capped_expert_profile")))
        elif "expert_profile" in scenario:
            flags.extend(("--expert-profile", required_path(root, scenario, "expert_profile")))
        if dflash:
            flags.extend(("--dflash-pack", required_path(root, scenario, "dflash_pack"),
                          "--dflash-vocab", required_path(root, scenario, "dflash_vocab")))
        runner = "flash_prefill.py"
        control = [*flags, "--control"]
        candidate = [*flags, "--candidate", required_path(root, scenario, "candidate")]
    else:
        scenario = name.removeprefix("serve-")
        model_plan = required_path(root, plan["model_serving"], scenario)
        runner = "model_pairs.py"
        control = [model_plan, "--control"]
        candidate = [model_plan]
    jobs = [
        job("control", runner, *control, destination / "control", "--rounds", rounds),
        job("candidate", runner, *candidate, destination / "candidate", "--rounds", rounds),
    ]
    if nsys:
        jobs.append(job("nsight", runner, *candidate, destination / "nsight", "--rounds", 2, "--nsys", nsys))
    return jobs


def run_tests(output, scheduled, plan_path):
    output.mkdir(parents=True)
    report = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "plan": str(plan_path.resolve()),
        "plan_sha256": sha256(plan_path),
        "tests": {},
    }
    report_path = output / "run.json"

    def save():
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(report_path)

    any_failed = False
    for name, jobs in scheduled.items():
        folder = output / name
        folder.mkdir()
        records = report["tests"][name] = []
        for item in jobs:
            log_name = item.name + ".log"
            entry = {"name": item.name, "argv": item.argv, "log": str((folder / log_name).relative_to(output)),
                     "status": "running"}
            records.append(entry)
            save()
            print(f"{name} / {item.name}", flush=True)
            try:
                with (folder / log_name).open("x") as log:
                    code = subprocess.run(item.argv, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
                entry.update(status="finished" if code == 0 else "failed", returncode=code)
                any_failed |= code != 0
            except OSError as error:
                entry.update(status="error", error=str(error))
                any_failed = True
            except KeyboardInterrupt:
                entry["status"] = "interrupted"
                raise
            finally:
                save()
            # A CUDA source-preparation failure affects its dependent fixture runs only.
            if item.name.startswith("prepare-") and entry["status"] != "finished":
                break
        summary_path = output / "summary.json"
        temporary = summary_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary(output, report["tests"]), indent=2) + "\n")
        temporary.replace(summary_path)
    return int(any_failed)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    selection = cli.add_mutually_exclusive_group(required=True)
    selection.add_argument("--compare", type=Path, nargs=2, metavar=("PREVIOUS", "CURRENT"),
                           help="compare two summary.json files in the terminal and write JSON")
    selection.add_argument("--list", action="store_true", help="show test names grouped by suite")
    selection.add_argument("--all", action="store_true", help="run every registered test with the supplied plan")
    selection.add_argument("--suite", choices=SUITES, action="append", help="select one or more test suites")
    selection.add_argument("--test", action="append", help="select one or more named tests")
    cli.add_argument("--plan", type=Path, help="JSON file with the source checkouts, devices, and model scenarios")
    cli.add_argument("--results", type=Path, help="new directory for the run reports")
    cli.add_argument("--show", choices=SHOW_OPTIONS, default="all", help="comparison results to show (default all)")
    cli.add_argument("--output-comparison", choices=OUTPUT_COMPARISONS, default="require",
                     help="require matching output, report changes without gating timing, or ignore changes (default require)")
    cli.add_argument("--slight-degradation-percent", type=float, default=DEFAULT_SLIGHT_DEGRADATION_PERCENT,
                     help="maximum normalized slowdown shown in yellow (default %(default)s%%)")
    cli.add_argument("--comparison-output", type=Path, help="path for the comparison JSON file")
    cli.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="terminal comparison color")
    cli.add_argument("--nsys", help="run an additional Nsight Systems replay for selected model tests")
    args = cli.parse_args(argv)
    try:
        if args.compare:
            report = compare_summaries(*(read_json(path) for path in args.compare), show=args.show,
                                       slight_margin=args.slight_degradation_percent, output_comparison=args.output_comparison)
            report["previous_summary"], report["current_summary"] = (str(path.resolve()) for path in args.compare)
            suffix = "" if args.output_comparison == "require" else f"-{args.output_comparison}"
            path = args.comparison_output or args.compare[1].with_name(f"comparison-{args.show}{suffix}.json")
            with path.open("x") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
            color = args.color == "always" or (args.color == "auto" and sys.stdout.isatty() and "NO_COLOR" not in os.environ)
            for line in comparison_lines(report, color):
                print(line)
            print(f"{len(report['changes'])} comparison rows written to {path}")
            return 0
        plan, root = read_plan(args.plan)
        tests = registry(plan)
        if args.list:
            list_tests(tests)
            return 0
        if args.plan is None or args.results is None:
            cli.error("running tests requires --plan and --results")
        rounds = round_count(plan.get("rounds", 3))
        selected = select_tests(tests, all_tests=args.all, suites=args.suite or (), names=args.test or ())
        if args.nsys:
            nsight_capture.version(args.nsys)
            if not any(tests[name] == "models" for name in selected):
                cli.error("--nsys requires at least one model test")
        output = args.results.resolve()
        schedule = {}
        for name in selected:
            destination = output / name
            if tests[name] == "cuda":
                schedule[name] = cuda_jobs(name, plan, root, destination, rounds)
            elif tests[name] == "host":
                schedule[name] = host_jobs(plan, root, destination, rounds)
            else:
                schedule[name] = model_jobs(name, plan, root, destination, rounds, nsys=args.nsys)
        return run_tests(output, schedule, args.plan)
    except (OSError, ValueError, TypeError, KeyError, argparse.ArgumentTypeError, subprocess.CalledProcessError) as error:
        cli.exit(2, f"performance: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
