#!/usr/bin/env python3
"""Run one model workload against original and unified OpenAI-compatible listeners."""
import argparse
from contextlib import contextmanager, redirect_stdout
import http.client
import ipaddress
import json
import math
import os
import re
from pathlib import Path
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import nsight_capture
from paired_cuda import HERE, output, sha256, summarize

sys.path.insert(0, str(HERE.parent))
import parity
from nvidia_vram import descendants, process_table


def origin(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or not parsed.hostname or not ipaddress.ip_address(parsed.hostname).is_loopback
            or parsed.username is not None or parsed.query or parsed.fragment or parsed.path not in ("", "/")
            or not parsed.port):
        raise ValueError("use an HTTP loopback origin with an explicit port")
    return parsed.hostname, parsed.port


def assert_unbound(host, port):
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as client:
        client.settimeout(1)
        if client.connect_ex((host, port)) == 0:
            raise RuntimeError(f"benchmark port {port} is occupied")


def ready(host, port, model, authorization):
    connection = http.client.HTTPConnection(host, port, timeout=2)
    try:
        connection.request("GET", "/v1/models", headers=authorization)
        with connection.getresponse() as response:
            if response.status != 200:
                return False
            return any(record["id"] == model for record in json.load(response)["data"])
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


def stop_listener(process, timeout, *, profiler=False):
    # Keep handles for workers that launched their own sessions. PID handles
    # continue to identify those workers after they are reparented.
    handles = {}
    try:
        snapshot = process_table()
        roots = {process.pid: snapshot[process.pid][1]} if process.pid in snapshot else {}
        for pid in descendants(snapshot, roots) - {process.pid}:
            try:
                handles[pid] = os.pidfd_open(pid)
            except ProcessLookupError:
                pass
        current = process_table()
        verified = {pid for pid in handles if pid in current and current[pid][1] == snapshot[pid][1]}
        if profiler:
            # Stop the target first so the profiler can drain and export the capture.
            for pid in verified:
                try:
                    signal.pidfd_send_signal(handles[pid], signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        forced = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            forced = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        for pid, fd in handles.items():
            if pid not in verified or select.select([fd], [], [], 0)[0]:
                continue
            try:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                if not select.select([fd], [], [], 3)[0]:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    forced = True
            except ProcessLookupError:
                pass
        if forced:
            raise RuntimeError("benchmark listener required forced shutdown")
    finally:
        for fd in handles.values():
            os.close(fd)


ENGINE_ENV_PREFIXES = (
    "INK2_", "IK2_", "INK_", "FNX_", "SFNX_", "STRATA_", "SCREAM_", "SP100_",
    "HY4_", "HY4S_", "GGML_", "CUDA_", "CUBLAS_", "GPU_", "HIP_", "HSA_", "ROCR_",
    "ROCM_", "OMP_", "OPENBLAS_", "MKL_", "LD_", "ONEAPI_", "UR_",
    "MMVQ_", "NVFP4_", "PLE_", "Q4E_", "Q4KQ_", "QSA_", "QA_", "DEBUG_HIP_",
)


def worker_environment(spec, devices):
    return os.environ | spec.get("env", {}) | {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": devices,
    }


def environment_fingerprint(spec, devices):
    effective = worker_environment(spec, devices)
    return parity.digest({name: value for name, value in effective.items()
                          if name in ("PATH", "TMPDIR", "VOLTA_FOREVER") or name.startswith(ENGINE_ENV_PREFIXES)})


@contextmanager
def listener(spec, devices, host, port, model, authorization, log, timeout, stop_timeout, *, nsys=None):
    assert_unbound(host, port)
    env = worker_environment(spec, devices)
    argv = spec["argv"]
    if nsys:
        argv = nsight_capture.command(nsys, log.with_suffix(""), argv)
    with log.open("xb") as stream:
        started = time.perf_counter()
        process = subprocess.Popen(argv, cwd=spec.get("cwd"), env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"benchmark listener exited early, see {log}")
                if ready(host, port, model, authorization):
                    yield process.pid, time.perf_counter() - started
                    return
                if time.perf_counter() - started >= timeout:
                    raise TimeoutError(f"benchmark listener did not become ready, see {log}")
                time.sleep(0.25)
        finally:
            stop_listener(process, stop_timeout, profiler=bool(nsys))
            assert_unbound(host, port)


def paired_timing(name, samples):
    rows = "".join(f"{name},{i},{a},{b}\n" for i, (a, b) in enumerate(samples))
    report = summarize(rows, len(samples))[name]
    report["baseline_median"] = report.pop("baseline_median_us")
    report["candidate_median"] = report.pop("candidate_median_us")
    report["paired_samples"] = report.pop("paired_samples_us")
    del report["correctness"]
    if name.endswith("tokens_per_s"):
        report["candidate_wins"], report["candidate_losses"] = report["candidate_losses"], report["candidate_wins"]
        if report["status"] != "inconclusive":
            report["status"] = "faster" if report["status"] == "slower" else "slower"
    return report


def comparison(runs, *, require_active_drafts=False):
    results = {}
    old_rows = [{case["name"]: case for case in original["cases"]} for original, _ in runs]
    new_rows = [{case["name"]: case for case in candidate["cases"]} for _, candidate in runs]
    draft_fields = ("drafts_offered", "drafts_accepted")
    inactive_arms = set()
    if require_active_drafts:
        for round_number, pair in enumerate(runs, 1):
            for side, capture in zip(("baseline", "candidate"), pair, strict=True):
                if not any(parity.valid_count(row.get("drafts_offered")) and row["drafts_offered"] > 0
                           for row in capture["cases"]):
                    inactive_arms.add((round_number, side))
    metrics = [key for key in (*parity.METRICS, *parity.TOOL_METRICS) if key.endswith(("_ms", "_s"))]
    for name, reference in old_rows[0].items():
        samples = [rows[name] for rows in (*old_rows, *new_rows)]
        count_fields = parity.count_fields(samples)
        if require_active_drafts:
            count_fields = tuple(dict.fromkeys((*count_fields, *draft_fields)))
        fields = ("output_sha256", "finish", *count_fields)
        signature = tuple(reference.get(key) for key in fields)

        def matches(row):
            return tuple(row.get(key) for key in fields) == signature

        old_stable = all(matches(cases[name]) for cases in old_rows)
        missing = [key for key in count_fields if not all(parity.valid_count(row.get(key)) for row in samples)]
        invalid_drafts = require_active_drafts and not missing and any(
            row["drafts_accepted"] > row["drafts_offered"] for row in samples)
        output = reference.get("output_sha256")
        same_output = all(row.get("output_sha256") == output for row in samples)
        counts = {key: reference.get(key) for key in count_fields}
        same_work = not (missing or inactive_arms or invalid_drafts) and all(
            all(row.get(key) == value for key, value in counts.items()) for row in samples)
        timings = {}
        if same_work:
            for key in metrics:
                samples = [(a[name].get(key), b[name].get(key)) for a, b in zip(old_rows, new_rows)]
                if not all(value is not None and math.isfinite(value) and value > 0 for pair in samples for value in pair):
                    continue
                timings[key] = paired_timing(key, samples)
        matching_rounds, round_results = [], []
        for number, (original, candidate) in enumerate(zip(old_rows, new_rows, strict=True), 1):
            before, after = original[name], candidate[name]
            differences = {key: [before.get(key), after.get(key)] for key in fields
                           if before.get(key) != after.get(key)}
            pair_missing = [key for key in count_fields if not all(
                parity.valid_count(row.get(key)) for row in (before, after))]
            pair_invalid = require_active_drafts and not pair_missing and any(
                row["drafts_accepted"] > row["drafts_offered"] for row in (before, after))
            if pair_missing:
                pair_status = "missing_work_counts"
            elif pair_invalid or any((number, side) in inactive_arms for side in ("baseline", "candidate")):
                pair_status = "unverified_work"
            elif not all(row.get(key) for row in (before, after) for key in ("output_sha256", "finish")):
                pair_status = "unverified_work"
            else:
                pair_status = "mismatch" if differences else "exact"
            if pair_status == "exact":
                matching_rounds.append(number)
            round_results.append({
                "round": number, "correctness": pair_status,
                "differences": differences, "missing_work_counts": pair_missing,
                "timings": {metric: [before.get(metric), after.get(metric)] for metric in metrics
                            if before.get(metric) is not None or after.get(metric) is not None},
            })
        round_statuses = {row["correctness"] for row in round_results}
        status = next((value for value in ("mismatch", "missing_work_counts", "unverified_work")
                       if value in round_statuses), "exact" if old_stable else "variable_baseline")
        results[name] = {"correctness": status, "matching_rounds": matching_rounds,
                         "baseline_stable": old_stable, "round_results": round_results,
                         "timings": timings if status == "exact" else {},
                         "work_counts": counts if same_work else None,
                         "response_signature": output, "output_matches": same_output}
        if missing:
            results[name]["missing_work_counts"] = missing
        if inactive_arms:
            results[name]["inactive_draft_arms"] = sorted(inactive_arms)
        if invalid_drafts:
            results[name]["invalid_draft_counts"] = True
        if status != "exact" and timings:
            results[name]["diagnostic_timings"] = timings
        if status != "exact":
            for role, samples in (("baseline", old_rows), ("candidate", new_rows)):
                differences = []
                for index, sample in enumerate(samples, start=1):
                    if change := parity.reply_differences(reference, sample[name]):
                        differences.append({"round": index, "fields": change})
                if differences:
                    results[name].setdefault("response_differences", {})[role] = differences
    return results


def group_comparison(runs, cases):
    first = runs[0][0]
    concurrency = first.get("concurrency", 1)
    groups = {}
    for index, group in enumerate(parity.capture_groups(first, concurrency)):
        start = index * concurrency
        end = start + group["request_count"]
        members = [cases[row["name"]] for row in first["cases"][start:end]]
        if not all(member["work_counts"] is not None for member in members):
            continue
        count = sum(member["work_counts"]["completion_tokens"] for member in members)
        elapsed = [(old["groups"][index]["elapsed_s"], new["groups"][index]["elapsed_s"]) for old, new in runs]
        timings = {"elapsed_s": paired_timing("elapsed_s", elapsed)}
        if count > 0:
            key = "completion_tokens_per_s"
            timings[key] = paired_timing(key, [(count / old, count / new) for old, new in elapsed])
        exact = all(member["correctness"] == "exact" for member in members)
        groups[f"batch-{index + 1}"] = {"response_signatures": [member["response_signature"] for member in members],
                                        "work_counts": [member["work_counts"] for member in members],
                                        "output_matches": all(member["output_matches"] for member in members),
                                        "correctness": "exact" if exact else "mismatch",
                                        "timings" if exact else "diagnostic_timings": timings}
    return groups


def workload_contract(plan, control, baseline_artifacts=None):
    """Fingerprint effective launch settings independently of the candidate executable path."""
    settings = {key: value for key, value in plan.items()
                if key not in {"requests", "token_file", "candidate", "source_pins", "recipe",
                               "require_active_drafts"}}
    settings["authorization"] = plan.get("token_file") is not None
    devices = plan.get("devices")
    settings["effective_engine_environment"] = {
        side: environment_fingerprint(plan[side], devices)
        for side in (("baseline",) if control else ("baseline", "candidate"))
    }
    settings["configuration_files"] = {"baseline": configuration_files(plan["baseline"])}
    if baseline_artifacts is not None:
        settings["baseline_artifacts"] = baseline_artifacts
    if not control:
        candidate = plan["candidate"]
        settings["candidate"] = {key: value for key, value in candidate.items() if key != "artifacts"}
        settings["candidate"]["argv"] = candidate["argv"][1:]
        settings["configuration_files"]["candidate"] = configuration_files(candidate)
    return parity.digest(settings)


def configuration_files(spec):
    cwd = Path(spec.get("cwd") or ".")
    digests = {}
    for argument in spec["argv"][1:]:
        _, separator, value = argument.partition("=")
        name = value if argument.startswith("--") and separator else argument
        path = cwd / name
        if path.suffix == ".json" and path.is_file():
            digests[name] = sha256(path)
    return digests


def config_argument_index(argv):
    if "--config" not in argv:
        return None
    if argv.count("--config") != 1 or argv[-1] == "--config":
        raise ValueError("--config requires one run file")
    return argv.index("--config") + 1


def worker_argument_index(spec):
    argv = spec["argv"]
    index = spec.get("worker_argv_index")
    if index is not None and (type(index) is not int or not 0 < index < len(argv) or not argv[index]):
        raise ValueError("worker_argv_index must identify an argument after the launcher executable")
    if "--config" in argv or "--engine" not in argv:
        return index
    if argv.count("--engine") != 1 or argv[-1] == "--engine":
        raise ValueError("--engine requires one worker path")
    named_index = argv.index("--engine") + 1
    value = argv[named_index]
    cwd = Path(spec.get("cwd") or ".")
    if "/" not in value and not (cwd / value).is_file():
        return index  # Adapter engine-family names do not select executable files.
    if index is not None and index != named_index:
        raise ValueError("worker_argv_index disagrees with the --engine worker path")
    return named_index


def worker_only_settings(spec, devices):
    """Compare a shared adapter with a worker path supplied explicitly."""
    cwd = Path(spec.get("cwd") or ".").resolve()
    argv = list(spec["argv"])
    config = None
    index = config_argument_index(argv)
    if index is not None:
        config = parity.read_json(cwd / argv[index])
        if not isinstance(config.get("exe"), str) or not config["exe"]:
            raise ValueError("--worker-only requires a worker exe in each run file")
        config = {key: value for key, value in config.items() if key not in ("exe", "log")}
        argv[index] = "<run file>"
    else:
        index = worker_argument_index(spec)
        if index is None:
            raise ValueError("--worker-only requires --config, --engine or worker_argv_index in each launch")
        argv[index] = "<worker>"
    return cwd, argv, config, worker_environment(spec, devices)


def unified_worker_artifacts(worker, args=()):
    """Resolve the worker module the Unified alias will actually load."""
    modules = {
        "ink2_v1": "ink2_v1", "ink2_1c": "ink2_v1-one-card",
        "strata-inkling": "strata-inkling", "strata-split-2": "strata-split",
        "scream-strata-layer": "strata", "q4e": "q4e",
    }
    executable = worker.resolve()
    record = executable.parent / "scream-native.path"
    module = modules.get(worker.name)
    dispatchers = {"scream-p100", "scream-alias-strata", "scream-alias-strata-split"}
    if module is None and executable.name in dispatchers and len(args) >= 2 and args[0] == "--backend":
        module = args[1] if args[1] in modules.values() and args[1] != "ink2_v1-one-card" else None
        args = args[2:]
    if module is None or (executable.name not in dispatchers and not record.is_file()):
        return []
    directory = record.read_text().partition("\n")[0]
    if not directory:
        raise ValueError(f"Empty native module directory in {record}")
    if module == "ink2_v1" and ("--inkling-cards=1" in args or
                              any(left == "--inkling-cards" and right == "1" for left, right in zip(args, args[1:]))):
        module = "ink2_v1-one-card"
    return [executable, record, executable.parent / directory / (module + ".so")]


def launch_artifacts(spec):
    cwd = Path(spec.get("cwd") or ".").resolve()
    name = spec["argv"][0]
    if "/" in name:
        executable = cwd / name
    else:
        search = spec.get("env", {}).get("PATH", os.environ.get("PATH", os.defpath))
        found = shutil.which(name, path=os.pathsep.join(str(cwd / part) for part in search.split(os.pathsep)))
        if found is None:
            raise FileNotFoundError(f"benchmark executable {name!r} is unavailable")
        executable = Path(found)
    extras = spec.get("artifacts", [])
    if not isinstance(extras, list) or not all(isinstance(path, str) and path for path in extras):
        raise ValueError("benchmark artifacts must be a list of file paths")
    files = {executable, *(cwd / extra for extra in extras)}
    argv = spec["argv"]
    config_index = config_argument_index(argv)
    if config_index is not None:
        config_path = cwd / argv[config_index]
        cfg = parity.read_json(config_path)
        if cfg.get("exe"):
            files.add(config_path)
            worker = cwd / (cfg.get("cwd") or ".") / cfg["exe"]
            files.add(worker)
            files.update(unified_worker_artifacts(worker, cfg.get("args", [])))
    index = worker_argument_index(spec)
    if index is not None:
        worker = cwd / argv[index]
        files.add(worker)
        worker_args = argv[index + 1:] if "worker_argv_index" in spec else ()
        files.update(unified_worker_artifacts(worker, worker_args))
    files.update(unified_worker_artifacts(executable, argv[1:]))
    files = {path.resolve(strict=True) for path in files}
    return {str(path): sha256(path) for path in sorted(files)}


def launch_manifests(specs, control):
    baseline = launch_artifacts(specs["baseline"])
    candidate = baseline if control else launch_artifacts(specs["candidate"])
    return {"baseline": baseline, "candidate": candidate}


RECIPE_NUMERIC_OVERRIDES = {
    "context", "port", "num_passes", "engine_options.concurrent_requests",
    "engine_options.inkling_cards", "env.q4e_slot_ctx", "env.fnx_draft_min_p",
    "sampling.temperature", "sampling.top_p", "sampling.top_k", "sampling.min_p",
    "sampling.repetition_penalty", "sampling.frequency_penalty", "sampling.presence_penalty",
    "sampling.penalty_last_n", "sampling.seed",
}


def recipe_numeric_override(source, name):
    key = name.lower()
    if source == "environment":
        if key.startswith(("sp100_", "scream_")):
            key = key.split("_", 1)[1].replace("__", ".")
        elif key in {"q4e_slot_ctx", "fnx_draft_min_p"}:
            key = f"env.{key}"
        else:
            return False
    return key in RECIPE_NUMERIC_OVERRIDES


def recipe_metadata(plan):
    recipe = plan.get("recipe")
    if recipe is None:
        return None
    if (not isinstance(recipe, dict) or set(recipe) - {"profile", "sha256", "overrides"}
            or "profile" not in recipe
            or (recipe["profile"] is not None and
                (not isinstance(recipe["profile"], str) or not recipe["profile"].strip()))):
        raise ValueError("recipe must identify the profile and may include sha256 and override names")
    digest = recipe.get("sha256")
    if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("recipe sha256 must be a lowercase SHA-256 digest")
    overrides = recipe.get("overrides", [])
    if not isinstance(overrides, list) or any(
            not isinstance(entry, dict) or not {"source", "name"} <= entry.keys()
            or entry.keys() - {"source", "name", "value"}
            or ("value" in entry and (type(entry["value"]) not in (int, float, bool)
                                      or (type(entry["value"]) is float and not math.isfinite(entry["value"]))))
            or entry["source"] not in ("command line", "environment")
            or not isinstance(entry["name"], str) or not entry["name"].strip()
            for entry in overrides):
        raise ValueError("recipe overrides must list command-line or environment setting names")
    if any("value" in entry and not recipe_numeric_override(entry["source"], entry["name"])
           for entry in overrides):
        raise ValueError("recipe override values are allowed only for non-sensitive numeric settings")
    return recipe


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path, help="JSON plan with original and unified standalone launch commands")
    cli.add_argument("results", type=Path, help="new directory for reports and worker logs")
    cli.add_argument("--rounds", type=int, default=7)
    cli.add_argument("--control", action="store_true", help="run the original listener on both sides")
    cli.add_argument("--worker-only", action="store_true", help="require matching adapter settings except worker and log paths")
    cli.add_argument("--single-pair-diagnostic", action="store_true", help="capture one correctness pair without performance qualification")
    cli.add_argument("--nsys", help="Pascal-compatible Nsight Systems CLI for a diagnostic replay")
    args = cli.parse_args(argv)
    profiler_version = nsight_capture.version(args.nsys) if args.nsys else None
    if args.rounds < 1:
        cli.error("use at least one round")
    if args.rounds == 1 and not args.single_pair_diagnostic:
        cli.error("use at least two rounds, or explicitly request a single-pair diagnostic")
    if args.rounds != 1 and args.single_pair_diagnostic:
        cli.error("--single-pair-diagnostic requires --rounds 1")
    plan = parity.read_json(args.plan)
    try:
        recipe = recipe_metadata(plan)
    except ValueError as error:
        cli.error(str(error))
    source_pins = plan.get("source_pins")
    if source_pins is None:
        source_pins = parity.read_json(HERE / "source-pins.json")
    elif not isinstance(source_pins, dict) or not all(isinstance(value, str) for value in source_pins.values()):
        cli.error("source_pins must map source names to revision strings")
    plan_worker_only = plan.get("worker_only", False)
    if not isinstance(plan_worker_only, bool):
        cli.error("worker_only in the model plan must be a boolean")
    worker_only = args.worker_only or plan_worker_only
    require_active_drafts = plan.get("require_active_drafts", False)
    if type(require_active_drafts) is not bool:
        cli.error("require_active_drafts in the model plan must be a boolean")
    url, model, devices = (plan[name] for name in ("url", "model", "devices"))
    host, port = origin(url)
    specs = {"baseline": plan["baseline"], "candidate": plan["baseline"] if args.control else plan["candidate"]}
    if worker_only and not args.control:
        if worker_only_settings(specs["baseline"], devices) != worker_only_settings(specs["candidate"], devices):
            cli.error("--worker-only launch settings differ between baseline and candidate")
    artifacts = launch_manifests(specs, args.control)
    requests = args.plan.parent / plan["requests"]
    requests_digest = sha256(requests)
    request_signatures = [(name, parity.digest(body)) for name, body in parity.request_sequence(requests)]
    if sha256(requests) != requests_digest:
        cli.error("the workload requests changed while preparing the benchmark")
    token_file = plan.get("token_file")
    if token_file is not None:
        token_file = args.plan.parent / token_file
    authorization = {"Authorization": "Bearer " + token_file.read_text().strip()} if token_file else {}
    gpu_info = output(["nvidia-smi", "-i", devices, "--query-gpu=name,uuid,pci.bus_id,driver_version,memory.total", "--format=csv"])
    args.results.mkdir(parents=True)
    report = {
        "command": shlex.join([sys.executable, *sys.argv]), "plan_sha256": sha256(args.plan),
        "workload_contract_version": 2,
        "require_active_drafts": require_active_drafts,
        "workload_contract_sha256": workload_contract(plan, args.control, artifacts["baseline"]),
        "baseline_workload_contract_sha256": workload_contract(plan, True, artifacts["baseline"]),
        "requests_sha256": requests_digest, "source_pins": source_pins,
        "control": args.control, "worker_only": worker_only, "model": model, "device_order": devices, "gpus": gpu_info.strip(),
        "commands": {side: shlex.join(spec["argv"]) for side, spec in specs.items()},
        "artifacts_sha256": artifacts,
        "planned_rounds": args.rounds, "diagnostic_only": args.single_pair_diagnostic or bool(args.nsys), "rounds": [],
    }
    if args.nsys:
        report["nsight_systems"] = {"version": profiler_version, "rounds": []}
    if recipe is not None:
        report["recipe"] = recipe
    capture_opts = {
        "url": url, "model": model, "requests": requests, "token_file": token_file,
        "timeout": plan.get("request_timeout_s", 600), "concurrency": plan.get("concurrency", 1),
        "lookup": plan.get("lookup"), "vram_interval": plan.get("vram_interval_s", 1.0),
        "include_output": True, "include_timing_anchors": True, "admission": plan.get("admission", "simultaneous"),
    }
    runs = []
    profile_options = {"nsys": args.nsys} if args.nsys else {}
    for index in range(1, args.rounds + 1):
        order = ("baseline", "candidate") if index % 2 else ("candidate", "baseline")
        files, startup, profiles = {}, {}, {}
        for side in order:
            print(f"Round {index} {side}", flush=True)
            label = f"{index}-{side}"
            prefix = args.results / label
            with listener(specs[side], devices, host, port, model, authorization, prefix.with_suffix(".log"),
                          plan.get("ready_timeout_s", 480), plan.get("shutdown_timeout_s", 360), **profile_options) as (pid, elapsed):
                files[side] = prefix.with_suffix(".json")
                startup[side] = elapsed
                parity.capture(SimpleNamespace(**capture_opts, label=label, out=files[side], worker_pid=[pid]))
            if args.nsys:
                profiles[side] = nsight_capture.collect(args.nsys, prefix)
        if args.nsys:
            report["nsight_systems"]["rounds"].append({"round": index, "arms": profiles})
        observed = launch_manifests(specs, args.control)
        for side in specs:
            if observed[side] != artifacts[side]:
                raise RuntimeError(f"The {side} launch artifacts changed during round {index}")
        if (workload_contract(plan, args.control, observed["baseline"]) != report["workload_contract_sha256"]
                or sha256(requests) != report["requests_sha256"]):
            raise RuntimeError(f"The workload inputs changed during round {index}")
        captures = {side: parity.read_json(files[side]) for side in ("baseline", "candidate")}
        for side, capture in captures.items():
            captured = [(row["name"], row["request_sha256"]) for row in capture["cases"]]
            if captured != request_signatures:
                raise RuntimeError(f"The {side} requests differ from the benchmark plan in round {index}")
        with (args.results / f"{index}-compare.txt").open("x") as log, redirect_stdout(log):
            parity.compare(files["baseline"], files["candidate"])
        runs.append((captures["baseline"], captures["candidate"]))
        report["rounds"].append({"launch_order": order, "startup_s": startup,
                                  "captures": {side: path.name for side, path in files.items()}})
        report["cases"] = comparison(runs, require_active_drafts=require_active_drafts)
        report["groups"] = group_comparison(runs, report["cases"])
        exact = all(case["correctness"] == "exact" for case in report["cases"].values())
        if exact or all(case["work_counts"] is not None for case in report["cases"].values()):
            samples = [(row["startup_s"]["baseline"], row["startup_s"]["candidate"]) for row in report["rounds"]]
            report["startup_s"] = paired_timing("startup_s", samples)
            report["startup_correctness"] = "exact" if exact else "mismatch"
        else:
            report.pop("startup_s", None)
            report.pop("startup_correctness", None)
        temp = args.results / "report.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(args.results / "report.json")
    return 0 if all(case["correctness"] == "exact" for case in report["cases"].values()) else 2


if __name__ == "__main__":
    sys.exit(main())
