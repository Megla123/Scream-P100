#!/usr/bin/env python3
"""Compare standalone Strata and the unified Flash-Next layer-split worker."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shlex
import subprocess
import sys
import time

import nsight_capture
from paired_cuda import HERE, output, sha256, summarize


PROMPT_A = (9707, 11, 1917, 718, 8354, 304)
PROMPT_B = (871, 451, 8134, 1121, 3765)
WORKLOADS = (
    ("cold_short", PROMPT_A, 4),
    ("warm_short", PROMPT_A, 4),
    ("cold_multichunk", PROMPT_B * 14 + PROMPT_A, 0),
    ("warm_multichunk", PROMPT_B * 14 + PROMPT_A + PROMPT_B, 64),
)
ADAPTIVE_WORKLOADS = (
    ("adaptive_seed", PROMPT_A, 0, 32),
    ("adaptive_prefill", PROMPT_B * 64 + PROMPT_A, 0, 3),
)
DFLASH_PROMPT = (9707, 11, 1917, 718, 8354, 304, 2322, 1512) * 64
FLASH_TURN_TOKEN = 248045
DFLASH_WORKLOADS = (
    ("cold", DFLASH_PROMPT, 0),
    ("warm", DFLASH_PROMPT, 384),
    ("continuation", DFLASH_PROMPT + (FLASH_TURN_TOKEN, 871, 451, 8134), 384),
)


def prefill_options(mode):
    if mode == "fixed":
        return ("--prefill", "32", "--adapt-every", "0", "--adapt-swaps", "0")
    if mode == "blocking-adaptive":
        return ("--prefill", "auto", "--adapt-async", "0")
    return ("--prefill", "auto")


def worker_environment(mode, device_order, environ):
    env = {name: value for name, value in environ.items() if not name.startswith(("FNX_", "STRATA_", "SCREAM_", "SP100_"))}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=device_order)
    if mode == "blocking-adaptive":
        # Pascal enables both switches unless the caller specifies values.
        env.update(STRATA_ADAPT_NOWAIT="0", STRATA_ADAPT_LAG="1")
    return env


def tokens_argument(tokens):
    return ",".join(map(str, tokens))


def file_snapshot(path):
    resolved = path.resolve(strict=True)
    info = resolved.stat()
    return {"path": str(resolved), "bytes": info.st_size, "device": info.st_dev, "inode": info.st_ino,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def strata_module(binary):
    if binary is None:
        return None
    record = binary.resolve().with_name("scream-native.path")
    if not record.is_file():
        return None
    location = record.read_text().partition("\n")[0]
    if not location:
        raise ValueError(f"The native module directory is empty in {record}")
    module = record.parent / location / "strata.so"
    return {"record": file_snapshot(record), "module": {**file_snapshot(module), "sha256": sha256(module)}}


def input_files(model, pack, profile):
    shard = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", model.name)
    weights = [model]
    if shard:
        count = int(shard[3])
        weights = [model.with_name(f"{shard[1]}-{part:05d}-of-{count:05d}.gguf") for part in range(1, count + 1)]
    pack_files = sorted(path for path in pack.rglob("*") if path.is_file()) if pack.is_dir() else [pack]
    result = {"weights": [file_snapshot(path) for path in weights],
              "pack": {str(path.relative_to(pack)): file_snapshot(path) for path in pack_files}}
    if profile:
        result["expert_profile"] = {**file_snapshot(profile), "sha256": sha256(profile)}
    return result


class Worker:
    def __init__(self, process, timeout):
        self.process = process
        self.timeout = timeout
        self.pending = bytearray()
        self.reader = selectors.DefaultSelector()
        self.reader.register(process.stdout, selectors.EVENT_READ)

    def send(self, *commands):
        self.process.stdin.write(("\n".join(commands) + "\n").encode())
        self.process.stdin.flush()

    def messages(self):
        end = time.perf_counter() + self.timeout
        while True:
            index = self.pending.find(b"\n")
            if index >= 0:
                line = self.pending[:index].decode(errors="replace").strip()
                del self.pending[:index + 1]
                if line.startswith("ERR"):
                    raise RuntimeError(line)
                if line:
                    yield line.split()
                continue
            remaining = end - time.perf_counter()
            if remaining <= 0 or not self.reader.select(remaining):
                raise TimeoutError("native worker did not finish the request")
            data = os.read(self.process.stdout.fileno(), 8192)
            if not data:
                raise RuntimeError("native worker closed stdout")
            self.pending.extend(data)

    def close(self):
        self.reader.close()


@contextmanager
def launch(argv, environment, stderr, timeout):
    with stderr.open("xb") as log, subprocess.Popen(
        argv, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
    ) as process:
        worker = Worker(process, timeout)
        try:
            yield worker
            worker.send("QUIT")
            if process.wait(timeout=20):
                raise RuntimeError(f"native worker failed on shutdown, see {stderr}")
        finally:
            worker.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def finished_within_budget(count, reason, budget):
    return (reason == "length" and count == budget or
            reason == "stop" and 0 <= count <= budget)


def generation(worker, tokens, keep, *, budget=3):
    started = time.perf_counter()
    first = None
    generated = []
    worker.send(f"GEN {budget} temperature=0 keep={keep} {tokens_argument(tokens)}")
    for fields in worker.messages():
        if fields[0] == "T":
            if first is None:
                first = time.perf_counter() - started
            generated.append(int(fields[1]))
        elif fields[0] == "DONE":
            if (len(fields) < 9 or int(fields[1]) != len(generated)
                    or not finished_within_budget(len(generated), fields[5], budget)
                    or int(fields[2]) != len(tokens) or not 0 <= int(fields[8]) <= len(tokens)):
                raise RuntimeError(f"unexpected generation completion {fields}")
            telemetry = {}
            for field in fields[9:]:
                key, _, value = field.partition("=")
                if key in ("chunk", "experts_streamed"):
                    telemetry["prefill_chunk" if key == "chunk" else key] = int(value)
            if (not 0 <= telemetry.get("prefill_chunk", 0) <= len(tokens)
                    or telemetry.get("experts_streamed", 0) < 0):
                raise RuntimeError(f"invalid prefill telemetry {fields}")
            return {
                "tokens": generated, "finish": fields[5], "prompt_tokens": int(fields[2]),
                "prefill_ms": float(fields[3]), "decode_ms": float(fields[4]),
                "elapsed_ms": 1000 * (time.perf_counter() - started),
                "first_token_ms": 1000 * first if first is not None else None,
                "drafts_accepted": int(fields[6]), "drafts_offered": int(fields[7]),
                "reused": int(fields[8]), "record": fields, **telemetry,
            }


def batch(worker, prompts=(PROMPT_A, PROMPT_B), budget=3):
    started = time.perf_counter()
    admissions, completions, tokens, window_tokens = {}, {}, defaultdict(list), defaultdict(int)
    first_token = None
    prompt_done = None

    def finish(slot, reason, record, accepted, offered):
        admission = admissions[slot]["record"]
        accepted += int(admission[6])
        offered += int(admission[7])
        completions[slot] = {
            "tokens": tokens[slot], "finish": reason, "record": record, "window_tokens": window_tokens[slot],
            "prompt_tokens": int(admission[2]), "reused": int(admission[8]),
            "prefill_ms": float(admission[3]),
            "drafts_accepted": accepted, "drafts_offered": offered,
            "elapsed_ms": 1000 * (time.perf_counter() - started),
        }

    worker.send(*(f"BGEN {slot} {budget} temperature=0 {tokens_argument(prompt)}" for slot, prompt in enumerate(prompts)))
    for fields in worker.messages():
        tag = fields[0]
        if tag == "T":
            if first_token is not None:
                raise RuntimeError("more than one unassigned batch admission token")
            first_token = int(fields[1])
        elif tag == "DONE":
            if len(fields) < 9 or prompt_done is not None or int(fields[1]) != (first_token is not None):
                raise RuntimeError(f"unexpected batch prompt completion {fields}")
            prompt_done = fields
        elif tag == "BADM":
            if len(fields) != 3:
                raise RuntimeError(f"unexpected batch admission {fields}")
            slot = int(fields[1])
            if (not 0 <= slot < len(prompts) or slot in admissions or fields[2] not in ("0", "1")
                    or prompt_done is None or int(prompt_done[2]) != len(prompts[slot])
                    or not 0 <= int(prompt_done[8]) <= len(prompts[slot])
                    or not 0 <= int(prompt_done[6]) <= int(prompt_done[7])):
                raise RuntimeError(f"unexpected batch admission {fields}")
            admissions[slot] = {"record": prompt_done, "elapsed_ms": 1000 * (time.perf_counter() - started)}
            if first_token is not None:
                tokens[slot].append(first_token)
                first_token = None
            reason = prompt_done[5]
            if fields[2] == "0" and finished_within_budget(len(tokens[slot]), reason, budget):
                finish(slot, reason, prompt_done, 0, 0)
            elif fields[2] != "1" or not (reason == "admit" or reason == "length" and len(tokens[slot]) == 1):
                raise RuntimeError(f"unexpected batch admission {fields} after {prompt_done}")
            prompt_done = None
        elif tag == "BT":
            slot = int(fields[1])
            if slot not in admissions or slot in completions:
                raise RuntimeError(f"token outside active batch slot {fields}")
            tokens[slot].append(int(fields[2]))
            window_tokens[slot] += 1
        elif tag == "BDONE":
            if len(fields) < 5:
                raise RuntimeError(f"unexpected batch completion {fields}")
            slot = int(fields[1])
            if (slot not in admissions or slot in completions or int(fields[2]) != len(tokens[slot])
                    or not finished_within_budget(len(tokens[slot]), fields[3], budget)):
                raise RuntimeError(f"unexpected batch completion {fields}")
            trailer = fields[5:]
            if len(trailer) == 3 and all(field.isdecimal() for field in trailer):
                # The 32 GB worker reports accepted, offered, and rounds positionally.
                accepted, offered, _ = map(int, trailer)
            else:
                extras = dict(field.split("=", 1) for field in trailer)
                offered, accepted = map(int, extras.get("drafts", "0:0").split(":"))
            if not 0 <= accepted <= offered:
                raise RuntimeError(f"invalid draft counts in batch completion {fields}")
            finish(slot, fields[3], fields, accepted, offered)
        if len(completions) == len(prompts):
            if first_token is not None or prompt_done is not None:
                raise RuntimeError(f"inconsistent batch state {fields}")
            return {
                "admission_ms": {slot: admission["elapsed_ms"] for slot, admission in admissions.items()},
                "slots": completions,
                "elapsed_ms": 1000 * (time.perf_counter() - started),
            }


def expert_cache_slots(log_path):
    log = log_path.read_text(errors="replace")
    primary = re.search(r"^strata generate: expert cache (\d+) slots,", log, re.MULTILINE)
    secondary = re.search(r"^strata generate: layer split: CUDA1 runs layers \d+-\d+, expert cache (\d+) slots ",
                          log, re.MULTILINE)
    return [int(primary[1]), int(secondary[1])] if primary and secondary else None


def cache_layout(runs):
    slots = [arm["expert_cache_slots"] for pair in runs for arm in pair]
    if None in slots:
        return {"status": "unavailable"}
    if any(layout != slots[0] for layout in slots[1:]):
        return {"status": "different"}
    return {"status": "matched", "slots": slots[0]}


def capture(argv, env, prefix, timeout, *, mode="fixed", continuation_prefix=None, trace_dflash2=False):
    dflash = mode == "dflash2"
    started = time.perf_counter()
    log_path = prefix.with_suffix(".stderr")
    if continuation_prefix is not None:
        env = {**env, "STRATA_DUMP_FIRST_LOGITS": str(prefix) + "-logits"}
    if trace_dflash2:
        trace_path = prefix.with_suffix(".spec-trace").resolve()
        env = {**env, "STRATA_SPEC_TRACE": str(trace_path)}
    with launch(argv, env, log_path, timeout) as worker:
        for fields in worker.messages():
            if fields[0] == "READY":
                startup_ms = 1000 * (time.perf_counter() - started)
                break
        workloads = DFLASH_WORKLOADS if dflash else WORKLOADS
        run = {
            "command": shlex.join(argv),
            "startup_ms": startup_ms,
            "cases": {name: generation(worker, prompt, keep, budget=64 if dflash else 3)
                      for name, prompt, keep in workloads
                      if continuation_prefix is None or name != "continuation"},
        }
        if continuation_prefix is not None:
            name, prompt, keep = DFLASH_WORKLOADS[-1]
            run["cases"][name] = generation(worker, prompt + continuation_prefix, keep, budget=1)
        if dflash:
            run["draft_active"] = any(case["drafts_offered"] for case in run["cases"].values())
        else:
            if mode in ("adaptive", "blocking-adaptive"):
                for name, prompt, keep, budget in ADAPTIVE_WORKLOADS:
                    run["cases"][name] = generation(worker, prompt, keep, budget=budget)
            run["batch"] = batch(worker)
    if trace_dflash2:
        if not trace_path.is_file() or trace_path.stat().st_size == 0:
            raise RuntimeError(f"The worker did not produce a DFlash 2 trace at {trace_path}")
        run["speculative_trace"] = trace_path.name
    run["expert_cache_slots"] = expert_cache_slots(log_path)
    return run


def outputs(record):
    serial = {
        name: {key: result[key] for key in ("tokens", "finish")}
        for name, result in record["cases"].items()
    }
    if "batch" in record:
        serial["batch"] = {str(slot): (value["tokens"], value["finish"]) for slot, value in record["batch"]["slots"].items()}
    return serial


def work_counts(record, case):
    if case == "batch":
        return {str(slot): {"completion_tokens": len(row["tokens"]), **{key: row[key] for key in
                            ("prompt_tokens", "reused", "drafts_accepted", "drafts_offered", "window_tokens")}}
                for slot, row in record["batch"]["slots"].items()}
    row = record["cases"][case]
    return {"completion_tokens": len(row["tokens"]), **{key: row[key] for key in
            ("prompt_tokens", "reused", "drafts_accepted", "drafts_offered", "prefill_chunk", "experts_streamed")
            if key in row}}


def timing_samples(metric, samples):
    if any(value is None or value <= 0 for pair in samples for value in pair):
        return {"paired_samples_ms": samples, "status": "unavailable"}
    # summarize expects microseconds.
    rows = "".join(f"{metric},{index},{1000 * before},{1000 * after}\n"
                   for index, (before, after) in enumerate(samples))
    result = summarize(rows, len(samples))[metric]
    del result["correctness"]
    return result


def compare(runs, *, control=False):
    baseline, candidate = zip(*runs)
    captures = (*baseline, *candidate)
    baseline_runs = captures if control else baseline
    b_res = [outputs(run) for run in baseline_runs]
    c_res = [outputs(run) for run in candidate]
    comparisons = {}
    for case in b_res[0]:
        active = all("draft_active" not in run or (run["draft_active"] and run["cases"][case]["drafts_offered"] > 0)
                     for run in captures)
        prefill_observed = case != "adaptive_prefill" or all(
            run["cases"][case].get("prefill_chunk", 0) > 0 for run in captures)
        batch_observed = case != "batch" or all(
            slot["window_tokens"] > 0 for run in captures for slot in run["batch"]["slots"].values())
        reference = b_res[0][case]
        counts = work_counts(baseline[0], case)
        same_baseline_work = all(work_counts(run, case) == counts for run in baseline_runs)
        same_candidate_work = all(work_counts(run, case) == counts for run in candidate)
        same_baseline_output = all(value[case] == reference for value in b_res)
        same_candidate_output = all(value[case] == reference for value in c_res)
        if not same_baseline_output:
            output_correctness = "variable_baseline"
        else:
            output_correctness = "exact" if same_candidate_output else "mismatch"
        if not active:
            correctness = "draft_inactive"
        elif not prefill_observed:
            correctness = "prefill_unobserved"
        elif not batch_observed:
            correctness = "batch_unobserved"
        elif not (same_baseline_work and same_baseline_output):
            correctness = "variable_baseline"
        elif same_candidate_work and same_candidate_output:
            correctness = "exact"
        else:
            correctness = "mismatch"
        fields = ("elapsed_ms",) if case == "batch" else ("prefill_ms", "decode_ms", "elapsed_ms", "first_token_ms")
        reports = {}
        for field in fields:
            samples = [
                (original["batch"][field], updated["batch"][field]) if case == "batch"
                else (original["cases"][case][field], updated["cases"][case][field])
                for original, updated in runs
            ]
            reports[field] = timing_samples(field, samples)
        output = hashlib.sha256(json.dumps(reference, sort_keys=True).encode("utf-8")).hexdigest()
        comparisons[case] = {"correctness": correctness, "timings": reports,
                             "output_correctness": output_correctness,
                             "work_counts": counts if active and prefill_observed and batch_observed
                             and same_baseline_work and same_candidate_work else None,
                             "response_signature": output, "output_matches": same_baseline_output and same_candidate_output}
    return comparisons


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, required=True)
    comparison = cli.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--candidate", type=Path)
    comparison.add_argument("--control", action="store_true", help="run the standalone worker on both sides")
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--expert-profile", type=Path)
    cli.add_argument("--device-order", required=True, help="comma-separated physical GPU UUIDs in engine device order")
    cli.add_argument("--rounds", type=int, default=5)
    cli.add_argument("--timeout", type=int, default=480)
    cli.add_argument("--mode", choices=("fixed", "adaptive", "blocking-adaptive", "dflash2"), required=True)
    cli.add_argument("--trace-fixed-prefill", action="store_true",
                     help="record checkpoint and split-verifier phase logs for both fixed-prefill arms")
    cli.add_argument("--trace-dflash2", action="store_true",
                     help="record each arm's draft proposals and committed tokens for diagnostic comparison")
    cli.add_argument("--dflash-pack", type=Path)
    cli.add_argument("--dflash-vocab", type=Path)
    continuation = cli.add_mutually_exclusive_group()
    continuation.add_argument("--diagnostic-continuation-prefix", nargs=2, type=int, metavar="TOKEN",
                              help="append two token IDs and record one greedy continuation token and first logits")
    continuation.add_argument("--diagnostic-continuation-token", action="append", type=int, metavar="TOKEN",
                              help="append one token to the continuation prefix, repeat in prompt order")
    cli.add_argument("results", type=Path, help="new directory for report and worker logs")
    cli.add_argument("--nsys", help="Pascal-compatible Nsight Systems CLI for a diagnostic replay")
    args = cli.parse_args()
    profiler_version = nsight_capture.version(args.nsys) if args.nsys else None
    if args.trace_fixed_prefill and args.mode != "fixed":
        cli.error("--trace-fixed-prefill requires --mode fixed")
    dflash = args.mode == "dflash2"
    if dflash and not (args.dflash_pack and args.dflash_vocab) or not dflash and (args.dflash_pack or args.dflash_vocab):
        cli.error("supply --dflash-pack and --dflash-vocab together in dflash2 mode only")
    if dflash and not (args.dflash_pack.is_file() and args.dflash_vocab.is_file()):
        cli.error("DFlash 2 weights and vocabulary must be existing files")
    continuation_prefix = args.diagnostic_continuation_prefix or args.diagnostic_continuation_token
    if args.trace_dflash2 and (not dflash or continuation_prefix is not None):
        cli.error("--trace-dflash2 requires an unmodified DFlash 2 continuation workload")
    if continuation_prefix is not None:
        if not dflash or any(not 0 <= token < 2**31 for token in continuation_prefix):
            cli.error("the continuation diagnostic requires DFlash 2 and nonnegative 32-bit token IDs")
        continuation_prefix = tuple(continuation_prefix)
    devices = args.device_order.split(",")
    if len(devices) != 2 or len(set(devices)) != 2 or not all(device.startswith("GPU-") for device in devices):
        cli.error("specify two distinct GPU UUIDs")
    if args.rounds < 2 or args.timeout <= 0:
        cli.error("use two or more rounds and a positive timeout")
    for path in (args.baseline, args.candidate or args.baseline, args.model, args.pack):
        if not path.exists():
            cli.error(f"missing {path}")
    pins = json.loads((HERE / "source-pins.json").read_text())
    args.results.mkdir(parents=True)
    data = {
        "command": shlex.join([sys.executable, *sys.argv]), "source_pins": pins, "mode": args.mode,
        "baseline_sha256": sha256(args.baseline), "candidate_sha256": sha256(args.candidate or args.baseline),
        "comparison_mode": "baseline_control" if args.control else "baseline_vs_candidate",
        "device_order": devices, "planned_rounds": args.rounds, "pairs": [],
        "model_bytes": args.model.stat().st_size,
        "input_files": input_files(args.model, args.pack, args.expert_profile),
        "device": output(["nvidia-smi", "-i", args.device_order,
                          "--query-gpu=name,uuid,pci.bus_id,driver_version,memory.total", "--format=csv"]).strip(),
    }
    if args.nsys:
        data["diagnostic_only"] = True
        data["nsight_systems"] = {"version": profiler_version, "rounds": []}
    if continuation_prefix is not None:
        data["diagnostic_continuation_prefix"] = continuation_prefix
        data["diagnostic_only"] = True
    candidate_module = strata_module(args.candidate)
    if candidate_module is not None:
        data["candidate_module"] = candidate_module
    env = worker_environment(args.mode, args.device_order, os.environ)
    if args.trace_fixed_prefill:
        env.update(STRATA_TRACE="1", STRATA_SPLIT_TIMING="1")
        data["diagnostic_only"] = True
    if args.trace_dflash2:
        data["diagnostic_only"] = True
        data["trace_dflash2"] = True
    data["engine_env"] = {name: value for name, value in env.items() if name.startswith(("STRATA_", "CUDA_"))}
    options = [
        "--serve", "--native", str(args.model.resolve()), "--pack", str(args.pack.resolve()),
        "--max-context", "4096", *prefill_options(args.mode), "--spec", "4",
        "--layer-split", "24", "--split-device", "1", "--expert-cache", "auto",
        "--resident-budget-gib", "6", "--vram-reserve-mib", "1400",
        "--batch", "2", "--batch-groups", "2", "--prompt-cache", "2", "--prompt-cache-every", "4",
        "--conversation-cache-mib", "512", "--lookup-max-t", "4",
    ]
    if args.expert_profile:
        options.extend(("--expert-profile", str(args.expert_profile.resolve())))
    draft_sources = {}
    if dflash:
        draft_sources = {"weights": args.dflash_pack, "vocabulary": args.dflash_vocab}
        data["draft_inputs"] = {name: file_snapshot(path) for name, path in draft_sources.items()}
        data["draft_artifacts"] = {name: sha256(path) for name, path in draft_sources.items()}
        options = [
            "--serve", "--native", str(args.model.resolve()), "--pack", str(args.pack.resolve()),
            "--max-context", "4096", "--prefill", "64", "--spec", "6", "--draft", "dflash2",
            "--draft-model", str(args.dflash_pack.resolve()), "--mtp-draft-vocab", str(args.dflash_vocab.resolve()),
            "--draft-fallback", "none", "--draft-conf", "0.35", "--layer-split", "24", "--split-device", "1",
            "--expert-cache", "2300", "--resident-budget-gib", "5", "--vram-reserve-mib", "1400",
            "--adapt-every", "0", "--adapt-swaps", "0", "--no-prefill-borrow", "--pcie-frac", "0",
            "--prompt-cache", "4", "--prompt-cache-every", "128", "--conversation-cache-mib", "256",
            "--prompt-cache-root", "16", "--turn-token", str(FLASH_TURN_TOKEN),
            "--suffix-draft", "0", "--lookup-chain", "0", "--lookup-max-t", "0",
        ]
        if args.expert_profile:
            options.extend(("--expert-profile", str(args.expert_profile.resolve())))
    standalone = [str(args.baseline.resolve()), *options]
    argv = {"baseline": standalone, "candidate": standalone if args.control else [
        str(args.candidate.resolve()), "--backend", "strata", *options,
    ]}
    result = args.results / "report.json"
    temporary = result.with_suffix(".tmp")
    for index in range(args.rounds):
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        round_results, profiles = {}, {}
        for role in order:
            print(f"Round {index + 1}: {role}", flush=True)
            prefix = args.results / f"{index + 1}-{role}"
            command = nsight_capture.command(args.nsys, prefix, argv[role]) if args.nsys else argv[role]
            round_results[role] = capture(command, env, prefix, args.timeout, mode=args.mode,
                                          continuation_prefix=continuation_prefix, trace_dflash2=args.trace_dflash2)
            if args.nsys:
                profiles[role] = nsight_capture.collect(args.nsys, prefix)
        if args.nsys:
            data["nsight_systems"]["rounds"].append({"round": index + 1, "arms": profiles})
        if input_files(args.model, args.pack, args.expert_profile) != data["input_files"]:
            raise RuntimeError("Flash-Next model, pack, or expert profile changed during the comparison")
        if draft_sources and {name: file_snapshot(path) for name, path in draft_sources.items()} != data["draft_inputs"]:
            raise RuntimeError("DFlash 2 weights or vocabulary changed during the comparison")
        if strata_module(args.candidate) != candidate_module:
            raise RuntimeError("The candidate's native Strata module changed during the comparison")
        data["pairs"].append([round_results["baseline"], round_results["candidate"]])
        data["expert_cache_layout"] = cache_layout(data["pairs"])
        if continuation_prefix is None:
            data["comparison"] = compare(data["pairs"], control=args.control)
        data["startup_ms"] = timing_samples("startup_ms", [(a["startup_ms"], b["startup_ms"]) for a, b in data["pairs"]])
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(result)
    if continuation_prefix is not None:
        return
    if any(case["correctness"] == "draft_inactive" for case in data["comparison"].values()):
        print("The DFlash 2 worker did not offer any drafts for at least one compared request", file=sys.stderr)
    if any(case["correctness"] == "prefill_unobserved" for case in data["comparison"].values()):
        print("The adaptive prefill request did not report a batched prompt read in every replay", file=sys.stderr)
    if any(case["correctness"] == "batch_unobserved" for case in data["comparison"].values()):
        print("The batch workload did not decode through both slots in every replay", file=sys.stderr)
    cache_matches = data["expert_cache_layout"]["status"] == "matched"
    if not cache_matches:
        print(f"Flash-Next GPU expert cache layout is {data['expert_cache_layout']['status']}. See the per-arm slot counts.",
              file=sys.stderr)
    if not cache_matches or any(case["correctness"] != "exact" for case in data["comparison"].values()):
        sys.exit(2)


if __name__ == "__main__":
    main()
