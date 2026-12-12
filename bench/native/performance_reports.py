"""Normalize raw benchmark JSON files for comparisons across runs."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


VERSION = 1
DEFAULT_SLIGHT_DEGRADATION_PERCENT = 2.0
SHOW_OPTIONS = ("all", "improvements", "degradations")
OUTPUT_COMPARISONS = ("require", "report", "ignore")
SIGNATURE_FIELDS = {"response_signature", "response_signatures"}
OUTPUT_FIELDS = SIGNATURE_FIELDS | {"output_matches"}
MODEL_VARIANTS = {"http", "http-batch", "layer"}
ANSI_COLORS = {"green": "32", "red": "31", "yellow": "33", "gray": "90"}


def read_json(path):
    return json.loads(Path(path).read_text())


def case_contract(context, case):
    return context | {key: case[key] for key in OUTPUT_FIELDS | {"work_counts"} if key in case}


def startup_contract(context, cases):
    contract = {**context, "response_signatures": {name: case["response_signature"] for name, case in cases.items()}}
    if all("output_matches" in case for case in cases.values()):
        contract["output_matches"] = all(case["output_matches"] for case in cases.values())
    if any("work_counts" in case for case in cases.values()):
        contract["work_counts"] = None
        if all(case.get("work_counts") is not None for case in cases.values()):
            contract["work_counts"] = {name: case["work_counts"] for name, case in cases.items()}
    return contract


def model_context(data):
    rounds = len(data.get("pairs", data.get("rounds", [])))
    planned = data.get("planned_rounds", rounds)
    coverage = {"incomplete_rounds": {"completed": rounds, "planned": planned}} if rounds < planned else {}
    if "comparison" in data:
        return data["comparison_mode"], ",".join(data["device_order"]), "layer", {
            **coverage,
            "device": data["device"], "mode": data["mode"], "model_bytes": data["model_bytes"],
            "engine_env": data["engine_env"], "source_pins": data["source_pins"],
            "original_binary": data["baseline_sha256"], "original_command": data["pairs"][0][0]["command"],
            **({"expert_cache_layout": data["expert_cache_layout"]} if "expert_cache_layout" in data else {}),
            **({"input_files": data["input_files"]} if "input_files" in data else {}),
            **({"draft_artifacts": data["draft_artifacts"]} if "draft_artifacts" in data else {}),
        }
    key = "workload_contract_sha256" if "workload_contract_sha256" in data else "plan_sha256"
    return "baseline_control" if data["control"] else "baseline_vs_candidate", data["device_order"], "http", {
        **coverage,
        "workload_contract_version": data.get("workload_contract_version", 1),
        "gpu": data["gpus"], key: data[key], "requests_sha256": data["requests_sha256"],
        "model": data["model"], "source_pins": data["source_pins"],
    }


def measurements(test, path, data):
    if data.get("diagnostic_only"):
        return
    if path.name != "report.json":
        contexts = {
            "harness": {key: value for key, value in data.get("files", data.get("sources", {})).items()
                        if key.endswith(".cu") or key in {"kernel_benchmark.cuh", "packed_rows.cpp", "packed_rows_model.hpp"}},
        }
        if "variants" in data:
            device = next(csv.reader([data["device_before"]], skipinitialspace=True))[:4]
            contexts.update(device=device, nvcc=data["nvcc_version"], compiler=data["host_compiler_version"],
                            source_pins=data["source_pins"], repeats=data["repeats"],
                            launches=data["launches_per_sample"])
            if "architecture" in data:
                contexts["architecture"] = data["architecture"]
            if "binary_workload" in data:
                contexts["binary_workload"] = data["binary_workload"]
            role = data["comparison"]
            hardware = device[1]
            variants = {kind: variant["cases"] for kind, variant in data["variants"].items()}
        else:
            contexts.update(cpu=data["cpu"], affinity=data["affinity"], compiler=data["compiler"],
                            scream_main=data["scream_main"])
            role = "baseline_control" if data["control"] else "baseline_vs_candidate"
            hardware = data["cpu"]
            variants = {"host": data["cases"]}
        for variant, cases in variants.items():
            for case, stats in cases.items():
                yield ((test, role, hardware, variant, case, "kernel_us"),
                       contexts, stats["correctness"], stats["baseline_median_us"], stats["candidate_median_us"],
                       stats["median_paired_ratio"])
        return

    role, hardware, variant, contexts = model_context(data)
    if "comparison" in data:
        stats = data.get("startup_ms", {})
        if "baseline_median_us" in stats:
            cases = data["comparison"]
            correctness = "exact" if all(case["correctness"] == "exact" for case in cases.values()) else "mismatch"
            yield ((test, role, hardware, variant, "worker", "startup_ms"), startup_contract(contexts, cases), correctness,
                   stats["baseline_median_us"] / 1000, stats["candidate_median_us"] / 1000, stats["median_paired_ratio"])
        for case, result in data["comparison"].items():
            for metric, stats in result["timings"].items():
                if "baseline_median_us" in stats:
                    yield ((test, role, hardware, variant, case, metric), case_contract(contexts, result), result["correctness"],
                           stats["baseline_median_us"] / 1000, stats["candidate_median_us"] / 1000,
                           stats["median_paired_ratio"])
        return

    if "startup_s" in data:
        stats = data["startup_s"]
        contract = startup_contract(contexts, data["cases"])
        yield ((test, role, data["device_order"], "http", "listener", "startup_s"), contract,
               data.get("startup_correctness", "exact"),
               stats["baseline_median"], stats["candidate_median"], stats["median_paired_ratio"])
    for case, result in data["cases"].items():
        contract = case_contract(contexts, result)
        timings = result["timings"] | result.get("diagnostic_timings", {})
        for metric, stats in timings.items():
            yield ((test, role, data["device_order"], "http", case, metric), contract, result["correctness"],
                   stats["baseline_median"], stats["candidate_median"], stats["median_paired_ratio"])
    for name, group in data.get("groups", {}).items():
        contract = case_contract(contexts, group)
        for metric, stats in (group.get("timings", {}) | group.get("diagnostic_timings", {})).items():
            yield ((test, role, data["device_order"], "http-batch", name, metric), contract,
                   group.get("correctness", "exact"),
                   stats["baseline_median"], stats["candidate_median"], stats["median_paired_ratio"])


def summary(directory, tests):
    groups = defaultdict(list)
    outputs = defaultdict(list)
    reports = {}
    profiles = {}
    for test in tests:
        folder = directory / test
        paths = sorted((*folder.glob("*.json"), *folder.glob("*/report.json")))
        reports[test] = [str(path.relative_to(directory)) for path in paths]
        for path in paths:
            data = read_json(path)
            report = str(path.relative_to(directory))
            if "nsight_systems" in data:
                profiles[test] = {"report": report, **data["nsight_systems"]}
                continue
            for key, contract, correctness, original, candidate, ratio in measurements(test, path, data):
                groups[key].append({
                    "report": report, "contract": contract, "correctness": correctness,
                    "baseline_median": original, "candidate_median": candidate, "paired_ratio": ratio,
                })
            if path.name == "report.json":
                role, hardware, variant, context = model_context(data)
                for name, case in data.get("comparison", data.get("cases", {})).items():
                    outputs[test, role, hardware, variant, name].append({
                        "report": report, "contract": case_contract(context, case), "correctness": case["correctness"],
                    })
    normalized = []
    for (test, role, hardware, variant, case, metric), samples in groups.items():
        normalized.append({
            "test": test, "comparison": role, "hardware": hardware, "variant": variant, "case": case, "metric": metric,
            "baseline_median": median(run["baseline_median"] for run in samples),
            "candidate_median": median(run["candidate_median"] for run in samples),
            "median_paired_ratio": median(run["paired_ratio"] for run in samples),
            "runs": samples,
        })
    fields = ("test", "comparison", "hardware", "variant", "case")
    return {"version": VERSION, "reports": reports, "measurements": normalized, "nsight_systems": profiles,
            "model_outputs": [dict(zip(fields, key), runs=runs) for key, runs in outputs.items()]}


def comparison_conditions(before, after):
    samples = before["runs"] + after["runs"]
    conditions = [{key: value for key, value in sample["contract"].items() if key not in OUTPUT_FIELDS}
                  for sample in samples]
    if before["variant"] in {"http", "http-batch"}:
        for condition in conditions:
            condition.setdefault("workload_contract_version", 1)
    work_count_fallback = None if before["variant"] in MODEL_VARIANTS else True
    return all(condition == conditions[0] and condition.get("work_counts", work_count_fallback) is not None
               and "incomplete_rounds" not in condition
               and condition.get("expert_cache_layout", {}).get("status", "matched") == "matched"
               for condition in conditions)


def output_status(before, after):
    samples = before["runs"] + after["runs"]
    signatures = [{key: sample["contract"][key] for key in SIGNATURE_FIELDS & sample["contract"].keys()}
                  for sample in samples]
    # The original HTTP signature also included work counts. New reports use an output-only digest.
    if before["variant"] in {"http", "http-batch"} and len(
            {"output_matches" in sample["contract"] for sample in samples}) > 1:
        return "unavailable"
    if any(not sample["contract"].get("output_matches", sample["correctness"] in {"bit_exact", "exact"})
           for sample in samples):
        return "different"
    if any(signature.keys() != signatures[0].keys() for signature in signatures[1:]):
        return "unavailable"
    if not signatures[0] and before["variant"] in MODEL_VARIANTS:
        return "unavailable"
    return "matched" if all(signature == signatures[0] for signature in signatures[1:]) else "different"


def result_values(row):
    if row is None:
        return None
    values = {key: row[key] for key in ("baseline_median", "candidate_median", "median_paired_ratio")}
    values["sample_reports"] = len(row["runs"])
    incomplete = [{"report": sample["report"], **sample["contract"]["incomplete_rounds"]}
                  for sample in row["runs"] if "incomplete_rounds" in sample["contract"]]
    if incomplete:
        values["incomplete_rounds"] = incomplete
    expert_cache_layouts = [{"report": sample["report"], **sample["contract"]["expert_cache_layout"]}
                            for sample in row["runs"] if "expert_cache_layout" in sample["contract"]]
    if expert_cache_layouts:
        values["expert_cache_layouts"] = expert_cache_layouts
    return values


def compare_model_outputs(previous, current):
    keys = ("test", "comparison", "hardware", "variant", "case")
    old, new = ({tuple(row[key] for key in keys): row for row in report.get("model_outputs", [])}
                for report in (previous, current))
    changes = []
    for key in sorted(old.keys() & new.keys()):
        first, second = old[key], new[key]
        state = output_status(first, second)
        if state != "matched":
            changes.append(dict(zip(keys, key), output_status=state,
                                timing_conditions_match=comparison_conditions(first, second),
                                old_reports=[run["report"] for run in first["runs"]],
                                new_reports=[run["report"] for run in second["runs"]]))
    return changes


def compare_summaries(previous, current, *, show="all", slight_margin=DEFAULT_SLIGHT_DEGRADATION_PERCENT,
                      output_comparison="require"):
    if previous.get("version") != VERSION or current.get("version") != VERSION:
        raise ValueError("Expected supported performance summary versions")
    if show not in SHOW_OPTIONS or not math.isfinite(slight_margin) or slight_margin < 0:
        raise ValueError("Use a valid comparison filter and a finite nonnegative degradation margin")
    if output_comparison not in OUTPUT_COMPARISONS:
        raise ValueError("Use a valid output comparison mode")

    keys = ("test", "comparison", "hardware", "variant", "case", "metric")
    old, new = ({tuple(row[key] for key in keys): row for row in report["measurements"]}
                for report in (previous, current))
    changes = []
    for key in sorted(old.keys() | new.keys()):
        first, second = old.get(key), new.get(key)
        entry = dict(zip(keys, key))
        entry.update(old=result_values(first), new=result_values(second), direction="unknown", indicator="gray")
        if any(values and "incomplete_rounds" in values for values in (entry["old"], entry["new"])):
            entry["status"] = "incomplete_run"
        elif first is None or second is None:
            entry.update(status="added" if first is None else "removed")
        else:
            a, b = first["median_paired_ratio"], second["median_paired_ratio"]
            entry.update(previous_ratio=a, current_ratio=b)
            if output_comparison != "ignore":
                entry["output_status"] = output_status(first, second)
            if not comparison_conditions(first, second):
                entry["status"] = "different_conditions"
            elif output_comparison == "require" and entry["output_status"] != "matched":
                entry["status"] = "different_output" if entry["output_status"] == "different" else "output_unavailable"
            else:
                entry["status"] = "comparable"
            if entry["status"] == "comparable":
                change = (b / a - 1) * 100
                degradation = -change if entry["metric"].endswith("tokens_per_s") else change
                entry["normalized_change_percent"] = change
                if math.isclose(degradation, 0, abs_tol=1e-9):
                    entry.update(direction="unchanged")
                elif degradation < 0:
                    entry.update(direction="improvement", indicator="green")
                elif degradation <= slight_margin or math.isclose(degradation, slight_margin, abs_tol=1e-9):
                    entry.update(direction="degradation", severity="slight", indicator="yellow")
                else:
                    entry.update(direction="degradation", severity="clear", indicator="red")
        changes.append(entry)
    totals = dict.fromkeys(("green", "red", "yellow", "gray"), 0)
    for entry in changes:
        totals[entry["indicator"]] += 1
    if show != "all":
        direction = {"improvements": "improvement", "degradations": "degradation"}[show]
        changes = [entry for entry in changes if entry["direction"] == direction]
    report = {"version": VERSION, "show": show, "slight_degradation_percent": slight_margin,
              "output_comparison": output_comparison, "totals": totals, "changes": changes}
    if output_comparison != "ignore" and show == "all":
        report["model_output_changes"] = compare_model_outputs(previous, current)
    return report


def comparison_lines(report, color):
    for case in report.get("model_output_changes", []):
        where = f"{case['test']} / {case['variant']} / {case['case']} / {case['comparison']}"
        yield f"output {case['output_status']:<13} {where}"
    for entry in report["changes"]:
        direction = "slight degradation" if entry.get("severity") == "slight" else entry["direction"]
        if direction == "unknown":
            direction = entry["status"].replace("_", " ")
        where = (f"{entry['test']} / {entry['hardware']} / {entry['variant']} / "
                 f"{entry['case']} / {entry['metric']} / {entry['comparison']}")
        detail = ""
        if "normalized_change_percent" in entry:
            detail = (f"  candidate {entry['old']['candidate_median']:.4g} -> {entry['new']['candidate_median']:.4g}"
                      f"  ({entry['normalized_change_percent']:+.2f}% normalized)")
        if report["output_comparison"] == "report" and entry.get("output_status") in {"different", "unavailable"}:
            detail += f"  (output {entry['output_status']})"
        line = f"{direction:<20} {where}{detail}"
        yield f"\x1b[{ANSI_COLORS[entry['indicator']]}m{line}\x1b[0m" if color else line
