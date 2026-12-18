from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from performance_reports import compare_summaries, read_json, summary
from run_performance import Job, cuda_jobs, list_tests, main, model_jobs, registry, run_tests, select_tests


class PerformanceRunnerTest(unittest.TestCase):
    def test_registry_groups_and_explicit_selection(self):
        tests = registry({"model_serving": {"inkling-mini": "plan.json"}})
        self.assertEqual(select_tests(tests, suites=["host"]), ["packed-rows"])
        self.assertEqual(select_tests(tests, names=["shortconv", "serve-inkling-mini"]), ["shortconv", "serve-inkling-mini"])
        self.assertEqual(select_tests(tests, all_tests=True), list(tests))
        with self.assertRaisesRegex(ValueError, "Unknown performance tests"):
            select_tests(tests, names=["absent"])
        display = io.StringIO()
        with redirect_stdout(display):
            list_tests(tests)
        self.assertIn("Host CPU (host)\n  packed-rows", display.getvalue())
        self.assertIn("\nReal models (models)\n", display.getvalue())
        self.assertTrue(display.getvalue().endswith("  serve-inkling-mini\n\n"))

    def test_cuda_plan_runs_control_and_candidate_in_alternating_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {
                "candidate_repo": ".", "megla_repo": ".", "strata_repo": ".", "candidate_revision": "abc123",
                "cuda_devices": [{"uuid": "GPU-00000000-0000-0000-0000-000000000001", "arch": 60}],
            }
            jobs = cuda_jobs("shortconv", plan, root, root / "results", 2)
        self.assertEqual([entry.name for entry in jobs], [
            "prepare-control", "prepare-candidate", "device-0-control-1", "device-0-candidate-1",
            "device-0-candidate-2", "device-0-control-2",
        ])
        self.assertIn("--control", jobs[0].argv)
        self.assertIn("abc123", jobs[1].argv)
        self.assertIn("--build-cache", jobs[2].argv)

    def test_qsa_block_scores_uses_the_declared_artifacts_on_both_arms(self):
        name = "flash-qsa-block-scores"
        self.assertNotIn(name, registry({}))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline, candidate = root / "standalone", root / "strata.so"
            baseline.touch()
            candidate.touch()
            plan = {
                "cuda_devices": [{"uuid": "GPU-00000000-0000-0000-0000-000000000001", "arch": 60}],
                "flash_qsa_block_scores": {
                    "baseline": baseline.name, "candidate": candidate.name, "cuda_root": ".", "queries": 8,
                },
            }
            self.assertEqual(registry(plan)[name], "cuda")
            jobs = cuda_jobs(name, plan, root, root / "results", 2)
        self.assertEqual([entry.name for entry in jobs], [
            "device-0-control-1", "device-0-candidate-1", "device-0-candidate-2", "device-0-control-2",
        ])
        for indexed, item in enumerate(jobs):
            self.assertEqual(item.argv[item.argv.index("--baseline") + 1], str(baseline))
            self.assertEqual(item.argv[item.argv.index("--arch") + 1], "60")
            self.assertEqual(item.argv[item.argv.index("--queries") + 1], "8")
            if indexed in (0, 3):
                self.assertIn("--control", item.argv)
            else:
                self.assertEqual(item.argv[item.argv.index("--candidate") + 1], str(candidate))

    def test_dflash_layer_case_is_registered_when_its_artifacts_are_declared(self):
        name = "flash-prefill-dflash2"
        self.assertNotIn(name, registry({}))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {"flash_prefill": {key: "." for key in
                                     ("baseline", "candidate", "model", "pack", "dflash_pack", "dflash_vocab")}}
            plan["flash_prefill"]["device_order"] = "GPU-0,GPU-1"
            self.assertEqual(registry(plan)[name], "models")
            control, candidate = model_jobs(name, plan, root, root / "results", 2)
        self.assertIn("--control", control.argv)
        self.assertIn("--candidate", candidate.argv)
        for pair in (control.argv, candidate.argv):
            self.assertEqual(pair[pair.index("--mode") + 1], "dflash2")
            self.assertIn("--dflash-pack", pair)
            self.assertIn("--dflash-vocab", pair)

    def test_capped_dflash_pair_uses_the_separate_profile_in_both_arms(self):
        ordinary = "flash-prefill-dflash2"
        capped = "flash-prefill-dflash2-capped"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scenario = dict.fromkeys(("baseline", "candidate", "model", "pack", "dflash_pack", "dflash_vocab"), ".")
            scenario.update(device_order="GPU-0,GPU-1", expert_profile="original-profile.bin")
            plan = {"flash_prefill": scenario}
            self.assertNotIn(capped, registry(plan))
            for profile in ("original-profile.bin", "capped-profile.bin"):
                (root / profile).touch()
            scenario["dflash_capped_expert_profile"] = "capped-profile.bin"
            tests = registry(plan)
            self.assertIn(capped, select_tests(tests, suites=["models"]))
            self.assertIn(capped, select_tests(tests, all_tests=True))
            self.assertEqual(select_tests(tests, names=[capped]), [capped])
            profiles = {ordinary: scenario["expert_profile"], capped: scenario["dflash_capped_expert_profile"]}
            for name, profile in profiles.items():
                for entry in model_jobs(name, plan, root, root / "results" / name, 2):
                    self.assertEqual(entry.argv[entry.argv.index("--mode") + 1], "dflash2")
                    self.assertEqual(entry.argv[entry.argv.index("--expert-profile") + 1], str(root / profile))
                    self.assertEqual(entry.argv.count("--expert-profile"), 1)

    def test_failure_records_status_and_other_tests_continue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / "plan.json"
            spec.write_text("{}")
            tests = {
                "bad": [Job("prepare-control", (sys.executable, "-c", "raise SystemExit(3)")),
                        Job("unneeded", (sys.executable, "-c", "print('skipped fixture')"))],
                "good": [Job("fixture", (sys.executable, "-c", "print('done')"))],
            }
            report = root / "results"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run_tests(report, tests, spec), 1)
            data = read_json(report / "run.json")
            self.assertEqual(data["tests"]["bad"][0]["returncode"], 3)
            self.assertEqual(len(data["tests"]["bad"]), 1)
            self.assertEqual(data["tests"]["good"][0]["status"], "finished")
            self.assertEqual(read_json(report / "summary.json")["reports"], {"bad": [], "good": []})

    def test_summaries_match_on_known_workload_and_detect_changed_compiler(self):
        def create(root, compiler, ratio):
            folder = root / "packed-rows"
            folder.mkdir(parents=True)
            data = {
                "cpu": "Fixture", "compiler": compiler, "affinity": [0], "scream_main": "0000", "control": False,
                "cases": {"q8_0/1-rows": {"correctness": "bit_exact", "baseline_median_us": 100,
                                         "candidate_median_us": 100 * ratio, "median_paired_ratio": ratio}},
            }
            (folder / "single.json").write_text(json.dumps(data))
            return summary(root, ["packed-rows"])

        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = create(root / "old", "g++ 13", 1.1)
            new = create(root / "new", "g++ 13", 1.0)
            changed = create(root / "changed", "g++ 14", 1.0)
        comparable, = compare_summaries(old, new)["changes"]
        self.assertEqual(comparable["status"], "comparable")
        self.assertAlmostEqual(comparable["normalized_change_percent"], (1 / 1.1 - 1) * 100)
        incompatible, = compare_summaries(old, changed)["changes"]
        self.assertEqual(incompatible["status"], "different_conditions")
        self.assertNotIn("normalized_change_percent", incompatible)

    def test_cuda_summaries_require_matching_architecture(self):
        def create(root, architecture):
            folder = root / "shortconv"
            folder.mkdir(parents=True)
            data = {
                "device_before": "GPU-fixture, Fixture, 8.6, 555.00",
                "nvcc_version": "fixture", "host_compiler_version": "fixture",
                "source_pins": {}, "repeats": 4, "launches_per_sample": 10,
                "comparison": "baseline_vs_candidate",
                "variants": {"strata": {"cases": {"short": {
                    "correctness": "bit_exact", "baseline_median_us": 10,
                    "candidate_median_us": 11, "median_paired_ratio": 1.1,
                }}}},
            }
            if architecture:
                data["architecture"] = architecture
            (folder / "single.json").write_text(json.dumps(data))
            return summary(root, ["shortconv"])

        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = create(root / "original", "sm_80")
            same = create(root / "same", "sm_80")
            changed = create(root / "changed", "sm_86")
            legacy = create(root / "legacy", None)
        self.assertEqual(compare_summaries(original, same)["changes"][0]["status"], "comparable")
        for other in (changed, legacy):
            self.assertEqual(compare_summaries(original, other)["changes"][0]["status"], "different_conditions")

    def test_comparison_colors_filters_and_json_use_the_same_indicators(self):
        def case(name, metric, candidate):
            return {
                "test": "perf", "comparison": "baseline_vs_candidate", "hardware": "fixture", "variant": "model",
                "case": name, "metric": metric, "baseline_median": 100, "candidate_median": candidate,
                "median_paired_ratio": candidate / 100, "runs": [{"contract": {}, "correctness": "exact"}],
            }

        old = {"version": 1, "measurements": [
            case("rate", "decode_tokens_per_s", 100), case("small", "kernel_us", 100), case("large", "kernel_us", 100),
        ]}
        new = {"version": 1, "measurements": [
            case("rate", "decode_tokens_per_s", 104), case("small", "kernel_us", 102), case("large", "kernel_us", 105),
        ]}
        report = compare_summaries(old, new)
        self.assertEqual(report["show"], "all")
        self.assertEqual({entry["case"]: entry["indicator"] for entry in report["changes"]},
                         {"rate": "green", "small": "yellow", "large": "red"})
        improvement, = compare_summaries(old, new, show="improvements")["changes"]
        self.assertEqual(improvement["new"]["candidate_median"], 104)
        self.assertEqual(improvement["old"]["candidate_median"], 100)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "previous.json", root / "current.json"
            first.write_text(json.dumps(old))
            second.write_text(json.dumps(new))
            terminal = io.StringIO()
            with redirect_stdout(terminal):
                self.assertEqual(main(["--compare", str(first), str(second), "--show", "degradations", "--color", "always",
                                       "--slight-degradation-percent", "5"]), 0)
            emitted = read_json(root / "comparison-degradations.json")
            self.assertEqual([entry["indicator"] for entry in emitted["changes"]], ["yellow", "yellow"])
            self.assertIn("\x1b[33m", terminal.getvalue())
            self.assertNotIn("\x1b[32m", terminal.getvalue())

    def test_model_reports_compare_startup_and_request_across_candidate_builds(self):
        def collect(root, plan_hash, signature, **report_fields):
            folder = root / "serve-model" / "attempt"
            folder.mkdir(parents=True)
            timing = {"baseline_median": 2, "candidate_median": 1, "median_paired_ratio": .5}
            (folder / "report.json").write_text(json.dumps({
                **report_fields, "gpus": "fixture GPU", "device_order": "fixture UUID", "model": "fixture", "control": False,
                "source_pins": {}, "plan_sha256": plan_hash, "workload_contract_sha256": "same inputs",
                "requests_sha256": "requests", "startup_s": timing,
                "cases": {"prompt": {"correctness": "exact", "response_signature": signature,
                                     "work_counts": {"prompt_tokens": 8, "completion_tokens": 3, "cache_read_tokens": 2},
                                     "timings": {"elapsed_s": timing}}},
            }))
            return summary(root, ["serve-model"])

        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = collect(root / "old", "old executable path", "same output")
            new = collect(root / "new", "new executable path", "same output")
            different = collect(root / "different", "new executable path", "different output")
            v2 = collect(root / "v2", "new executable path", "same output", workload_contract_version=2)
        self.assertTrue(all(row["status"] == "different_conditions"
                            for row in compare_summaries(old, v2)["changes"]))
        # Previously saved HTTP summaries did not serialize the version.
        for measurement in old["measurements"]:
            for run in measurement["runs"]:
                run["contract"].pop("workload_contract_version")
        comparable = compare_summaries(old, new)["changes"]
        self.assertEqual({row["metric"] for row in comparable}, {"startup_s", "elapsed_s"})
        self.assertTrue(all(row["status"] == "comparable" for row in comparable))
        required = compare_summaries(old, different)
        self.assertTrue(all(row["status"] == "different_output" and row["indicator"] == "gray"
                            for row in required["changes"]))
        self.assertEqual(required["model_output_changes"][0]["output_status"], "different")

    def test_layer_worker_startup_is_reported_but_partial_runs_are_incomplete(self):
        def collect(root, completed, slots):
            folder = root / "flash-prefill-dflash2" / "candidate"
            folder.mkdir(parents=True)
            timings = {"baseline_median_us": 2000, "candidate_median_us": 2500, "median_paired_ratio": 1.25}
            original = {"command": "standalone"}
            (folder / "report.json").write_text(json.dumps({
                "device": "fixture GPU", "device_order": ["one", "two"], "mode": "dflash2", "source_pins": {},
                "comparison_mode": "baseline_vs_candidate", "model_bytes": 8, "engine_env": {}, "baseline_sha256": "original",
                "planned_rounds": 2, "pairs": [[original, {"command": "unified"}]] * completed, "startup_ms": timings,
                "expert_cache_layout": {"status": "matched", "slots": slots} if slots else {"status": "different"},
                "comparison": {"warm": {"correctness": "exact", "response_signature": "same", "output_matches": True,
                                        "work_counts": {"reused": 4}, "timings": {"elapsed_ms": timings}}},
            }))
            return summary(root, ["flash-prefill-dflash2"])

        with TemporaryDirectory() as directory:
            root = Path(directory)
            complete = collect(root / "complete", 2, [2300, 2019])
            partial = collect(root / "partial", 1, [2300, 2019])
            different = collect(root / "different", 2, None)
        startup = next(row for row in complete["measurements"] if row["metric"] == "startup_ms")
        self.assertEqual(startup["baseline_median"], 2)
        self.assertEqual(startup["candidate_median"], 2.5)
        for first in (complete, partial):
            for row in compare_summaries(first, partial, output_comparison="ignore")["changes"]:
                self.assertEqual(row["status"], "incomplete_run")
                self.assertEqual(row["new"]["incomplete_rounds"][0]["completed"], 1)
                self.assertEqual(row["indicator"], "gray")
        for mode in ("require", "report", "ignore"):
            self.assertTrue(all(row["status"] == "comparable" for row in
                                compare_summaries(complete, complete, output_comparison=mode)["changes"]))
            for old in (complete, different):
                for row in compare_summaries(old, different, output_comparison=mode)["changes"]:
                    self.assertEqual(row["status"], "different_conditions")
                    self.assertEqual(row["indicator"], "gray")
                    self.assertEqual(row["new"]["expert_cache_layouts"][0]["status"], "different")

    def test_output_policy_controls_reporting_and_timing_with_matching_work(self):
        def record(digest, ratio, count=8):
            return {"test": "serve-model", "comparison": "baseline_vs_candidate", "hardware": "fixture",
                    "variant": "http", "case": "chat", "metric": "elapsed_s", "baseline_median": 2,
                    "candidate_median": 2 * ratio, "median_paired_ratio": ratio,
                    "runs": [{"contract": {"response_signature": digest, "work_counts": {"completion_tokens": count}},
                              "correctness": "exact"}]}

        before = {"version": 1, "measurements": [record("original", 1)]}
        after = {"version": 1, "measurements": [record("changed", 1.1)]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root / "old.json", root / "new.json"
            old.write_text(json.dumps(before))
            new.write_text(json.dumps(after))
            for mode in ("require", "report", "ignore"):
                terminal = io.StringIO()
                flag = [] if mode == "require" else ["--output-comparison", mode]
                with redirect_stdout(terminal):
                    self.assertEqual(main(["--compare", str(old), str(new), *flag, "--color", "always"]), 0)
                suffix = "" if mode == "require" else f"-{mode}"
                report = read_json(root / f"comparison-all{suffix}.json")
                self.assertEqual(report["output_comparison"], mode)
                changed, = report["changes"]
                self.assertEqual(changed["indicator"], "gray" if mode == "require" else "red")
                self.assertEqual(changed["status"], "different_output" if mode == "require" else "comparable")
                self.assertEqual("output_status" in changed, mode != "ignore")
                self.assertEqual("different output" in terminal.getvalue(), mode == "require")
                self.assertEqual("output different" in terminal.getvalue(), mode == "report")
                self.assertIn("\x1b[90m" if mode == "require" else "\x1b[31m", terminal.getvalue())
        changed_work = {"version": 1, "measurements": [record("changed", 1.1, count=9)]}
        missing_work = {"version": 1, "measurements": [record("original", 1.1)]}
        del missing_work["measurements"][0]["runs"][0]["contract"]["work_counts"]
        for mode in ("require", "report", "ignore"):
            for old, new in ((before, changed_work), (before, missing_work), (missing_work, missing_work)):
                rejected, = compare_summaries(old, new, output_comparison=mode)["changes"]
                self.assertEqual(rejected["status"], "different_conditions")
                self.assertNotIn("normalized_change_percent", rejected)

    def test_output_only_cases_report_changes_without_qualifying_timing(self):
        def collected(signature, output_matches, counts):
            return {"version": 1, "measurements": [], "model_outputs": [{
                "test": "serve-model", "comparison": "baseline_vs_candidate", "hardware": "fixture",
                "variant": "http", "case": "chat", "runs": [{
                    "report": "serve-model/candidate/report.json", "correctness": "exact" if output_matches else "mismatch",
                    "contract": {"response_signature": signature, "output_matches": output_matches, "work_counts": counts},
                }],
            }]}

        original = collected("original", True, {"prompt_tokens": 5})
        changed = collected("original", False, None)
        for mode in ("require", "report"):
            compared = compare_summaries(original, changed, output_comparison=mode)
            self.assertEqual(compared["changes"], [])
            output, = compared["model_output_changes"]
            self.assertEqual(output["output_status"], "different")
            self.assertFalse(output["timing_conditions_match"])
        self.assertNotIn("model_output_changes", compare_summaries(original, changed, output_comparison="ignore"))

        legacy = collected("legacy signature", True, {"prompt_tokens": 5})
        del legacy["model_outputs"][0]["runs"][0]["contract"]["output_matches"]
        output, = compare_summaries(legacy, original)["model_output_changes"]
        self.assertEqual(output["output_status"], "unavailable")
