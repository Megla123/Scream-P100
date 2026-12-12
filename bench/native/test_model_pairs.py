from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model_pairs import (assert_unbound, comparison, environment_fingerprint, group_comparison, launch_artifacts,
                         main, origin, paired_timing, stop_listener, worker_only_settings, workload_contract)


class ModelPairsTest(unittest.TestCase):
    def test_qwen4_plans_pin_the_adapter_and_effective_draft_vocabulary(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            adapter = root / "strata"
            baseline = root / "main/q4e"
            candidate = root / "candidate/bin/q4e"
            paths = (baseline, candidate.parent.parent / "scream-p100", candidate.parent.parent / "native/q4e.so",
                     adapter / ".venv/bin/python", adapter / "serve/server.py",
                     adapter / "tools/strata_tokenizer.py", root / "tokenizer/vocab.json",
                     root / "encoder", root / "mmproj.gguf", root / "image.png", root / "SHA256SUMS")
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(path.name)
            candidate.parent.mkdir()
            candidate.symlink_to("../scream-p100")
            (candidate.parent.parent / "scream-native.path").write_text("native\n")
            pins = root / "source-pins.json"
            pins.write_text(json.dumps({"scream_main": "main-revision", "unified": "candidate-revision"}))
            draft_vocab = adapter / "runtime/draft.bin"
            draft_vocab.parent.mkdir()
            draft_vocab_target = root / "draft-vocabulary.bin"
            draft_vocab_target.write_bytes(b"draft vocabulary")
            draft_vocab.symlink_to(draft_vocab_target)
            profile = root / "profile.json"
            cfg = {"family": "qwen4", "exe": str(baseline), "tokenizer": str(root / "tokenizer"),
                   "vision": {"exe": str(root / "encoder"), "mmproj": str(root / "mmproj.gguf"), "model": "main.gguf"},
                   "cwd": "runtime", "args": ["--vision", "--draft-vocab", "unused.bin"],
                   "user_args": ["--draft-vocab", draft_vocab.name], "args_written": []}
            profile.write_text(json.dumps(cfg))
            argv = [sys.executable, str(Path(__file__).with_name("make_qwen4_plans.py")), str(root / "plans"),
                    "--config", str(profile), "--worker", str(candidate), "--data", str(root), "--strata", str(adapter),
                    "--model", "qwen4", "--devices", "GPU-first,GPU-second", "--image", str(root / "image.png"),
                    "--source-pins", str(pins), "--model-checksums", str(root / "SHA256SUMS"),
                    "--require-active-batch-drafts"]
            subprocess.run(argv, check=True, capture_output=True, text=True, timeout=10)
            plan = json.loads((root / "plans/vision-1-plan.json").read_text())
            self.assertEqual(plan["source_pins"]["scream_main"], "main-revision")
            self.assertNotIn("require_active_drafts", plan)
            for concurrency in (2, 4):
                batch = json.loads((root / f"plans/fresh-{concurrency}-plan.json").read_text())
                self.assertIs(batch["require_active_drafts"], True)
            draft_hashes = {side: launch_artifacts(batch[side]) for side in ("baseline", "candidate")}
            for hashes in draft_hashes.values():
                self.assertIn(str(draft_vocab_target), hashes)
            draft_vocab_target.write_bytes(b"different draft vocabulary")
            for side, hashes in draft_hashes.items():
                self.assertNotEqual(hashes[str(draft_vocab_target)],
                                    launch_artifacts(batch[side])[str(draft_vocab_target)])
            replacement_vocab = root / "replacement.bin"
            replacement_vocab.write_bytes(b"different draft vocabulary")
            draft_vocab.unlink()
            draft_vocab.symlink_to(replacement_vocab)
            for side in draft_hashes:
                self.assertIn(str(replacement_vocab), launch_artifacts(batch[side]))
            for name in ("vision", "long-read", "warm-prefix"):
                cases = json.loads((root / f"plans/{name}.json").read_text())
                for case in cases:
                    self.assertLess(case["request"]["reasoning_budget_tokens"], case["request"]["max_tokens"])
            fresh = json.loads((root / "plans/fresh.json").read_text())
            self.assertNotIn("reasoning_budget_tokens", fresh[0]["request"])
            baseline_hashes = launch_artifacts(plan["baseline"])
            self.assertTrue({str(path) for path in paths[3:] if path.name != "image.png"} <= baseline_hashes.keys())
            self.assertIn("run.sh", {Path(path).name for path in baseline_hashes})
            (adapter / "tools/strata_tokenizer.py").write_text("changed")
            self.assertNotEqual(baseline_hashes, launch_artifacts(plan["baseline"]))
            profile.write_text(json.dumps({**cfg, "args": [], "args_written": ["--vision"]}))
            result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires a Qwen4 profile with --vision", result.stderr)

    def test_throughput_and_latency_use_opposite_win_directions(self):
        samples = [(10, 12), (10, 11), (10, 10)]
        throughput = paired_timing("decode_tokens_per_s", samples)
        latency = paired_timing("elapsed_s", samples)
        self.assertEqual((throughput["candidate_wins"], throughput["candidate_losses"]), (2, 0))
        self.assertEqual((latency["candidate_wins"], latency["candidate_losses"]), (0, 2))

    def test_q4e_environment_changes_the_fingerprint(self):
        with patch.dict(os.environ, {"Q4E_ON": "scorep"}):
            first = environment_fingerprint({}, "GPU-test")
        with patch.dict(os.environ, {"Q4E_ON": "scorep,kvrows"}):
            self.assertNotEqual(first, environment_fingerprint({}, "GPU-test"))

    def report(self, elapsed, rate, digest="known"):
        return {"cases": [{
            "name": "case", "output_sha256": digest, "finish": "length", "elapsed_s": elapsed,
            "prefill_tokens_per_s": rate, "prompt_tokens": 10, "completion_tokens": 4, "cached_tokens": 0,
        }]}

    def test_worker_only_compares_effective_run_settings(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            baseline = {"exe": "/original", "log": "old.log", "args": ["--native", "/model"]}
            candidate = {**baseline, "exe": "/unified", "log": "new.log"}
            def settings(name, config):
                (cwd / name).write_text(json.dumps(config))
                return worker_only_settings({"cwd": tmp, "argv": ["python", "server.py", "--config", name]}, "GPU-A")
            self.assertEqual(settings("a.json", baseline), settings("b.json", candidate))
            candidate["args"] = ["--native", "/different-model"]
            self.assertNotEqual(settings("a.json", baseline), settings("b.json", candidate))

    def test_plan_worker_only_rejects_mismatched_settings_before_startup(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "url": "http://127.0.0.1:15489", "model": "fixture", "devices": "GPU-A",
                "worker_only": True,
                "baseline": {"argv": ["adapter", "--engine", "/original"], "env": {"FIXTURE": "a"}},
                "candidate": {"argv": ["adapter", "--engine", "/unified"], "env": {"FIXTURE": "b"}},
            }))
            with patch("model_pairs.launch_manifests") as artifacts, patch("sys.stderr") as errors:
                with self.assertRaises(SystemExit) as failure:
                    main([str(plan), str(root / "results"), "--rounds", "2"])
                self.assertEqual(failure.exception.code, 2)
                diagnostic = "".join(call.args[0] for call in errors.write.call_args_list)
                self.assertIn("launch settings differ", diagnostic)
            artifacts.assert_not_called()

    def test_worker_only_supports_positional_worker_in_shared_wrapper(self):
        baseline = {"argv": ["python", "wrapper.py", "settings.json", "/original"],
                    "worker_argv_index": 3}
        candidate = {**baseline, "argv": ["python", "wrapper.py", "settings.json", "/unified"]}
        self.assertEqual(worker_only_settings(baseline, "GPU-A"), worker_only_settings(candidate, "GPU-A"))
        with self.assertRaisesRegex(ValueError, "worker_argv_index"):
            worker_only_settings({**candidate, "worker_argv_index": True}, "GPU-A")

    def test_launch_artifacts_follow_the_unified_worker_alias(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dispatcher = root / "scream-p100"
            dispatcher.write_text("dispatcher")
            (root / "scream-native.path").write_text("native\n")
            (root / "native").mkdir()
            module = root / "native/strata-split.so"
            module.write_text("first module")
            (root / "strata-split-2").symlink_to(dispatcher)
            spec = {"argv": [str(root / "strata-split-2")]}
            before = launch_artifacts(spec)
            self.assertIn(str(root / "scream-native.path"), before)
            self.assertIn(str(module), before)
            module.write_text("replacement module")
            self.assertNotEqual(before, launch_artifacts(spec))
            config = root / "run.json"
            config.write_text(json.dumps({"exe": str(root / "strata-split-2")}))
            adapter = {"argv": [sys.executable, "--engine", "strata", "--config", str(config)]}
            self.assertIn(str(module), launch_artifacts(adapter))

    def test_q4e_profile_fingerprints_the_unified_module(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dispatcher = root / "scream-p100"
            dispatcher.write_text("dispatcher")
            (root / "q4e").symlink_to(dispatcher)
            (root / "scream-native.path").write_text("native\n")
            (root / "native").mkdir()
            module = root / "native/q4e.so"
            module.write_text("q4e")
            config = root / "profile.json"
            config.write_text(json.dumps({"exe": str(root / "q4e")}))
            spec = {"argv": [sys.executable, "--config", str(config)]}
            self.assertIn(str(module), launch_artifacts(spec))

    def test_launch_artifacts_hash_run_file_worker_and_card_override(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original"
            original.write_text("old")
            config = root / "run.json"
            config.write_text(json.dumps({"cwd": tmp, "exe": "original"}))
            launcher = {"argv": [sys.executable, "--config", str(config)]}
            before = launch_artifacts(launcher)
            original.write_text("new")
            self.assertNotEqual(before, launch_artifacts(launcher))
            (root / "scream-p100").write_text("dispatcher")
            (root / "scream-native.path").write_text("native\n")
            (root / "native").mkdir()
            module = root / "native/ink2_v1-one-card.so"
            module.write_text("one-card module")
            alias = root / "ink2_v1"
            alias.symlink_to("scream-p100")
            for opts in (["--inkling-cards", "1"], ["--inkling-cards=1"]):
                self.assertIn(str(module), launch_artifacts({"argv": [str(alias), *opts]}))
                direct = {"argv": [str(root / "scream-p100"), "--backend", "ink2_v1", *opts]}
                self.assertIn(str(module), launch_artifacts(direct))
            (root / "scream-p100").rename(root / "renamed-dispatcher")
            alias.unlink()
            alias.symlink_to("renamed-dispatcher")
            self.assertIn(str(module), launch_artifacts({"argv": [str(alias), "--inkling-cards=1"]}))

    def test_launch_artifacts_include_module_for_resolved_strata_alias(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dispatcher = root / "scream-alias-strata"
            dispatcher.touch()
            record = root / "scream-native.path"
            record.write_text("native\n")
            (root / "native").mkdir()
            module = root / "native/strata.so"
            module.touch()
            manifest = launch_artifacts({"argv": [str(dispatcher), "--backend", "strata"]})
            self.assertEqual(set(manifest), {str(dispatcher), str(record), str(module)})

    def test_symbolic_engine_name_is_not_fingerprinted_as_a_worker(self):
        spec = {"argv": [sys.executable, "--engine", "strata"]}
        self.assertEqual(set(launch_artifacts(spec)), {str(Path(sys.executable).resolve())})

    def test_positional_wrapper_fingerprints_selected_module(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dispatcher = root / "scream-p100"
            dispatcher.touch()
            (root / "scream-native.path").write_text(".\n")
            module = root / "q4e.so"
            module.write_bytes(b"original")
            spec = {"argv": [sys.executable, "wrapper.py", str(dispatcher), "--backend", "q4e"],
                    "worker_argv_index": 2}
            before = launch_artifacts(spec)
            self.assertIn(str(module), before)
            module.write_bytes(b"replacement")
            self.assertNotEqual(before, launch_artifacts(spec))

    def test_explicit_worker_index_cannot_mask_another_named_worker_setting(self):
        spec = {"argv": [sys.executable, "--model", "/model", "--engine", "/worker"],
                "worker_argv_index": 2}
        for check in (launch_artifacts, lambda entry: worker_only_settings(entry, "GPU-A")):
            with self.assertRaisesRegex(ValueError, "disagrees with the --engine worker path"):
                check(spec)

    def test_worker_only_rejects_repeated_engine_option(self):
        with self.assertRaisesRegex(ValueError, "one worker path"):
            worker_only_settings({"argv": ["launcher", "--engine", "/other", "--engine", "/actual"]}, "GPU-A")

    def test_repeated_config_is_rejected_before_reading_run_file(self):
        spec = {"argv": [sys.executable, "--config", "first.json", "--config", "second.json"]}
        with self.assertRaisesRegex(ValueError, "one run file"):
            worker_only_settings(spec, "GPU-A")
        with self.assertRaisesRegex(ValueError, "one run file"):
            launch_artifacts(spec)

    def test_latency_and_throughput_have_opposite_directions(self):
        pairs = [(self.report(1, 100), self.report(2, 50))] * 7
        case = comparison(pairs)["case"]
        self.assertEqual(case["correctness"], "exact")
        self.assertEqual(case["timings"]["elapsed_s"]["status"], "slower")
        self.assertEqual(case["timings"]["prefill_tokens_per_s"]["status"], "slower")

    def test_unmatched_output_withholds_timing(self):
        case = comparison([(self.report(1, 100), self.report(1, 100, "other"))])["case"]
        self.assertEqual(case["correctness"], "mismatch")
        self.assertEqual(case["timings"], {})
        self.assertIn("elapsed_s", case["diagnostic_timings"])
        self.assertTrue(case["response_signature"])
        candidate = self.report(1, 100, "other")
        candidate["cases"][0]["cached_tokens"] = 5
        changed_work = comparison([(self.report(1, 100), candidate)])["case"]
        self.assertNotIn("diagnostic_timings", changed_work)

    def test_matching_rounds_distinguish_pair_parity_from_baseline_variation(self):
        common = self.report(1, 100)
        variable = self.report(1, 100, "variable")
        variable["cases"][0]["prompt_tokens"] = 12
        incomplete = self.report(1, 100, "variable")
        del incomplete["cases"][0]["prompt_tokens"]
        case = comparison([(common, common), (variable, variable)])["case"]
        self.assertEqual(case["matching_rounds"], [1, 2])
        self.assertEqual(case["correctness"], "variable_baseline")
        self.assertEqual(case["timings"], {})
        case = comparison([(common, common), (variable, variable), (variable, incomplete)])["case"]
        self.assertEqual(case["matching_rounds"], [1, 2])
        self.assertEqual(case["correctness"], "missing_work_counts")
        self.assertEqual(case["timings"], {})

    def test_variable_baseline_does_not_hide_a_paired_mismatch(self):
        cold = self.report(1, 100)
        warm = self.report(1, 100, "warm")
        warm["cases"][0]["cached_tokens"] = 5
        outcome = comparison([(cold, cold), (warm, cold)])["case"]
        self.assertFalse(outcome["baseline_stable"])
        self.assertEqual(outcome["correctness"], "mismatch")
        self.assertEqual(outcome["matching_rounds"], [1])
        first, second = outcome["round_results"]
        self.assertEqual(first["correctness"], "exact")
        self.assertEqual(second["correctness"], "mismatch")
        self.assertEqual(second["differences"]["cached_tokens"], [5, 0])
        self.assertIn("output_sha256", second["differences"])
        self.assertEqual(outcome["timings"], {})
        incomplete = self.report(1, 100)
        del incomplete["cases"][0]["output_sha256"]
        mixed = comparison([(cold, incomplete), (warm, cold)])["case"]
        self.assertEqual(mixed["correctness"], "mismatch")
        self.assertEqual([row["correctness"] for row in mixed["round_results"]],
                         ["unverified_work", "mismatch"])

    def test_unmatched_or_missing_work_withholds_timing(self):
        original = self.report(1, 100)
        original["cases"][0].update(drafts_offered=5, drafts_accepted=2)
        candidate = self.report(1, 100)
        candidate["cases"][0].update(drafts_offered=0, drafts_accepted=0)
        case = comparison([(original, candidate)])["case"]
        self.assertTrue(case["output_matches"])
        self.assertEqual(case["correctness"], "mismatch")
        self.assertIsNone(case["work_counts"])
        self.assertEqual(case["timings"], {})
        self.assertNotIn("diagnostic_timings", case)

        del candidate["cases"][0]["drafts_accepted"]
        case = comparison([(original, candidate)])["case"]
        self.assertEqual(case["correctness"], "missing_work_counts")
        self.assertEqual(case["missing_work_counts"], ["drafts_accepted"])

        del original["cases"][0]["cached_tokens"]
        case = comparison([(original, original)])["case"]
        self.assertEqual(case["correctness"], "missing_work_counts")
        self.assertEqual(case["missing_work_counts"], ["cached_tokens"])
        self.assertIsNone(case["work_counts"])

    def test_required_draft_activity_withholds_unverified_timings(self):
        for counters, expected in (({}, "missing_work_counts"),
                                   ({"drafts_offered": 0, "drafts_accepted": 0}, "unverified_work"),
                                   ({"drafts_offered": 2, "drafts_accepted": 3}, "unverified_work"),
                                   ({"drafts_offered": 3, "drafts_accepted": 2}, "exact")):
            with self.subTest(counters=counters):
                run = self.report(1, 100)
                run["cases"][0].update(counters)
                case = comparison([(run, run)], require_active_drafts=True)["case"]
                self.assertEqual(case["correctness"], expected)
                self.assertEqual(bool(case["timings"]), expected == "exact")
                self.assertTrue(case["output_matches"])

    def test_workload_contract_tracks_settings_and_ignores_candidate_binary_location(self):
        first = {
            "url": "http://127.0.0.1:54891", "requests": "requests.json",
            "baseline": {"argv": ["/baseline", "--context", "1024"]},
            "candidate": {"argv": ["/first/scream-p100", "--context", "1024"]},
        }
        later = {**first, "candidate": {"argv": ["/later/scream-p100", "--context", "1024"]}}
        changed = {**later, "candidate": {"argv": ["/later/scream-p100", "--context", "2048"]}}
        self.assertEqual(workload_contract(first, False), workload_contract(later, False))
        self.assertNotEqual(workload_contract(first, False), workload_contract(changed, False))
        self.assertEqual(workload_contract(first, True), workload_contract(changed, True))

    def test_draft_validation_does_not_change_the_workload_contract(self):
        arm = {"argv": ["/engine", "--spec", "2"]}
        plan = {"baseline": arm, "candidate": arm}
        strict = {**plan, "require_active_drafts": True}
        for control in (False, True):
            with self.subTest(control=control):
                self.assertEqual(workload_contract(plan, control), workload_contract(strict, control))

    def test_workload_contract_tracks_effective_ambient_engine_settings(self):
        arm = {"argv": ["/engine"], "env": {"STRATA_TRACE": "0"}}
        plan = {"baseline": arm, "candidate": arm, "devices": "GPU-test"}
        with patch.dict("os.environ", {"INK2_PF_ZIP": "1", "STRATA_TRACE": "1"}, clear=True):
            original = workload_contract(plan, False)
        with patch.dict("os.environ", {"INK2_PF_ZIP": "1", "STRATA_TRACE": "2"}, clear=True):
            self.assertEqual(original, workload_contract(plan, False))
        with patch.dict("os.environ", {"INK2_PF_ZIP": "0", "STRATA_TRACE": "1"}, clear=True):
            self.assertNotEqual(original, workload_contract(plan, False))
        with patch.dict("os.environ", {"INK2_PF_ZIP": "1", "STRATA_TRACE": "1",
                                       "IK2_EP_SPLIT": "0.5"}, clear=True):
            self.assertNotEqual(original, workload_contract(plan, False))
        with patch.dict("os.environ", {"INK2_PF_ZIP": "1", "VOLTA_FOREVER": "1"}, clear=True):
            self.assertNotEqual(original, workload_contract(plan, False))

    def test_workload_contract_detects_a_changed_configuration_file(self):
        with TemporaryDirectory() as directory:
            recipe = Path(directory) / "cookbook.json"
            recipe.write_text('{"settings":{"context":1024}}')
            plan = {
                "candidate": {"argv": ["/later/scream-p100", "--config=cookbook.json"], "cwd": directory},
                "baseline": {"argv": ["/baseline", "--context", "1024"]},
            }
            old = workload_contract(plan, False)
            control = workload_contract(plan, True)
            recipe.write_text('{"settings":{"context":2048}}')
            self.assertNotEqual(old, workload_contract(plan, False))
            self.assertEqual(control, workload_contract(plan, True))

    def test_workload_contract_uses_baseline_artifact_contents(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            worker = root / "worker"
            runner.write_text("#!/bin/sh\nexit 0\n")
            runner.chmod(0o700)
            worker.write_bytes(b"original native worker")
            baseline = {"argv": ["runner"], "cwd": directory, "env": {"PATH": "."}, "artifacts": ["worker"]}
            first = {"baseline": baseline, "candidate": {"argv": ["/first/scream-p100"], "artifacts": ["/first/helper"]}}
            later = {**first, "candidate": {"argv": ["/next/scream-p100"], "artifacts": ["/next/helper"]}}
            manifest = launch_artifacts(baseline)
            self.assertEqual(set(manifest), {str(runner), str(worker)})
            contract = workload_contract(first, False, manifest)
            self.assertEqual(contract, workload_contract(later, False, manifest))
            worker.write_bytes(b"rebuilt baseline with a different worker")
            self.assertNotEqual(contract, workload_contract(first, False, launch_artifacts(baseline)))

    def test_replaced_native_module_rejects_the_benchmark_round(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "scream-p100"
            module = root / "strata.so"
            plan_path = root / "plan.json"
            requests = root / "requests.json"
            results = root / "results"
            binary.touch()
            module.write_bytes(b"initial module")
            requests.write_text("[]")
            baseline = {"argv": [str(binary)]}
            candidate = {"argv": [str(binary)], "artifacts": [str(module)]}
            plan = {"url": "http://127.0.0.1:54891", "model": "test", "devices": "GPU-test",
                    "requests": requests.name, "baseline": baseline, "candidate": candidate}
            plan_path.write_text(json.dumps(plan))

            @contextmanager
            def fake_listener(spec, *_):
                yield 1, 0.5
                if spec == candidate:
                    module.write_bytes(b"replaced module")

            with (patch("model_pairs.listener", fake_listener), patch("model_pairs.output", return_value="GPU"),
                  patch("model_pairs.parity.request_sequence", return_value=[]), patch("model_pairs.parity.capture"),
                  patch("model_pairs.parity.compare") as compare_captures):
                with self.assertRaisesRegex(RuntimeError, "candidate launch artifacts changed during round 1"):
                    main([str(plan_path), str(results), "--rounds", "2"])
            compare_captures.assert_not_called()
            self.assertFalse((results / "report.json").exists())

    def test_matching_captures_of_changed_requests_reject_the_round(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan_path = root / "plan.json"
            requests = root / "requests.json"
            requests.write_text("[]")
            spec = {"argv": [sys.executable]}
            plan_path.write_text(json.dumps({
                "url": "http://127.0.0.1:54891", "model": "test", "devices": "GPU-test",
                "requests": requests.name, "baseline": spec, "candidate": spec,
            }))

            @contextmanager
            def fake_listener(*_):
                yield 1, 0.5

            def capture(options):
                options.out.write_text(json.dumps({
                    "cases": [{"name": "case", "request_sha256": "changed-request"}],
                }))

            with (patch("model_pairs.listener", fake_listener), patch("model_pairs.output", return_value="GPU"),
                  patch("model_pairs.parity.request_sequence", return_value=[("case", {"stream": True})]),
                  patch("model_pairs.parity.capture", capture), patch("model_pairs.parity.compare") as compare_captures):
                with self.assertRaisesRegex(RuntimeError, "requests differ from the benchmark plan"):
                    main([str(plan_path), str(root / "results"), "--rounds", "2"])
            compare_captures.assert_not_called()

    def test_group_throughput_requires_matching_outputs_and_counts(self):
        def group(elapsed, digest="known"):
            report = self.report(elapsed, 100, digest)
            report["concurrency"] = 2
            report["cases"].append({**report["cases"][0], "name": "second"})
            report["groups"] = [{"request_count": 2, "elapsed_s": elapsed}]
            return report

        pairs = [(group(2), group(1))] * 7
        stats = group_comparison(pairs, comparison(pairs))["batch-1"]["timings"]["completion_tokens_per_s"]
        self.assertEqual(stats["candidate_median"], 8)
        self.assertEqual(stats["status"], "faster")
        different = [(group(2), group(1, "changed"))]
        changed = group_comparison(different, comparison(different))["batch-1"]
        self.assertEqual(changed["correctness"], "mismatch")
        self.assertIn("completion_tokens_per_s", changed["diagnostic_timings"])

    def test_listener_port_must_be_free_and_loopback(self):
        with self.assertRaises(ValueError):
            origin("http://192.0.2.1:54891")
        with socket.socket() as net:
            net.bind(("127.0.0.1", 0))
            net.listen()
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                assert_unbound(*net.getsockname())

    def test_listener_can_stop_child_in_its_own_session(self):
        script = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
print(child.pid, flush=True)
time.sleep(30)
"""
        with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE,
                              text=True, start_new_session=True) as process:
            fd = os.pidfd_open(int(process.stdout.readline()))
            try:
                stop_listener(process, 3)
                self.assertEqual(select.select([fd], [], [], 3)[0], [fd])
            finally:
                os.close(fd)
