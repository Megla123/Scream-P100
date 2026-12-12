import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import flash_prefill
from flash_prefill import WORKLOADS, cache_layout, capture, compare, input_files, prefill_options, strata_module, worker_environment
from performance_reports import measurements


WORKER = r"""
import sys
print("strata generate: expert cache 3714 slots, 10.85 GiB of VRAM; policy is", file=sys.stderr)
print("strata generate: layer split: CUDA1 runs layers 24-47, expert cache 3491 slots (10.18 GiB)", file=sys.stderr)
print("READY mock", flush=True)
slots = []
for line in sys.stdin:
    fields = line.split()
    if fields[0] == "QUIT":
        break
    if fields[0] == "GEN":
        n = len(fields[-1].split(","))
        emitted = min(int(fields[1]), 32)
        chunk = n if n < 128 else 128
        for token in range(1, emitted + 1):
            print(f"T {token}", flush=True)
        print(f"DONE {emitted} {n} 12.0 1.0 length 0 0 4 chunk={chunk} experts_streamed=0", flush=True)
    if fields[0] == "BGEN":
        slot = int(fields[1])
        slots.append(slot)
        n = len(fields[-1].split(","))
        if slot == 0:
            print(f"T 4\nDONE 1 {n} 12.0 0.0 admit 0 0 1\nBADM {slot} 1", flush=True)
        else:
            print(f"DONE 0 {n} 0.0 0.0 admit 0 0 0\nBADM {slot} 1", flush=True)
        if len(slots) == 2:
            for slot in slots:
                if slot == 1:
                    print(f"BT {slot} 4", flush=True)
                extra = " read=0.6 drafts=4:2" if slot == 1 else ""
                print(f"BT {slot} 5\nBT {slot} 6\nBDONE {slot} 3 length 1.0{extra}", flush=True)
"""


class FlashPrefillHarnessTest(unittest.TestCase):
    def test_dflash_rejects_same_size_draft_input_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture = root / "input"
            draft = root / "draft.pack"
            fixture.write_text("fixture")
            draft.write_text("first")
            replacement = root / "replacement"
            replacement.write_text("other")
            result = root / "results"
            argv = ["flash_prefill.py", "--baseline", str(fixture), "--control",
                    "--model", str(fixture), "--pack", str(fixture), "--device-order", "GPU-a,GPU-b",
                    "--rounds", "2", "--mode", "dflash2", "--dflash-pack", str(draft),
                    "--dflash-vocab", str(fixture), str(result)]
            def replace_draft(*args, **kwargs):
                if captures.call_count == 2:
                    replacement.replace(draft)
                return {}

            with patch.object(sys, "argv", argv), patch.object(flash_prefill, "output", return_value="GPU fixture"), \
                 patch.object(flash_prefill, "capture", side_effect=replace_draft) as captures:
                with self.assertRaisesRegex(RuntimeError, "DFlash 2 weights or vocabulary changed"):
                    flash_prefill.main()
            self.assertEqual(captures.call_count, 2)
            self.assertFalse((result / "report.json").exists())

    def test_fixed_phase_trace_is_symmetric_and_excluded_from_release_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture = root / "input"
            fixture.write_text("fixture")
            environments = []

            def capture_fixture(argv, env, prefix, timeout, **kwargs):
                environments.append(env)
                return capture([sys.executable, "-c", WORKER], env, prefix, timeout, **kwargs)

            result = root / "trace"
            argv = ["flash_prefill.py", "--baseline", str(fixture), "--control",
                    "--model", str(fixture), "--pack", str(fixture), "--device-order", "GPU-a,GPU-b",
                    "--rounds", "2", "--mode", "fixed", "--trace-fixed-prefill", str(result)]
            with patch.object(sys, "argv", argv), patch.object(flash_prefill, "output", return_value="GPU fixture"), \
                 patch.object(flash_prefill, "capture", side_effect=capture_fixture):
                flash_prefill.main()
            self.assertEqual(len(environments), 4)
            self.assertTrue(all(env.get("STRATA_TRACE") == env.get("STRATA_SPLIT_TIMING") == "1"
                                for env in environments))
            report_path = result / "report.json"
            report = json.loads(report_path.read_text())
            self.assertTrue(report["diagnostic_only"])
            self.assertEqual(list(measurements("fixed-trace", report_path, report)), [])

    def test_candidate_module_is_fingerprinted_relative_to_the_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prefix = root / "installed prefix"
            bindir = prefix / "bin"
            modules = prefix / "libexec/scream-p100/native"
            bindir.mkdir(parents=True)
            modules.mkdir(parents=True)
            binary = bindir / "scream-p100"
            binary.touch()
            alias = root / "worker"
            alias.symlink_to(binary)
            self.assertIsNone(strata_module(alias))
            (bindir / "scream-native.path").write_text("../libexec/scream-p100/native\n")
            module = modules / "strata.so"
            module.write_bytes(b"first")
            original = strata_module(alias)
            self.assertEqual(original["module"]["path"], str(module))
            module.write_bytes(b"later")
            self.assertNotEqual(original["module"]["sha256"], strata_module(alias)["module"]["sha256"])

    def test_input_identity_tracks_all_shards_pack_and_expert_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first, second = (root / f"model-{part:05d}-of-00002.gguf" for part in (1, 2))
            pack = root / "pack"
            pack.mkdir()
            index, profile = pack / "index.txt", root / "expert.bin"
            for path in (first, second, index, profile):
                path.write_bytes(b"0000")
            before = input_files(first, pack, profile)
            self.assertEqual(len(before["weights"]), 2)
            replacement = root / "replacement"
            replacement.write_bytes(b"1111")
            replacement.replace(second)
            after = input_files(first, pack, profile)
            self.assertNotEqual(before["weights"][1], after["weights"][1])
            replacement.write_bytes(b"2222")
            replacement.replace(index)
            profile.write_bytes(b"3333")
            final = input_files(first, pack, profile)
            self.assertNotEqual(after["pack"], final["pack"])
            self.assertNotEqual(after["expert_profile"]["sha256"], final["expert_profile"]["sha256"])

    def test_worker_capture_and_case_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / "mock"
            run = capture([sys.executable, "-c", WORKER], {}, prefix, 5)
        self.assertEqual(list(run["cases"]), [name for name, _, _ in WORKLOADS])
        self.assertEqual(run["cases"]["warm_short"]["reused"], 4)
        self.assertEqual(run["batch"]["slots"][1]["tokens"], [4, 5, 6])
        self.assertEqual(run["batch"]["slots"][0]["drafts_offered"], 0)
        self.assertEqual(run["batch"]["slots"][0]["reused"], 1)
        self.assertEqual(run["batch"]["slots"][1]["reused"], 0)
        self.assertEqual(run["batch"]["slots"][1]["drafts_offered"], 4)
        self.assertEqual(run["batch"]["slots"][1]["drafts_accepted"], 2)
        self.assertTrue(all(case["correctness"] == "exact" for case in compare([(run, run)]).values()))
        self.assertEqual(cache_layout([(run, run)]), {"status": "matched", "slots": [3714, 3491]})

        with tempfile.TemporaryDirectory() as folder:
            changed_cache = WORKER.replace("expert cache 3491 slots", "expert cache 3461 slots")
            smaller = capture([sys.executable, "-c", changed_cache], {}, Path(folder) / "smaller", 5)
        self.assertTrue(all(case["correctness"] == "exact" for case in compare([(run, smaller)]).values()))
        self.assertEqual(smaller["expert_cache_slots"], [3714, 3461])
        self.assertEqual(cache_layout([(run, run), (run, smaller)]), {"status": "different"})
        self.assertEqual(cache_layout([(run, {**run, "expert_cache_slots": None})]), {"status": "unavailable"})

        with tempfile.TemporaryDirectory() as folder:
            divergent = capture([sys.executable, "-c", WORKER.replace("T {token}", "T {token + 6}")],
                                {}, Path(folder) / "mock", 5)
        cases = compare([(run, divergent)])
        self.assertEqual(cases["cold_short"]["correctness"], "mismatch")
        self.assertEqual(cases["batch"]["correctness"], "exact")
        self.assertEqual(compare([(run, run), (divergent, run)])["cold_short"]["correctness"], "variable_baseline")
        control = compare([(run, run), (run, divergent)], control=True)
        self.assertEqual(control["cold_short"]["correctness"], "variable_baseline")
        self.assertEqual(control["batch"]["correctness"], "exact")

        with tempfile.TemporaryDirectory() as folder:
            changed_work = capture([sys.executable, "-c", WORKER.replace("drafts=4:2", "drafts=5:2")],
                                   {}, Path(folder) / "mock", 5)
        batch = compare([(run, changed_work)])["batch"]
        self.assertTrue(batch["output_matches"])
        self.assertIsNone(batch["work_counts"])
        self.assertEqual(batch["correctness"], "mismatch")
        self.assertEqual(compare([(run, changed_work)], control=True)["batch"]["correctness"], "variable_baseline")

    def test_worker_reported_prompt_count_must_match_sent_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            for original, changed, error in (
                ("DONE {emitted} {n}", "DONE {emitted} {n - 1}", "unexpected generation completion"),
                ("DONE 0 {n}", "DONE 0 {n - 1}", "unexpected batch admission"),
            ):
                worker = WORKER.replace(original, changed)
                with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                    capture([sys.executable, "-c", worker], {}, Path(folder) / error.replace(" ", "-"), 5)

    def test_natural_stop_can_end_serial_generation_below_the_budget(self):
        stops = WORKER.replace("emitted = min(int(fields[1]), 32)",
                               "emitted = 1 if n == 76 else 0 if n == 6 else min(int(fields[1]), 32)")
        stops = stops.replace("12.0 1.0 length 0 0 4", "12.0 1.0 {('stop' if n in (6, 76) else 'length')} 0 0 4")
        with tempfile.TemporaryDirectory() as folder:
            run = capture([sys.executable, "-c", stops], {}, Path(folder) / "stop", 5)
            with self.assertRaisesRegex(RuntimeError, "unexpected generation completion"):
                invalid = stops.replace("{('stop' if n in (6, 76) else 'length')}", "length")
                capture([sys.executable, "-c", invalid], {}, Path(folder) / "wrong-finish", 5)
        self.assertEqual(run["cases"]["cold_multichunk"]["tokens"], [1])
        self.assertEqual(run["cases"]["cold_multichunk"]["finish"], "stop")
        self.assertEqual(run["cases"]["cold_short"]["tokens"], [])
        comparison = compare([(run, run)])["cold_short"]
        self.assertEqual(comparison["work_counts"]["completion_tokens"], 0)
        self.assertEqual(comparison["timings"]["first_token_ms"]["status"], "unavailable")
        self.assertEqual(comparison["correctness"], "exact")

    def test_split_worker_positional_batch_draft_counts(self):
        split_worker = WORKER.replace(' read=0.6 drafts=4:2', ' 2 4 1')
        with tempfile.TemporaryDirectory() as folder:
            run = capture([sys.executable, "-c", split_worker], {}, Path(folder) / "split", 5)
        slot = run["batch"]["slots"][1]
        self.assertEqual((slot["drafts_offered"], slot["drafts_accepted"]), (4, 2))

    def test_batch_can_stop_after_decoding_in_both_slots(self):
        stops = WORKER.replace(
            'print(f"BT {slot} 5\\nBT {slot} 6\\nBDONE {slot} 3 length 1.0{extra}", flush=True)',
            'print(f"BT {slot} 5\\nBDONE {slot} 2 stop 1.0{extra}" if slot == 1 else '
            'f"BT {slot} 5\\nBT {slot} 6\\nBDONE {slot} 3 length 1.0", flush=True)',
        )
        with tempfile.TemporaryDirectory() as folder:
            run = capture([sys.executable, "-c", stops], {}, Path(folder) / "mock", 5)
        self.assertEqual(run["batch"]["slots"][1]["tokens"], [4, 5])
        self.assertEqual(run["batch"]["slots"][1]["finish"], "stop")
        self.assertEqual(compare([(run, run)])["batch"]["work_counts"]["1"]["window_tokens"], 2)

    def test_batch_stop_during_admission_is_captured_but_does_not_qualify(self):
        stops = WORKER.replace("DONE 0 {n} 0.0 0.0 admit 0 0 0\\nBADM {slot} 1",
                               "DONE 0 {n} 0.0 0.0 stop 0 0 0\\nBADM {slot} 0")
        stops = stops.replace('print(f"BT {slot} 4", flush=True)', "continue")
        with tempfile.TemporaryDirectory() as folder:
            run = capture([sys.executable, "-c", stops], {}, Path(folder) / "mock", 5)
        self.assertEqual(run["batch"]["slots"][1]["finish"], "stop")
        self.assertEqual(run["batch"]["slots"][1]["window_tokens"], 0)
        batch = compare([(run, run)])["batch"]
        self.assertTrue(batch["output_matches"])
        self.assertIsNone(batch["work_counts"])
        self.assertEqual(batch["correctness"], "batch_unobserved")

    def test_dflash_retains_early_stop_and_actual_draft_counts(self):
        stops = WORKER.replace("12.0 1.0 length 0 0 4", "12.0 1.0 stop 2 5 4")
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / "mock"
            run = capture([sys.executable, "-c", stops], {}, prefix, 5, mode="dflash2")
        self.assertNotIn("batch", run)
        self.assertEqual(list(run["cases"]), ["cold", "warm", "continuation"])
        self.assertEqual(run["cases"]["warm"]["finish"], "stop")
        comparison = compare([(run, run)])["continuation"]
        self.assertEqual(comparison["work_counts"]["drafts_offered"], 5)
        self.assertTrue(comparison["output_matches"])
        inactive = compare([(run, {**run, "draft_active": False})])["continuation"]
        self.assertEqual(inactive["correctness"], "draft_inactive")
        self.assertEqual(inactive["output_correctness"], "exact")
        self.assertIsNone(inactive["work_counts"])
        candidate = {**run, "cases": {**run["cases"], "warm": {
            **run["cases"]["warm"], "drafts_accepted": 0, "drafts_offered": 0,
        }}}
        cases = compare([(run, candidate)])
        self.assertEqual(cases["cold"]["correctness"], "exact")
        self.assertEqual(cases["warm"]["correctness"], "draft_inactive")
        self.assertIsNone(cases["warm"]["work_counts"])
        changed = {**candidate, "cases": {**candidate["cases"], "warm": {
            **candidate["cases"]["warm"], "tokens": [999],
        }}}
        pair = [(run, changed)]
        self.assertEqual(compare(pair)["warm"]["output_correctness"], "mismatch")
        self.assertEqual(compare(pair, control=True)["warm"]["output_correctness"], "variable_baseline")

    def test_dflash_trace_retains_the_original_continuation_workload(self):
        original_worker = WORKER.replace("12.0 1.0 length 0 0 4", "12.0 1.0 stop 2 5 4")
        worker = original_worker.replace("import sys", """import os, sys
from pathlib import Path
Path(os.environ["STRATA_SPEC_TRACE"]).write_text("# request prompt 516 df2 1 spec 6")
""")
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / "1-candidate"
            args = [sys.executable, "-c", worker]
            run = capture(args, {}, prefix, 5, mode="dflash2", trace_dflash2=True)
            untraced = capture([sys.executable, "-c", original_worker], {}, prefix.with_name("control"), 5,
                               mode="dflash2")
            self.assertEqual(run["cases"].keys(), untraced["cases"].keys())
            self.assertEqual(run["cases"]["continuation"]["tokens"], untraced["cases"]["continuation"]["tokens"])
            self.assertEqual(run["speculative_trace"], "1-candidate.spec-trace")
            self.assertTrue(prefix.with_suffix(".spec-trace").read_text())

    def test_dflash_continuation_probe_preserves_warmup_and_limits_generation(self):
        for prefix in ((17, 29), (17, 29, 31, 37)):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as folder:
                expected = 516 + len(prefix)
                suffix = "," + ",".join(map(str, prefix))
                worker = WORKER.replace("import sys", "import os, sys").replace(
                    "        emitted = min(int(fields[1]), 32)",
                    f"""        limit = int(fields[1])
        assert os.environ["STRATA_DUMP_FIRST_LOGITS"].endswith("mock-logits")
        if n == {expected}:
            assert limit == 1 and fields[-1].endswith({suffix!r})
        else:
            assert n == 512 and limit == 64
        emitted = limit""",
                )
                run = capture([sys.executable, "-c", worker], {}, Path(folder) / "mock", 5,
                              mode="dflash2", continuation_prefix=prefix)
                self.assertEqual([len(case["tokens"]) for case in run["cases"].values()], [64, 64, 1])
                self.assertEqual(run["cases"]["continuation"]["prompt_tokens"], expected)

    def test_adaptive_runs_use_auto_prefill_and_require_reported_chunk_work(self):
        self.assertEqual(prefill_options("fixed"), ("--prefill", "32", "--adapt-every", "0", "--adapt-swaps", "0"))
        self.assertEqual(prefill_options("adaptive"), ("--prefill", "auto"))
        self.assertEqual(prefill_options("blocking-adaptive"), ("--prefill", "auto", "--adapt-async", "0"))
        inherited = {"PATH": "/bin", "STRATA_ADAPT_NOWAIT": "1", "STRATA_ADAPT_LAG": "3",
                     "SP100_CONTEXT": "512", "CUDA_VISIBLE_DEVICES": "ambient"}
        common = {"PATH": "/bin", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b"}
        self.assertEqual(worker_environment("adaptive", "GPU-a,GPU-b", inherited), common)
        self.assertEqual(worker_environment("blocking-adaptive", "GPU-a,GPU-b", inherited),
                         {**common, "STRATA_ADAPT_NOWAIT": "0", "STRATA_ADAPT_LAG": "1"})
        with tempfile.TemporaryDirectory() as folder:
            control = capture([sys.executable, "-c", WORKER], {}, Path(folder) / "control", 5, mode="adaptive")
            smaller = WORKER.replace("else 128", "else 64")
            candidate = capture([sys.executable, "-c", smaller], {}, Path(folder) / "candidate", 5, mode="adaptive")
        self.assertEqual(len(control["cases"]["adaptive_seed"]["tokens"]), 32)
        reference = control["cases"]["adaptive_prefill"]
        self.assertGreater(reference["prompt_tokens"], 128)
        self.assertEqual(reference["prefill_chunk"], 128)
        self.assertEqual(compare([(control, control)])["adaptive_prefill"]["work_counts"]["prefill_chunk"], 128)
        comparison = compare([(control, candidate)])["adaptive_prefill"]
        self.assertTrue(comparison["output_matches"])
        self.assertIsNone(comparison["work_counts"])
        del candidate["cases"]["adaptive_prefill"]["prefill_chunk"]
        self.assertEqual(compare([(control, candidate)])["adaptive_prefill"]["correctness"], "prefill_unobserved")


if __name__ == "__main__":
    unittest.main()
