import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from model_pairs import launch_artifacts, recipe_metadata, worker_only_settings, workload_contract
from recipe_launch import build_launch, reject_credentials, resolve_inputs


class RecipeLaunchTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def executable(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        return path

    def document(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def test_q4e_shared_adapter_pair_resolves_overrides_and_preserves_input(self):
        worker = self.executable(self.root / "discrete/q4e")
        dispatcher = self.executable(self.root / "unified/scream-p100")
        alias = dispatcher.with_name("q4e")
        alias.symlink_to(dispatcher.name)
        dispatcher.with_name("scream-native.path").write_text(".\n")
        module = dispatcher.with_name("q4e.so")
        module.write_text("test module")
        model = self.root / "model with space.gguf"
        model.write_text("pinned model")
        adapter = self.root / "terminal"
        self.executable(adapter / "serve/server.py")
        saved = {"family": "qwen4", "exe": str(worker), "cwd": str(self.root), "tokenizer": "tokenizer",
                 "args": ["--native", "model with space.gguf", "--batch=2", "--vision"],
                 "user_args": ["--batch=1"], "env": {"Q4E_SLOT_CTX": "2048", "Q4E_KV_MIN_CACHE": "8"},
                 "vision": {"model": "weights.gguf", "mmproj": "projector.gguf", "exe": "encoder"}}
        base = self.document("saved.json", saved)
        cookbook = self.document("cookbook.json", {
            "environment_precedence": "environment",
            "profiles": {"test": {"extends": "qwen-4-35b-q4e", "settings": {
                "strata_config": str(base), "server_directory": str(adapter),
                "engine_options": {"concurrent_requests": 2},
                "env": {"q4e_slot_ctx": 4096, "q4e_kv_min_cache": None},
            }}},
        })
        output = self.root / "output"
        requests = self.document("requests.json", [])
        template = self.document("template.json", {
            "model": "qwen4", "requests": requests.name, "devices": "GPU-A,GPU-B",
            "baseline": {"cwd": str(self.root), "artifacts": [model.name]},
            "candidate": {"cwd": str(self.root), "artifacts": [model.name]},
        })
        options = argparse.Namespace(directory=output, worker=None, unified_worker=alias, plan_template=template)
        ambient = {"SP100_ENV__Q4E_SLOT_CTX": "8192", "SP100_PORT": "18000",
                   "STRATA_TEST_UNUSED": "AMBIENT_SECRET", "UNRELATED": "AMBIENT_SECRET"}
        path = build_launch(options, ["--cookbook", str(cookbook), "--recipe", "test", "--port", "18100",
                                      "--set", "engine_options.concurrent_requests=4"], ambient)
        plan = json.loads(path.read_text())
        self.assertTrue(plan["worker_only"])
        self.assertEqual(plan["url"], "http://127.0.0.1:18100")
        self.assertEqual(plan["requests"], str(requests))
        self.assertEqual(worker_only_settings(plan["baseline"], "GPU-A,GPU-B"),
                         worker_only_settings(plan["candidate"], "GPU-A,GPU-B"))
        self.assertIn(str(model), launch_artifacts(plan["baseline"]))
        self.assertIn(str(model), launch_artifacts(plan["candidate"]))
        self.assertIn(str(module), launch_artifacts(plan["candidate"]))
        self.assertNotIn(str(module), launch_artifacts(plan["baseline"]))
        self.assertEqual(recipe_metadata(plan)["profile"], "test")
        self.assertEqual(len(plan["recipe"]["sha256"]), 64)
        self.assertIn({"name": "SP100_ENV__Q4E_SLOT_CTX", "source": "environment", "value": 8192}, plan["recipe"]["overrides"])
        self.assertIn({"name": "engine_options.concurrent_requests", "source": "command line", "value": 4},
                      plan["recipe"]["overrides"])
        self.assertNotIn("AMBIENT_SECRET", path.read_text())
        config_path = output / "baseline-run.json"
        config = json.loads(config_path.read_text())
        self.assertEqual(config["exe"], str(worker))
        self.assertEqual(config["args"], ["--native", "model with space.gguf", "--vision", "--batch", "4"])
        self.assertEqual(config["user_args"], ["--batch", "4"])
        self.assertEqual(config["vision"], saved["vision"])
        self.assertEqual(plan["baseline"]["env"]["Q4E_SLOT_CTX"], "8192")
        self.assertNotIn("Q4E_KV_MIN_CACHE", plan["baseline"]["env"] | config["env"])
        self.assertEqual(json.loads(base.read_text()), saved)
        self.assertEqual(config_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(workload_contract(plan, True), workload_contract(
            {key: value for key, value in plan.items() if key != "recipe"}, True))

    def test_q4e_native_uses_native_option_operands_and_context_environment(self):
        worker = self.executable(self.root / "discrete/q4e")
        options = argparse.Namespace(directory=self.root / "native", worker=worker, unified_worker=None)
        path = build_launch(options, ["--recipe", "qwen-4-35b-q4e", "--mode", "native",
                                      "--context", "8192", "--model", str(self.root / "model.gguf"),
                                      "--legacy-names", "--greedy", "12", "--prompts", "a file.json"],
                            {"Q4E_CTX": "4096"})
        plan = json.loads(path.read_text())
        self.assertEqual(plan["baseline"]["env"]["Q4E_CTX"], "8192")
        argv = plan["baseline"]["argv"]
        self.assertEqual(argv[0], str(worker))
        self.assertEqual(argv[argv.index("--greedy") + 1], "12")
        self.assertEqual(argv[argv.index("--prompts") + 1], "a file.json")

    def test_megla_diagnostics_rejected_and_supported_flags_translated(self):
        args = ["--recipe", "inkling-2-mini", "--mode", "native", "--model", "model.gguf",
                "--set", 'engine_options.binary_token_file="tokens.bin"']
        self.assertEqual(resolve_inputs(args, {})[4]["--tokens"], "tokens.bin")
        with self.assertRaisesRegex(ValueError, "cannot translate --num-passes"):
            resolve_inputs([*args, "--num-passes", "2"], {})
        with self.assertRaisesRegex(ValueError, "cannot translate sampler"):
            resolve_inputs([*args, "--sampler", "strata-inkling"], {})


    def test_megla_one_card_selects_native_worker_and_shared_adapter(self):
        worker = self.executable(self.root / "original/ink2_1c")
        dispatcher = self.executable(self.root / "unified/scream-p100")
        alias = dispatcher.with_name("ink2_1c")
        alias.symlink_to(dispatcher.name)
        dispatcher.with_name("scream-native.path").write_text(".\n")
        module = dispatcher.with_name("ink2_v1-one-card.so")
        module.write_text("test module")
        dispatcher.with_name("ink2_v1.so").write_text("unused two-card module")
        model = self.root / "model.gguf"
        model.touch()
        args = ["--recipe", "inkling-2-mini", "--model", str(model), "--context", "16384",
                "--set", "engine_options.inkling_cards=1"]
        output = self.root / "one-card"
        ambient = {"INK2_STRATA_SAMPLER": "1", "INK2_SAMPLING_DEFAULTS": '{"temperature":0.5}'}
        path = build_launch(argparse.Namespace(directory=output, worker=worker, unified_worker=alias), args, ambient)
        plan = json.loads(path.read_text())
        self.assertEqual(plan["baseline"]["env"]["INK2_STRATA_SAMPLER"], "0")
        self.assertEqual(plan["baseline"]["env"]["INK2_SAMPLING_DEFAULTS"], "{}")
        self.assertEqual(worker_only_settings(plan["baseline"], "GPU-A"),
                         worker_only_settings(plan["candidate"], "GPU-A"))
        config = json.loads((output / "baseline-run.json").read_text())
        self.assertNotIn("--inkling-cards", config["worker_args"])
        self.assertIn("16384", config["worker_args"])
        artifacts = launch_artifacts(plan["candidate"])
        self.assertIn(str(module), artifacts)
        self.assertNotIn(str(dispatcher.with_name("ink2_v1.so")), artifacts)
        wrong = self.executable(self.root / "second-discrete/ink2_1c")
        wrong.with_name("scream-native.path").write_text(".\n")
        wrong.with_name(module.name).write_bytes(module.read_bytes())
        with self.assertRaisesRegex(ValueError, "must select its installed dispatcher and native module"):
            build_launch(argparse.Namespace(directory=self.root / "bad-pair", worker=worker, unified_worker=wrong), args, {})
        with self.assertRaisesRegex(ValueError, "2 card"):
            build_launch(argparse.Namespace(directory=self.root / "two-card", worker=worker, unified_worker=None),
                         args[:-2], {})

    def test_report_only_accepts_safe_override_values(self):
        entry = {"source": "environment", "name": "API_TOKEN", "value": 123456}
        with self.assertRaisesRegex(ValueError, "allowed only for non-sensitive"):
            recipe_metadata({"recipe": {"profile": "test", "overrides": [entry]}})
        entry.pop("value")
        self.assertEqual(recipe_metadata({"recipe": {"profile": "test", "overrides": [entry]}})["overrides"], [entry])

    def test_credentials_from_environment_are_not_copied_into_qualification_files(self):
        worker = self.executable(self.root / "original/q4e")
        output = self.root / "qualification"
        options = argparse.Namespace(directory=output, worker=worker, unified_worker=None)
        args = ["--recipe", "qwen-4-35b-q4e", "--mode", "native", "--model", "model.gguf",
                "--set", 'engine_options.q4e_prompt_file="prompts.json"']
        path = build_launch(options, args, {"API_TOKEN": "PRIVATE_AMBIENT"})
        self.assertNotIn("PRIVATE_AMBIENT", path.read_text())
        with self.assertRaisesRegex(ValueError, "cannot persist inline credential"):
            build_launch(argparse.Namespace(directory=self.root / "bad", worker=worker, unified_worker=None),
                         [*args, "--set", 'env.api_token="PRIVATE_INLINE"'], {})
        self.assertFalse((self.root / "bad").exists())
        for override in ('env.aws_secret_access_key="PRIVATE_INLINE"',
                         'env.api_token_value="PRIVATE_INLINE"',
                         'env.database_url="postgres://user:password@host/db"'):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, "cannot persist"):
                    build_launch(argparse.Namespace(directory=self.root / "bad", worker=worker, unified_worker=None),
                                 [*args, "--set", override], {})
                self.assertFalse((self.root / "bad").exists())


    def test_service_credentials_are_not_persisted(self):
        reject_credentials({"argv": ["--no-api-key", "--port", "18088"]})
        with self.assertRaisesRegex(ValueError, "inline credential flag"):
            reject_credentials({"argv": ["--api-key=PRIVATE_INLINE"]})
        for key in ("STRATA_API_KEY", "STRATA_OWNER_ATTEST_KEY", "STRATA_TELEMETRY_KEY"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "cannot persist"):
                reject_credentials({"env": {key: "PRIVATE_INLINE"}})

    def test_portable_native_runs_standalone_line_protocol(self):
        worker = self.executable(self.root / "q4e")
        worker.write_text("#!/bin/sh\n"
                          '[ "$1" = "--native" ] && [ "$3" = "--serve" ] || exit 4\n'
                          "printf 'READY\\n'\n"
                          "read request\n"
                          "printf 'T 23\\nDONE 1 2 1 1 length\\n'\n")
        prompts = self.document("prompts.json", [[1, 2]])
        output = self.root / "portable"
        options = argparse.Namespace(directory=output, worker=worker, unified_worker=None)
        path = build_launch(options, ["--profile", "qwen-4-35b-q4e", "--mode", "native", "--model", "model.gguf",
                                      "--set", f"engine_options.prompt_file={json.dumps(str(prompts))}"], {})
        plan = json.loads(path.read_text())["baseline"]
        result = subprocess.run(plan["argv"], cwd=plan["cwd"], env={**os.environ, **plan["env"]},
                                check=True, capture_output=True, text=True, timeout=5)
        self.assertEqual(json.loads(result.stdout), [[23]])
