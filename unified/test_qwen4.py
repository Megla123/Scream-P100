"""Verify configured Qwen 4 launch contracts without loading model weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from config import child_environment, resolve
from scream import engine_options


class Qwen4ConfigurationTest(unittest.TestCase):
    def test_canonical_environment_and_legacy_gate(self):
        environ = {"Q4E_SLOT_CTX": "4096", "Q4E_PF": "0", "SP100_ENV__Q4E_SLOT_CTX": "8192"}
        doc = {"profile": "qwen-4-35b-q4e"}
        settings, controls = resolve(doc, {}, environ)
        environment = child_environment(settings, controls, environ, {})
        self.assertEqual(environment["Q4E_SLOT_CTX"], "8192")
        self.assertNotIn("Q4E_PF", environment)
        settings, controls = resolve(doc, {"legacy_names": True, "legacy_name_precedence": "legacy"}, environ)
        environment = child_environment(settings, controls, environ, {})
        self.assertEqual(environment["Q4E_SLOT_CTX"], "4096")
        self.assertEqual(environment["Q4E_PF"], "0")
        with self.assertRaisesRegex(ValueError, r"use env.q4e_slot_ctx"):
            resolve({**doc, "settings": {"env": {"Q4E_SLOT_CTX": 8192}}}, {}, {})

    def test_native_q4e_uses_prompt_file_flags(self):
        settings, _ = resolve({"profile": "qwen-4-35b-q4e", "settings": {
            "mode": "native", "model": "/data/first.gguf", "context": 8192,
            "engine_options": {"prompts": "/data/prompts.json", "greedy": 8},
        }}, {}, {})
        self.assertEqual(engine_options(settings), {
            "--model": "/data/first.gguf", "--prompts": "/data/prompts.json", "--greedy": 8,
        })

    def test_qwen4_adapter_gets_same_contract_with_unified_worker(self):
        for profile, worker in (("qwen-4-35b-q4e", "q4e"), ("qwen-4-35b-split", "strata-split-2")):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "bin").mkdir()
                (root / "bin" / worker).symlink_to(sys.executable)
                server = root / "serve"
                server.mkdir()
                (server / "server.py").write_text(
                    "from pathlib import Path\nimport json, os, sys\n"
                    "cfg = json.loads(Path(sys.argv[sys.argv.index('--config') + 1]).read_text())\n"
                    "print(json.dumps([cfg, {key: os.environ.get(key) for key in ('Q4E_SLOT_CTX', 'FNX_ROWS_W')}]))\n")
                run = root / "run.json"
                vision = {"exe": "/encoder", "mmproj": "/data/mmproj.gguf", "model": "/data/first.gguf", "gpu": True}
                run.write_text(json.dumps({
                    "family": "qwen4", "tokenizer": "/data/tokenizer", "gpu": "0,1",
                    "exe": "/original/" + worker, "args": ["--native", "/data/first.gguf", "--batch", "2"],
                    "env": {"Q4E_SLOT_CTX": "4096"} if worker == "q4e" else {"FNX_ROWS_W": "1"},
                    **({"vision": vision} if worker == "q4e" else {}),
                }))
                args = [
                    sys.executable, str(Path(__file__).with_name("scream.py")), "--profile", profile,
                    "--binary", str(root / "scream-p100"), "--strata-config", str(run),
                    "--server-directory", str(root), "--set", "engine_options.concurrent_requests=4",
                ]
                (root / "scream-p100").symlink_to(sys.executable)
                if worker == "q4e":
                    args += ["--set", "env.q4e_slot_ctx=8192", "--vision-residency", "on-demand",
                             "--set", "engine_options.vision=true"]
                result = subprocess.run(args, env={**os.environ, "XDG_STATE_HOME": str(root / "state")},
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual, inherited = json.loads(result.stdout)
                self.assertEqual(Path(actual["exe"]), root / "bin" / worker)
                self.assertEqual(actual["family"], "qwen4")
                self.assertEqual(actual["gpu"], "0,1")
                expected = ["--native", "/data/first.gguf"]
                if worker == "q4e":
                    expected.append("--vision")
                    self.assertEqual(actual["vision"], vision)
                    self.assertIn("q4e (serve) does not use vision_residency", result.stderr)
                expected.extend(["--batch", "4"])
                self.assertEqual(actual["args"], expected)
                key = "Q4E_SLOT_CTX" if worker == "q4e" else "FNX_ROWS_W"
                self.assertEqual(actual["env"].get(key, inherited[key]), "8192" if worker == "q4e" else "1")
