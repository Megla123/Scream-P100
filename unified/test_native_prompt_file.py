"""Exercise configured native prompting with each worker's protocol."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from config import arguments, resolve
from native_prompt_file import read_prompts
from worker_option_names import translate_options


class NativePromptFileTest(unittest.TestCase):
    def test_portable_prompt_and_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            worker.write_text(
                f"#!{sys.executable}\n"
                "from pathlib import Path\n"
                "import struct, sys\n"
                "backend = sys.argv[2]\n"
                "if backend == 'ink2_v1':\n"
                "    path = Path(sys.argv[sys.argv.index('--tokens') + 1])\n"
                "    assert struct.unpack('<3i', path.read_bytes()) == (2, 5, 6)\n"
                "    assert sys.argv[sys.argv.index('--gen') + 1] == '2'\n"
                "    print('pisanje 2 zetonov v 0.001 s (1000.00 tok/s): 7 8')\n"
                "else:\n"
                "    assert '--native' in sys.argv and '--serve' in sys.argv\n"
                "    print('READY 1024', flush=True)\n"
                "    for line in sys.stdin:\n"
                "        assert line.strip() == 'GEN 2 5,6'\n"
                "        print('T 7\\nT 8\\nDONE 2 2 0.1 0.1 length 0 0 0', flush=True)\n")
            worker.chmod(0o755)
            prompt = root / "prompts.json"
            prompt.write_text("[[5,6],[5,6]]")
            for backend in ("ink2_v1", "strata-inkling", "strata", "strata-split", "q4e"):
                with self.subTest(backend=backend):
                    output = root / f"{backend}.json"
                    command = [sys.executable, str(Path(__file__).with_name("scream.py")), "--backend", backend,
                               "--mode", "native", "--model", "model.gguf", "--binary", str(worker),
                               "--engine-options", json.dumps({"prompt_file": str(prompt), "max_new_tokens": 2,
                                                               "token_output_file": str(output)})]
                    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(output.read_text()), [[7, 8], [7, 8]])

    def test_aliases_are_backend_specific_and_require_legacy_mode(self):
        cases = [
            ("ink2_v1", {"--gen": 9, "--dump": "layers", "--mtp": "draft.gguf"},
             {"--gen": 9, "--dump": "layers", "--mtp": "draft.gguf"}),
            ("strata-inkling", {"--slots": 4, "--kv-dtype": "fp8", "--gen": 8, "--vision": "vision.pack"},
             {"--parallel": 4, "--kv": "fp8", "--gen": 8, "--vision": "vision.pack"}),
            ("strata", {"--batch": 2, "--greedy": True, "--mtp-draft-vocab": "draft.bin"},
             {"--batch": 2, "--greedy": True, "--mtp-draft-vocab": "draft.bin"}),
            ("strata-split", {"--batch": 4, "--mtp": "mtp"},
             {"--batch": 4, "--mtp": "mtp"}),
            ("q4e", {"--greedy": 7, "--dump": "trace", "--prompts": "input.json"},
             {"--greedy": 7, "--dump": "trace", "--prompts": "input.json"}),
        ]
        profiles = {
            "ink2_v1": ("inkling-2-mini",),
            "strata-inkling": ("inkling-2-mini-strata",),
            "strata": ("qwen-flash-next-3.8-strata",),
            "strata-split": ("qwen-flash-next-3.8", "qwen-4-35b-split"),
            "q4e": ("qwen-4-35b-q4e",),
        }
        for backend, options, expected in cases:
            for profile in profiles[backend]:
                with self.subTest(profile=profile):
                    document = {"profile": profile, "settings": {"engine_options": options}}
                    with self.assertRaisesRegex(ValueError, "legacy name"):
                        resolve(document, {}, {}, unified_names=True)
                    settings, _ = resolve(document, {"legacy_names": True}, {}, unified_names=True)
                    self.assertEqual(translate_options(settings["engine_options"], backend), expected)

    def test_canonical_and_legacy_options_merge_by_layer(self):
        document = {"legacy_names": True, "settings": {
            "backend": "q4e", "engine_options": {"concurrent_requests": 2},
        }}
        settings, _ = resolve(document, {"engine_options": {"--batch": 4}}, {}, unified_names=True)
        self.assertEqual(settings["engine_options"], {"--concurrent-requests": 4})
        document["settings"]["engine_options"]["batch"] = 3
        settings, _ = resolve(document, {}, {}, unified_names=True)
        self.assertEqual(settings["engine_options"], {"--concurrent-requests": 2})
        settings, _ = resolve(document, {"legacy_name_precedence": "legacy"}, {}, unified_names=True)
        self.assertEqual(settings["engine_options"], {"--concurrent-requests": 3})

    def test_higher_priority_adapter_args_override_a_canonical_vision_pack(self):
        document = {"settings": {"backend": "strata-inkling", "engine_options": {"vision_pack": "old.pack"}}}
        settings, _ = resolve(document, {"strata_settings": {"user_args": ["--vision", "new.pack"]}}, {},
                              unified_names=True)
        self.assertEqual(translate_options(settings["engine_options"], "strata-inkling"),
                         {"--vision": ["new.pack"]})


    def test_bare_greedy_flags_keep_the_worker_operand_shape(self):
        for backend, tail, expected in (
            ("q4e", ["--greedy", "7"], {"--max-new-tokens": ["7"]}),
            ("strata", ["--greedy"], {"--greedy-decoding": True}),
        ):
            with self.subTest(backend=backend):
                _, doc, cli, _ = arguments(["--backend", backend, "--legacy-names", *tail], {})
                settings, _ = resolve(doc, cli, {}, unified_names=True)
                self.assertEqual(settings["engine_options"], expected)

    def test_kv_format_alias_is_gated(self):
        document = {"settings": {"backend": "strata-inkling",
                                 "engine_options": {"kv_cache_format": "f16"}}}
        with self.assertRaisesRegex(ValueError, "legacy KV format"):
            resolve(document, {}, {}, unified_names=True)
        settings, _ = resolve(document, {"legacy_names": True}, {}, unified_names=True)
        self.assertEqual(settings["engine_options"], {"--kv-cache-format": "fp16"})

    def test_prompt_validation_rejects_boolean_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "prompts.json"
            prompt.write_text("[[true]]")
            with self.assertRaisesRegex(ValueError, "32-bit token IDs"):
                read_prompts(prompt)
