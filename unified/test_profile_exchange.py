from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from config import resolve
import scream


LAUNCHER = Path(__file__).with_name("scream.py").resolve()
MEGLA_SERVER = LAUNCHER.parent.parent / "engine-inkling2" / "serve" / "ink2_server.py"


class ProfileExchangeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def invoke(self, *args, check=True, **environment):
        env = {key: value for key, value in os.environ.items() if not key.startswith(("SP100_", "SCREAM_"))}
        return subprocess.run([sys.executable, LAUNCHER, *args], env={**env, **environment},
                              capture_output=True, text=True, check=check, timeout=15)

    def put(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_export_file_settings_and_import_a_nested_delta(self):
        source = self.put("source.json", {
            "profile": "site", "environment_precedence": "environment", "settings": {"host": "0.0.0.0"},
            "profiles": {
                "default": {"settings": {"port": 8081}},
                "base": {"extends": "inkling-2-mini-strata", "settings": {"context": 32768,
                         "strata_settings": {"vision": {"model": "vocab.gguf", "mmproj": "old.gguf"}}}},
                "site": {"extends": "base", "settings": {"context": 65536,
                         "strata_settings": {"vision": {"mmproj": "new.gguf"}}, "env": {"FEATURE": None}}},
            },
        })
        exported = self.root / "site.json"
        self.invoke("--cookbook", source, "--export-recipe", exported, SP100_CONTEXT="8192")
        data = json.loads(exported.read_text())
        pillow = data.pop("ingredients")["prerequisites"]["pillow"]
        self.assertIs(pillow["required"], False)
        self.assertEqual(data, {"version": 1, "profile": "site", "settings": {
            "backend": "strata-inkling", "host": "0.0.0.0", "port": 8081, "context": 65536, "vision_residency": "auto",
            "strata_settings": {"vision": {"model": "vocab.gguf", "mmproj": "new.gguf"}}, "env": {"FEATURE": None},
        }})
        self.assertEqual(exported.stat().st_mode & 0o777, 0o600)

        target = self.put("destination.json", {"settings": {"host": "0.0.0.0"}, "profiles": {
            "default": {"settings": {"port": 8081}},
            "parent": {"extends": "inkling-2-mini-strata", "settings": {"context": 32768, "env": {"FEATURE": "on"},
                       "strata_settings": {"vision": {"model": "vocab.gguf", "mmproj": "old.gguf", "gpu": True}}}},
        }})
        self.invoke("--cookbook", target, "--recipe", "new-site", "--import-recipe", exported, "--parent-recipe", "parent")
        self.assertEqual(json.loads(target.read_text())["profiles"]["new-site"], {"extends": "parent", "settings": {
            "context": 65536, "strata_settings": {"vision": {"mmproj": "new.gguf"}}, "env": {"FEATURE": None},
        }})
        settings = json.loads(self.invoke("--cookbook", target, "--recipe", "new-site", "--print-settings").stdout)["settings"]
        self.assertEqual(settings["port"], 8081)
        self.assertEqual(settings["strata_settings"]["vision"], {"model": "vocab.gguf", "mmproj": "new.gguf", "gpu": True})
        self.assertIsNone(settings["env"]["FEATURE"])

    def test_create_recipe_uses_resolved_precedence_and_imports_without_overrides(self):
        cookbook = self.put("snapshot-source.json", {
            "profile": "site", "settings": {"port": 8081, "env": {"FEATURE": "cookbook"}},
            "profiles": {
                "parent": {
                    "ingredients": {"model": {"file": "parent.gguf", "reference": "revision-a"}},
                    "settings": {"backend": "strata-inkling", "context": 16384, "sampling": {"top_k": 5}},
                },
                "site": {"extends": "parent", "settings": {"context": 32768}},
            },
        })
        environment = {"SP100_CONTEXT": "65536", "SP100_PORT": "9000", "SP100_ENV__FEATURE": "environment"}
        for precedence, context, feature in (("config", 32768, "cookbook"), ("environment", 65536, "environment")):
            with self.subTest(precedence=precedence):
                recipe = self.root / f"snapshot-{precedence}.json"
                self.invoke("--cookbook", cookbook, "--create-recipe", recipe, "--environment-precedence", precedence,
                            "--port", "9010", "--model", "override.gguf", **environment)
                data = json.loads(recipe.read_text())
                self.assertEqual(data["profile"], "site")
                settings = data["settings"]
                self.assertEqual(settings["context"], context)
                self.assertEqual(settings["port"], 9010)
                self.assertEqual(settings["host"], "127.0.0.1")
                self.assertEqual(settings["env"]["FEATURE"], feature)
                self.assertEqual(settings["sampling"], {"top_k": 5})
                self.assertEqual(data["ingredients"]["model"], {"file": "parent.gguf", "reference": "revision-a"})
                self.assertEqual(settings["model"], "override.gguf")
                self.assertEqual(recipe.stat().st_mode & 0o777, 0o600)
                restored = self.root / f"restored-{precedence}.json"
                self.invoke("--cookbook", restored, "--import-recipe", recipe)
                output = self.invoke("--cookbook", restored, "--recipe", "site", "--print-settings")
                resolved = json.loads(output.stdout)
                self.assertEqual(resolved["settings"], settings)
                self.assertEqual(resolved["ingredients"], data["ingredients"])

    def test_create_recipe_preserves_recognized_legacy_ssd_settings(self):
        recipe = self.root / "ssd-recipe.json"
        self.invoke("--backend", "strata-split", "--legacy-names", "--create-recipe", recipe,
                    FNX_SSD_EXPERTS="1", FNX_SSD_RAM_GIB="9.5", FNX_UNRELATED="private")
        env = json.loads(recipe.read_text())["settings"]["env"]
        self.assertEqual(env["FNX_SSD_EXPERTS"], "1")
        self.assertEqual(env["FNX_SSD_RAM_GIB"], "9.5")
        self.assertNotIn("FNX_UNRELATED", env)
        cookbook = self.root / "ssd-cookbook.json"
        self.invoke("--cookbook", cookbook, "--import-recipe", recipe, "--recipe", "active")
        resolved = self.invoke("--cookbook", cookbook, "--recipe", "active", "--print-settings")
        self.assertEqual(json.loads(resolved.stdout)["settings"]["env"], env)

    def test_create_recipe_round_trips_legacy_megla_server_environment(self):
        recipe = self.root / "megla-snapshot.json"
        self.invoke("--legacy-names", "--backend", "ink2_v1", "--inkling-cards", "2", "--create-recipe", recipe,
                    INK2_OA_LOOKUP="31", INK2_FORCE_TEMP="0.3", INK2_JSON_SCHEMA="0",
                    INK2_CKPT_MB="123", INK2_D2_ROWS="6", INK2_PICTURES="0",
                    INK2_1C_EXP_MB="2048", INK2_1C_Q8_FP4="1", INK2_1C_STAGE_MB="64",
                    INK2_UNRELATED="private")
        expected = {"INK2_OA_LOOKUP": "31", "INK2_FORCE_TEMP": "0.3", "INK2_JSON_SCHEMA": "0",
                    "INK2_CKPT_MB": "123", "INK2_D2_ROWS": "6", "INK2_PICTURES": "0",
                    "INK2_1C_EXP_MB": "2048", "INK2_1C_Q8_FP4": "1"}
        env = json.loads(recipe.read_text())["settings"]["env"]
        self.assertEqual({key: env[key] for key in expected}, expected)
        self.assertNotIn("INK2_UNRELATED", env)
        self.assertNotIn("INK2_1C_STAGE_MB", env)
        cookbook = self.root / "megla-cookbook.json"
        self.invoke("--cookbook", cookbook, "--import-recipe", recipe, "--recipe", "active")
        resolved = self.invoke("--cookbook", cookbook, "--recipe", "active", "--print-settings")
        self.assertEqual(json.loads(resolved.stdout)["settings"]["env"], env)

    def test_create_recipe_excludes_credentials_and_unrelated_environment(self):
        cookbook = self.put("credential-settings.json", {"profile": "site", "profiles": {"site": {
            "ingredients": {
                "model": {"file": "model.gguf", "source": {
                    "url": "https://user:fixture-a@example.test/weights?access_token=fixture-b&revision=main",
                }},
                "services": {"notifications": {"run": [
                    "curl -H 'Authorization: Bearer fixture-h' https://example.test",
                    "curl -u 'user:fixture-l' https://example.test",
                    "curl -H 'Cookie: sid=fixture-m' https://example.test",
                    "curl --proxy-user=user:fixture-n https://example.test",
                    "curl --cookie 'sid=fixture-o' https://example.test",
                    "curl -fsSu 'user:fixture-p' https://example.test",
                    "'curl' -u 'user:fixture-q' https://example.test",
                    "curl " + chr(92) + "\n --user 'user:fixture-r' https://example.test",
                    "curl -d '&' -u user:fixture-s https://example.test",
                    "curl -H 'X-Client-Secret: fixture-t' https://example.test",
                    "curl -fsS https://example.test/health",
                    "curl -XPUT https://example.test",
                    "curl -Aubuntu https://example.test",
                ]}},
            },
            "settings": {"backend": "strata", "server_options": {"api_key": "fixture-c", "no_api_key": False},
                         "strata_settings": {"telemetry_read_key": "fixture-d", "model_name": "local",
                             "mcp_servers": {"example": {"url": "https://example.test/mcp", "headers": {
                                 "Cookie": "fixture-j", "X-Session-Token": "fixture-k",
                             }}}},
                         "env": {"STRATA_API_KEY": "fixture-e", "FEATURE": "on"}},
        }}})
        recipe = self.root / "credential-snapshot.json"
        self.invoke("--config", cookbook, "--create-recipe", recipe, SP100_ENV__HUGGING_FACE_ACCESS_TOKEN="fixture-f",
                    UNRELATED_PROCESS_VALUE="fixture-g", SP100_ENV__GITHUB_TOKEN="fixture-i")
        serialized = recipe.read_text()
        self.assertNotIn("fixture-", serialized)
        self.assertNotIn("UNRELATED_PROCESS_VALUE", serialized)
        data = json.loads(serialized)
        self.assertEqual(data["settings"]["env"], {"FEATURE": "on"})
        self.assertEqual(data["settings"]["server_options"], {"--no-api-key": False})
        self.assertEqual(data["settings"]["strata_settings"], {
            "model_name": "local", "mcp_servers": {"example": {"url": "https://example.test/mcp"}},
        })
        self.assertEqual(data["ingredients"]["model"]["source"]["url"], "https://example.test/weights?revision=main")
        self.assertEqual(data["ingredients"]["services"]["notifications"]["run"], [
            *["<redacted>"] * 10, "curl -fsS https://example.test/health",
            "curl -XPUT https://example.test", "curl -Aubuntu https://example.test",
        ])

        result = self.invoke("--create-recipe", recipe, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(recipe.read_text(), serialized)
        result = self.invoke("--create-recipe", self.root / "unused.json", "--print-settings", check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--create-recipe", result.stderr)

    def test_megla_active_recipe_keeps_resolved_drafter_after_import(self):
        (self.root / scream.MEGLA_MODEL).touch()
        dspark = self.root / scream.MEGLA_DRAFT
        dspark.touch()
        dflash = self.root / scream.MEGLA_DFLASH
        cookbook = self.put("launch.json", {"settings": {"backend": "ink2_v1", "data_dir": str(self.root),
                                                          "server_python": sys.executable}})
        for name, expected in (("dspark", dspark), ("dflash2", dflash), ("off", None)):
            with self.subTest(drafter=name):
                overrides = {"inkling_drafter": "off"} if expected is None else {}
                settings, controls = resolve(json.loads(cookbook.read_text()), overrides, {})
                captured = self.root / (name + ".json")

                @contextmanager
                def process(command, env, **kwargs):
                    class Exited:
                        pid = 7
                        returncode = 0

                        def poll(self):
                            return self.returncode

                    if "--serve" in command:
                        socket = Path(command[command.index("--serve") + 1])
                        captured.write_bytes(socket.with_name("recipe.json").read_bytes())
                    yield Exited()

                with patch.object(scream, "process", process), patch.object(Path, "is_socket", return_value=True):
                    scream.serve_megla(settings, "binary", scream.engine_options(settings), {}, controls)

                dflash.touch()
                restored = self.root / (name + "-cookbook.json")
                imported = self.invoke("--cookbook", restored, "--import-recipe", captured, "--recipe", "active", check=False)
                self.assertEqual(imported.returncode, 0, imported.stderr)
                result = self.invoke("--cookbook", restored, "--recipe", "active", "--print-settings")
                active = json.loads(result.stdout)["settings"]
                worker = scream.megla_worker_options(active, scream.engine_options(active), self.root)
                self.assertEqual(worker.get("--mtp"), str(expected) if expected else None)
                if expected == dflash:
                    self.assertEqual(active["env"]["INK2_D2_QMIN"], "0.7")
                elif expected == dspark:
                    self.assertIn("--draft-vocab", active["engine_options"])

    def test_megla_active_recipe_is_served_only_to_loopback(self):
        recipe = self.root / "recipe.json"
        self.invoke("--recipe", "inkling-2-mini", "--create-recipe", recipe, "--port", "0")
        (self.root / "gguf.py").write_text(
            """from types import SimpleNamespace
class GGUFReader:
    def __init__(self, _):
        tokens = [b"<|content_thinking|>", b"<|content_text|>", b"<|message_model|>",
                  b"<|content_invoke_tool_json|>", b"<|end_message|>", b"<|unused_200054|>"]
        self.fields = {"tokenizer.ggml.tokens": SimpleNamespace(parts=tokens, data=range(len(tokens)))}
""", encoding="utf-8")
        fixture = """
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import runpy
import sys
from threading import Thread

server, model_stub, recipe = sys.argv[1:]
sys.path.insert(0, str(Path(server).parent))
sys.argv = [server, "--port", "0", "--sock", "unused", "--model", "fixture.gguf",
            "--tokenizer", "unused", "--gguf-py", model_stub, "--active-recipe-file", recipe]
handler = runpy.run_path(server)["H"]

class TestServer(ThreadingHTTPServer):
    remote = False

    def finish_request(self, request, client):
        super().finish_request(request, ("192.0.2.1", client[1]) if self.remote else client)

with TestServer(("127.0.0.1", 0), handler) as service:
    thread = Thread(target=service.serve_forever)
    thread.start()
    try:
        for remote in (False, True):
            service.remote = remote
            conn = HTTPConnection("127.0.0.1", service.server_address[1], timeout=2)
            try:
                conn.request("GET", "/v1/recipe")
                reply = conn.getresponse()
                body = json.load(reply)
                assert reply.getheader("Cache-Control") == "no-store"
                assert reply.status == (404 if remote else 200)
                if not remote:
                    expected = json.loads(Path(recipe).read_text())
                    expected["settings"]["port"] = service.server_address[1]
                    assert body == expected
            finally:
                conn.close()
    finally:
        service.shutdown()
        thread.join()
"""
        completed = subprocess.run([sys.executable, "-c", fixture, MEGLA_SERVER, self.root, recipe],
                                   text=True, capture_output=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_equal_value_is_retained_when_its_layer_changes_precedence(self):
        target = self.put("cookbook.json", {"profiles": {"parent": {
            "extends": "inkling-2-mini-strata", "settings": {"sampling": {"temperature": 0.3, "top_k": 5}},
        }}})
        exported = self.put("sample.json", {"version": 1, "profile": "sample", "settings": {
            "sampling": {"temperature": 0.3, "top_k": 5},
            "strata_settings": {"sampling": {"temperature": 0.6}},
        }})
        self.invoke("--config", target, "--import-profile", exported, "--parent-profile", "parent")
        settings = json.loads(target.read_text())["profiles"]["sample"]["settings"]
        self.assertEqual(settings, {"sampling": {"temperature": 0.3}, "strata_settings": {"sampling": {"temperature": 0.6}}})
        applied = json.loads(self.invoke("--config", target, "--profile", "sample", "--print-settings").stdout)
        self.assertEqual(applied["settings"]["sampling"], {"temperature": 0.3, "top_k": 5})

    def test_ingredients_export_and_import_keep_the_model_alias_and_parent_delta(self):
        source = self.put("source.json", {"profile": "site", "profiles": {"site": {"ingredients": {
            "model": {"file": "new.gguf", "source": {"repository": "host/org/weights", "revision": "new"}},
            "prerequisites": {"guard": {"required": True, "run": ["guard"]}},
            "services": {"fan": None},
        }}}})
        exported = self.root / "recipe.json"
        self.invoke("--cookbook", source, "--export-recipe", exported, SP100_MODEL="ambient.gguf")
        data = json.loads(exported.read_text())
        self.assertNotIn("model", data["settings"])
        self.assertEqual(data["ingredients"]["model"]["file"], "new.gguf")

        target = self.put("target.json", {"profiles": {"parent": {"ingredients": {
            "model": {"file": "old.gguf", "source": {"repository": "host/org/weights", "revision": "old"}},
            "services": {"fan": {"run": ["fan"]}, "notify": {"run": ["notify"]}},
        }}}})
        self.invoke("--cookbook", target, "--import-recipe", exported, "--parent-recipe", "parent")
        saved = json.loads(target.read_text())["profiles"]["site"]
        self.assertEqual(saved["ingredients"], {
            "model": {"file": "new.gguf", "source": {"revision": "new"}},
            "prerequisites": {"guard": {"required": True, "run": ["guard"]}},
            "services": {"fan": None},
        })
        self.assertNotIn("model", saved["settings"])
        result = json.loads(self.invoke("--cookbook", target, "--recipe", "site", "--print-settings").stdout)
        self.assertEqual(result["settings"]["model"], "new.gguf")
        self.assertEqual(result["ingredients"]["model"], data["ingredients"]["model"])
        self.assertEqual(result["ingredients"]["services"]["notify"], {"run": ["notify"]})

    def test_ingredients_import_retains_a_canonical_model_that_masks_the_alias(self):
        exported = self.put("sample.json", {"version": 1, "profile": "sample", "settings": {"model": "live.gguf"},
                                                "ingredients": {"model": {"file": "reference.gguf"}}})
        target = self.put("target.json", {"profiles": {"parent": {"settings": {"model": "live.gguf"}}}})
        self.invoke("--config", target, "--import-profile", exported, "--parent-profile", "parent")
        result = json.loads(self.invoke("--config", target, "--profile", "sample", "--print-settings").stdout)
        self.assertEqual(result["settings"]["model"], "live.gguf")
        self.assertEqual(result["ingredients"]["model"]["file"], "reference.gguf")

    def test_invalid_exchange_leaves_existing_files_intact(self):
        target = self.put("cookbook.json", {"profiles": {"local": {"settings": {"port": 8888}}}})
        prior = target.read_bytes()
        exported = self.put("sample.json", {"version": 1, "profile": "local", "settings": {"port": 9000}})
        for args, message in (
            (("--import-profile", exported), "already exists"),
            (("--import-profile", exported, "--profile", "new", "--parent-profile", "missing"), "unknown profile"),
            (("--import-profile", exported, "--profile", "new", "--parent-profile", "new"), "its own parent"),
            (("--export-profile", target, "--profile", "local"), "File exists"),
        ):
            with self.subTest(args=args):
                result = self.invoke("--config", target, *args, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertEqual(target.read_bytes(), prior)

    def test_concurrent_imports_create_and_update_a_cookbook(self):
        target = self.root / "cookbook.json"
        exported = self.put("sample.json", {"version": 1, "profile": "sample", "settings": {"port": 9000}})
        with ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(self.invoke, "--cookbook", target, "--import-recipe", exported, "--recipe", name)
                    for name in ("first", "second")]
            for job in jobs:
                job.result()
        profiles = json.loads(target.read_text())["profiles"]
        self.assertEqual(profiles, dict.fromkeys(("first", "second"), {"settings": {"port": 9000}}))

    def test_builtin_can_be_exported_to_stdout(self):
        cookbook = self.put("cookbook.json", {"profiles": {"default": {"settings": {"port": 9000}}}})
        output = self.invoke("--cookbook", cookbook, "--recipe", "inkling-2-mini-strata",
                             "--ignore-default-recipe", "--export-profile", "-")
        exported = json.loads(output.stdout)
        pillow = exported.pop("ingredients")["prerequisites"]["pillow"]
        self.assertIs(pillow["required"], False)
        self.assertIn("server_python", pillow["description"])
        self.assertEqual(exported, {"version": 1, "profile": "inkling-2-mini-strata",
                                    "settings": {"backend": "strata-inkling"}})

    def test_one_card_export_uses_portable_settings(self):
        cookbook = self.put("one-card.json", {"settings": {"env": {"ink2_1c_cache_mb": 768}}})
        output = self.invoke("--cookbook", cookbook, "--profile", "inkling-2-mini-one-card", "--export-profile", "-")
        settings = json.loads(output.stdout)["settings"]
        self.assertEqual(settings["inkling_cards"], 1)
        self.assertEqual(settings["env"], {"INK2_1C_CACHE_MB": 768})
