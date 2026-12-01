import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Thread
import unittest

from runtime_settings import configured_reserves, read_state, RuntimeSettings, STARTUP_FIELDS, startup_layer, state_path


BUILD_WORKER = Path(os.environ.get(
    "SCREAM_TEST_WORKER", Path(__file__).resolve().parents[1] / "build-unified/scream-p100"))
ADAPTER_RECORD = BUILD_WORKER.with_name("strata-terminal.path")
STAGED = (ADAPTER_RECORD.parent / ADAPTER_RECORD.read_text(encoding="utf-8").strip()
          if ADAPTER_RECORD.is_file() else BUILD_WORKER.parent / "unified/strata-terminal")


class RuntimeSettingsTest(unittest.TestCase):
    def test_queued_settings_do_not_change_prior_requests(self):
        settings = RuntimeSettings({}, {"path": None, "state": {"next_start": {}, "shared": {"temperature": 0.2}}}, dict)
        with settings.request():
            settings.queue_shared({"temperature": 0.6})
            self.assertTrue(settings.shared_status()["pending"])
            self.assertEqual(settings.shared()["temperature"], 0.2)
            with settings.request():
                self.assertEqual(settings.shared()["temperature"], 0.6)
                settings.complete()
                self.assertFalse(settings.shared_status()["pending"])
            self.assertEqual(settings.shared()["temperature"], 0.2)
        self.assertEqual(settings.shared()["temperature"], 0.6)

    def test_active_recipe_uses_applied_shared_defaults_only(self):
        recipe = {"version": 1, "profile": "site", "settings": {"port": 8080, "sampling": {"temperature": 0.7}}}
        config = {"shared_defaults": {"temperature": 0.2}}
        state = {"next_start": {}, "shared": None}
        settings = RuntimeSettings(config, {"path": None, "state": state, "active_recipe": recipe}, dict)

        def active():
            return settings.active_recipe()["settings"]["strata_settings"]["shared_defaults"]

        self.assertEqual(active(), {"temperature": 0.2})
        settings.queue_shared({"temperature": 0.6})
        with settings.request():
            self.assertEqual(active(), {"temperature": 0.2})
            self.assertEqual(settings.shared()["temperature"], 0.6)
        self.assertEqual(active(), {"temperature": 0.2})
        with settings.request():
            settings.complete()
        self.assertEqual(active(), {"temperature": 0.6})
        cleared = RuntimeSettings(config, {"path": None, "state": {**state, "shared": {}},
                                          "active_recipe": recipe}, dict)
        self.assertEqual(cleared.active_recipe()["settings"]["strata_settings"]["shared_defaults"], {})
        self.assertNotIn("strata_settings", recipe["settings"])

    def test_active_recipe_publishes_completed_snapshot_while_newer_update_waits(self):
        recipe = {"settings": {}}
        state = {"shared": {"temperature": 0.2}}
        settings = RuntimeSettings({}, {"path": None, "state": state, "active_recipe": recipe}, dict)

        def applied_temperature():
            return settings.active_recipe()["settings"]["strata_settings"]["shared_defaults"]["temperature"]

        settings.queue_shared({"temperature": 0.6})
        with settings.request():
            settings.queue_shared({"temperature": 0.9})
            settings.complete()
            self.assertEqual(applied_temperature(), 0.6)
            self.assertTrue(settings.shared_status()["pending"])
            with settings.request():
                settings.complete()
            settings.complete()  # An older in-flight request may also finish later.
        self.assertEqual(applied_temperature(), 0.9)
        self.assertFalse(settings.shared_status()["pending"])

    def test_state_only_replays_deferred_allowlisted_fields(self):
        self.assertEqual(startup_layer({"sampling.temperature": 0.4, "vram_reserve_mib": None, "lazy_load": True}),
                         {"sampling": {"temperature": 0.4}, "engine_options": {"--vram-reserve-mib": None},
                          "strata_settings": {"lazy_load": True}})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state.json"
            path.write_text('{"version":1,"next_start":{"provider":"unknown"},"shared":{}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid deferred settings"):
                read_state(path)

    def test_configured_vram_reserves_round_trip_through_active_recipe(self):
        desired = {"default": 100, "devices": {"0": 200, "1": 300}}
        config = {"vram_reserves": desired}
        recipe = {"version": 1, "profile": "test", "settings": {"strata_settings": config}}
        runtime = RuntimeSettings(config, {"path": None, "state": {"shared": None}, "active_recipe": recipe}, dict)
        self.assertEqual(runtime.reserve(), (100, True))
        self.assertEqual(runtime.reserve_devices(), {0: 200, 1: 300})
        self.assertNotIn("vram_reserves", runtime.active_recipe()["settings"]["strata_settings"])
        runtime.mark_reserve_applied(100, None)
        runtime.mark_reserve_applied(200, 0)
        runtime.mark_reserve_applied(300, 1)
        active = runtime.active_recipe()["settings"]["strata_settings"]["vram_reserves"]
        self.assertEqual(active, desired)
        self.assertEqual(configured_reserves(active), ((100, True), {0: 200, 1: 300}))

    def test_state_root_is_absolute(self):
        self.assertEqual(state_path({"XDG_STATE_HOME": "relative"}, ["instance"]), state_path({}, ["instance"]))
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(state_path({"XDG_STATE_HOME": temp}, ["instance"]).parents[2], Path(temp))

    @unittest.skipUnless((STAGED / "serve/scream_runtime_settings.py").is_file(), "build the staged Strata adapter")
    def test_staged_api_queues_and_snapshots_runtime_settings(self):
        self.run_staged_fixture("http_fixture")

    @unittest.skipUnless((STAGED / "serve/scream_runtime_settings.py").is_file(), "build the staged Strata adapter")
    def test_staged_active_recipe_reports_the_applied_worker(self):
        self.run_staged_fixture("applied_worker_fixture")

    def run_staged_fixture(self, fixture):
        script = ("from pathlib import Path; import runpy, sys; sys.path.insert(0, str(Path(sys.argv[1]).parent)); "
                  "runpy.run_path(sys.argv[1])[sys.argv[2]]()")
        completed = subprocess.run([sys.executable, "-c", script,
                                    str(Path(__file__).resolve()), fixture], cwd=STAGED, timeout=20,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


def http_fixture():
    from config import read_document, resolve
    from profile_exchange import import_profile
    from serve import runconfig
    from serve.frontend import ChatTemplate, Event as OutputEvent, ToolCall
    from serve.server import ByteTokenizer, MockEngine, QueueWaitExpired, Service, serve, startup_tuning
    from serve.server import McpCancelled, run_with_mcp
    from serve.server_parts.http_api import clean_shared_defaults
    from types import SimpleNamespace
    from unittest.mock import patch

    assert STARTUP_FIELDS == frozenset(runconfig.SPEC)
    admitted, release = Event(), Event()

    class Recorder(MockEngine):
        running = True

        def alive(self):
            return self.running

        def restart(self):
            self.running = True

        def generate(self, ids, max_new, sampling, cancel, embeddings=None):
            self.observed.append(sampling["temperature"])
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def reject_generation(*_args, **_kwargs):
        yield None
        raise QueueWaitExpired("native queue rejected the request")

    class TestService(Service):
        def with_shared(self, req, api):
            if req.get("messages") and req["messages"][0].get("content") == "paused":
                admitted.set()
                if not release.wait(7):
                    raise RuntimeError("test did not release first request")
            return super().with_shared(req, api)

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "settings-state.json"
        config = Path(temp) / "run.json"
        startup = {"args": ["--pcie-frac", "0.6"], "env": {"STRATA_PIN_BY_NEED": "1"},
                   "sampling": {"temperature": 0.2}, "scream_runtime_settings": {
                       "tuning_flags": ["--pcie-frac", "--other"], "tuning_environment": ["STRATA_PIN_BY_NEED"]}}
        candidate = {**startup, "args": ["--pcie-frac", "0.1", "--other", "2", "--fast"],
                     "env": {"STRATA_PIN_BY_NEED": "0", "FEATURE": "on"},
                     "sampling": {"temperature": 0.2, "strata_tune": {"pcie_frac": 0.1, "prefill_pipe": 1}}}
        with patch("serve.server.apply_saved_tuning", return_value=candidate):
            tuned = startup_tuning(startup)
        assert tuned["env"] == {"STRATA_PIN_BY_NEED": "1", "FEATURE": "on"}
        assert tuned["args"] == ["--fast", "--pcie-frac", "0.6"]
        assert tuned["sampling"]["strata_tune"] == {"prefill_pipe": 1}
        config.write_text(json.dumps(startup), encoding="utf-8")
        tok = ByteTokenizer()
        engine = Recorder(tok, "ok", max_context=2048)
        engine.observed = []
        svc = TestService(engine, tok, ChatTemplate(Path("serve/chat_template.jinja")), sampling_defaults=startup["sampling"])
        recipe = {"version": 1, "profile": "test-recipe",
                  "settings": {"port": 0, "sampling": startup["sampling"]},
                  "ingredients": {"model": {"file": "m.gguf"}}}
        svc.runtime_settings = RuntimeSettings(startup, {"path": str(path), "state": read_state(path),
                                                        "active_recipe": recipe}, clean_shared_defaults)
        svc.config_path = str(config)
        server = serve(svc, port=0)

        def call(path, data=None, status=200, *, authorization=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=12)
            try:
                headers = {"Content-Type": "application/json"}
                if authorization is not None:
                    headers["Authorization"] = "Bearer " + authorization
                conn.request("GET" if data is None else "POST", path, None if data is None else json.dumps(data),
                             headers)
                response = conn.getresponse()
                parsed = json.load(response)
                assert response.status == status, (response.status, parsed)
                if path == "/v1/recipe" and status == 200:
                    assert response.getheader("Cache-Control") == "no-store"
                return parsed
            finally:
                conn.close()

        def chat(content, **overrides):
            return call("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": content}],
                                                  **overrides})

        first = []
        thread = Thread(target=lambda: first.append(chat("paused")), daemon=True)
        thread.start()
        try:
            assert admitted.wait(5)
            with patch.object(svc, "api_key", "fixture-protected"):
                call("/v1/recipe", status=401)
                call("/v1/recipe", status=401, authorization="wrong")
                initial_recipe = call("/v1/recipe", authorization="fixture-protected")
            assert initial_recipe == {"version": 1, "profile": "test-recipe", "ingredients": recipe["ingredients"],
                                      "settings": {"port": server.server_address[1], "sampling": {"temperature": 0.2},
                                                   "strata_settings": {"shared_defaults": {}}}}
            saved = call("/settings", {"defaults": {"temperature": 0.4}})
            assert saved["pending"] is True and call("/settings")["pending"] is True
            assert call("/v1/recipe") == initial_recipe
            call("/v1/chat/completions", [], status=400)
            with patch.object(svc, "reserve_inference", return_value=None):
                call("/v1/chat/completions", {}, status=503)
            assert call("/settings")["pending"] is True
            with patch.object(engine, "generate", reject_generation):
                for endpoint, request in {
                    "chat/completions": {"messages": [{"role": "user", "content": "ok"}]},
                    "messages": {"messages": [{"role": "user", "content": "ok"}], "max_tokens": 16},
                    "responses": {"input": "ok"},
                }.items():
                    call(f"/v1/{endpoint}", {"model": "m", **request}, status=429)
                    assert call("/settings")["pending"] is True
            with svc.runtime_settings.request(), patch.object(svc.parser_cls, "finish",
                                                             side_effect=ValueError("parser finalization failed")):
                try:
                    list(svc.run(tok.encode("test"), False, [], 16, {}, Event()))
                except ValueError as exc:
                    assert str(exc) == "parser finalization failed"
                else:
                    raise AssertionError("expected parser finalization to fail")
            assert call("/settings")["pending"] is True
            assert call("/v1/recipe") == initial_recipe
            real_run = svc._run

            def with_tool(*args, **kwargs):
                for kind, event in real_run(*args, **kwargs):
                    if kind == "done":
                        yield "event", OutputEvent("tool_call", call=ToolCall("external", {}))
                    yield kind, event

            def cancel_tool(*_args):
                raise McpCancelled()

            hub = SimpleNamespace(settings={"max_rounds": 1}, routes=dict, call=cancel_tool)
            with svc.runtime_settings.request(), patch.object(svc, "_run", side_effect=with_tool):
                events = list(run_with_mcp(svc, hub, [], [], {}, tok.encode("test"), False,
                                           16, 16, {}, Event(), {"external"}))
            assert events[-1][0] == "done" and events[-1][1]["finish"] == "cancel"
            assert call("/settings")["pending"] is True
            assert call("/v1/recipe") == initial_recipe
            invalid = call("/v1/chat/completions", {
                "model": "m", "messages": [{"role": "user", "content": "Return JSON"}],
                "response_format": {"type": "json_object"},
            }, status=502)
            assert invalid["error"]["code"] == "structured_output_failed"
            invalid = call("/v1/responses", {
                "model": "m", "input": "Return JSON",
                "text": {"format": {"type": "json_object"}},
            }, status=502)
            assert invalid["error"]["code"] == "structured_output_failed"
            assert call("/settings")["pending"] is True
            assert call("/v1/recipe") == initial_recipe
            from unittest.mock import MagicMock

            write_json = server.RequestHandlerClass._json

            def broken_write(handler, code, *args, **kwargs):
                if code == 200 and handler.path in inference_requests:
                    raise BrokenPipeError("fixture client disconnected")
                return write_json(handler, code, *args, **kwargs)

            inference_requests = {
                "/v1/chat/completions": {"messages": [{"role": "user", "content": "ok"}]},
                "/v1/messages": {"messages": [{"role": "user", "content": "ok"}], "max_tokens": 16},
                "/v1/responses": {"input": "ok"},
            }
            with patch.object(server, "handle_error", MagicMock()), patch.object(
                    server.RequestHandlerClass, "_json", broken_write):
                for endpoint, body in inference_requests.items():
                    try:
                        call(endpoint, {"model": "m", **body})
                    except http.client.RemoteDisconnected:
                        pass
                    else:
                        raise AssertionError(f"{endpoint} did not propagate the write failure")
                    assert call("/settings")["pending"] is True
                    assert call("/v1/recipe") == initial_recipe
            original_run, original_dumps = svc.run, json.dumps
            for endpoint, body in inference_requests.items():
                active, closed = Event(), Event()
                tracebacks = []

                def observed_run(*args, **kwargs):
                    run = original_run(*args, **kwargs)
                    try:
                        active.set()
                        yield "event", OutputEvent("reasoning" if endpoint == "/v1/responses" else "content", text="fixture")
                        yield from run
                    finally:
                        run.close()
                        closed.set()

                def reject_sse(value, *args, **kwargs):
                    if active.is_set() and kwargs.get("ensure_ascii") is False and not tracebacks:
                        raise TypeError("fixture SSE serialization failed")
                    return original_dumps(value, *args, **kwargs)

                def retain_traceback(handler):
                    tracebacks.append(sys.exc_info()[2])
                    return "fixture serialization error"

                with patch.object(svc, "run", observed_run), patch.object(json, "dumps", reject_sse), patch.object(
                        server.RequestHandlerClass, "_stream_crashed", retain_traceback):
                    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                    try:
                        conn.request("POST", endpoint, json.dumps({"model": "m", "stream": True, **body}),
                                     {"Content-Type": "application/json"})
                        response = conn.getresponse()
                        assert response.status == 200
                        response.read()
                        assert closed.wait(3), (endpoint, active.is_set())
                        assert tracebacks and tracebacks[0] is not None, endpoint
                    finally:
                        conn.close()
                assert call("/settings")["pending"] is True
                assert call("/v1/recipe") == initial_recipe
            original_sse = server.RequestHandlerClass._sse
            original_disconnect = svc.note_client_disconnect
            for endpoint, body in inference_requests.items():
                active, closed, disconnected = Event(), Event(), Event()

                def fail_stream_flush(handler):
                    original_sse(handler)
                    flush = handler.wfile.flush

                    def fail_once(active=active, disconnected=disconnected):
                        if active.is_set() and not disconnected.is_set():
                            raise BrokenPipeError("fixture SSE flush failed")
                        return flush()

                    handler.wfile.flush = fail_once

                def note_disconnect(cancel):
                    original_disconnect(cancel)
                    disconnected.set()

                with patch.object(svc, "run", observed_run), patch.object(
                        svc, "note_client_disconnect", note_disconnect), patch.object(
                        server.RequestHandlerClass, "_sse", fail_stream_flush):
                    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                    try:
                        conn.request("POST", endpoint, json.dumps({"model": "m", "stream": True, **body}),
                                     {"Content-Type": "application/json"})
                        response = conn.getresponse()
                        assert response.status == 200
                        response.read()
                        assert disconnected.wait(3), endpoint
                        assert closed.wait(3), (endpoint, active.is_set())
                    finally:
                        conn.close()
                assert call("/settings")["pending"] is True
                assert call("/v1/recipe") == initial_recipe
            engine.observed.clear()
            config.write_text('{"sampling":{"temperature":0.1}}', encoding="utf-8")
            configured = call("/config", {"set": {"sampling.temperature": 0.7}})
            assert configured["changed"] == ["sampling.temperature"]
            assert call("/v1/recipe") == initial_recipe
            assert call("/config")["keys"] == configured["keys"]
            for key, value in (("sampling.temperature", 1e39), ("sampling.temperature", 10**400),
                               ("vram_reserve_mib", 2**31), ("reasoning_budget_tokens", float("inf")),
                               ("sampling.top_p", float("nan"))):
                bad = call("/config", {"set": {key: value, "idle_unload_s": 10}}, status=400)
                assert "representable" in bad["error"]["message"]
            chat("new")
            assert not call("/settings")["pending"]
            active = call("/v1/recipe")
            assert active["settings"]["sampling"] == {"temperature": 0.2}
            assert active["settings"]["strata_settings"]["shared_defaults"] == {"temperature": 0.4}
            release.set()
            thread.join(8)
            assert first and engine.observed == [0.4, 0.2], (first, engine.observed)
            chat("explicit", temperature=0.9)
            assert engine.observed[-1] == 0.9
            assert read_state(path)["next_start"] == {"sampling.temperature": 0.7}
            assert read_state(path)["shared"] == {"temperature": 0.4}
            again = call("/config", {"set": {"sampling.temperature": 0.7}})
            assert not again["changed"]
            restarted = RuntimeSettings(startup, {"path": str(path), "state": read_state(path)}, clean_shared_defaults)
            _, changed = restarted.queue_startup({"sampling.temperature": 0.2}, runconfig.apply, runconfig.value_of)
            assert changed == ["sampling.temperature"]
            assert read_state(path)["next_start"] == {"sampling.temperature": 0.2}
            assert svc.runtime_settings.reserve() == (None, False)
            svc._record_vram_reserve(100)
            assert svc._engine_reserve() == 100
            engine.running = False

            def active_reserves():
                return call("/v1/recipe")["settings"]["strata_settings"]["vram_reserves"]

            with patch.object(engine, "vram", create=True) as resize:
                queued = call("/v1/vram", {"reserve_mib": 1000, "device": 1})
                assert queued["status"] == "not loaded"
                assert active_reserves() == {"default": 100}
                with svc.fifo:
                    svc.ensure_loaded()
                assert [call.args for call in resize.call_args_list] == [(100,), (1000,)]
                assert resize.call_args.kwargs == {"device": 1}
                assert active_reserves() == {"default": 100, "devices": {"1": 1000}}
            replay = Path(temp) / "replay.json"
            import_profile(replay, call("/v1/recipe"), "replay", None)
            resolved, controls = resolve(read_document(replay), {"profile": "replay"}, {})
            assert controls["ingredients"] == recipe["ingredients"]
            assert resolved["sampling"] == recipe["settings"]["sampling"]
            assert resolved["strata_settings"]["shared_defaults"] == {"temperature": 0.4}
            assert resolved["strata_settings"]["vram_reserves"] == {"default": 100, "devices": {"1": 1000}}

            terminal_markers = {
                "/v1/chat/completions": b"data: [DONE]",
                "/v1/messages": b"event: message_stop",
                "/v1/responses": b"event: response.completed",
            }
            for index, (endpoint, body) in enumerate(inference_requests.items(), start=1):
                temperature = index / 10
                assert call("/settings", {"defaults": {"temperature": temperature}})["pending"]
                terminal_flushes = []

                def observe_terminal_flush(handler, marker=terminal_markers[endpoint], seen=terminal_flushes):
                    original_sse(handler)
                    write, flush = handler.wfile.write, handler.wfile.flush
                    terminal_written = False

                    def observe_write(data):
                        nonlocal terminal_written
                        result = write(data)
                        terminal_written |= marker in data
                        return result

                    def observe_flush():
                        nonlocal terminal_written
                        if terminal_written:
                            seen.append(svc.runtime_settings.shared_status()["pending"])
                            terminal_written = False
                            if fail_terminal_flush:
                                raise BrokenPipeError("fixture terminal SSE flush failed")
                        return flush()

                    handler.wfile.write = observe_write
                    handler.wfile.flush = observe_flush

                with patch.object(server.RequestHandlerClass, "_sse", observe_terminal_flush):
                    for fail_terminal_flush in (True, False):
                        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                        try:
                            conn.request("POST", endpoint, json.dumps({"model": "m", "stream": True, **body}),
                                         {"Content-Type": "application/json"})
                            response = conn.getresponse()
                            assert response.status == 200
                            assert terminal_markers[endpoint] in response.read(), endpoint
                        finally:
                            conn.close()
                        assert call("/settings")["pending"] is fail_terminal_flush, endpoint
                assert terminal_flushes == [True, True], (endpoint, terminal_flushes)
                assert not call("/settings")["pending"], endpoint
                assert call("/v1/recipe")["settings"]["strata_settings"]["shared_defaults"] == {
                    "temperature": temperature,
                }
        finally:
            release.set()
            thread.join(8)
            server.shutdown()
            server.server_close()


def applied_worker_fixture():
    from contextlib import closing
    from config import read_document, resolve
    from profile_exchange import import_profile
    from scream import engine_options, strata_arguments, strata_run_config
    from serve import server as adapter
    from serve.frontend import ChatTemplate
    from serve.server_parts.http_api import clean_shared_defaults
    from unittest.mock import patch

    class Worker(adapter.MockEngine):
        def __init__(self, exe, args, *, env, cwd=None, log=None, lazy=False, **_):
            if exe == "split-worker" and not lazy:
                raise RuntimeError("split worker did not start")
            super().__init__(adapter.ByteTokenizer(), "ok", max_context=2048)
            self.spawn = (exe, args, cwd, log, env, lazy)
            self.info = {}

    with tempfile.TemporaryDirectory() as temp:
        cfg = {"scream_backend": "strata-split", "cwd": temp, "env": {"SPLIT_ONLY": "1"},
               "args": ["--native", "primary.gguf", "--max-context", "4096"], "tokenizer": "tokenizer.json",
               "scream_runtime_settings": {"tuning_flags": [], "tuning_environment": []},
               "split_fallback": {"scream_backend": "strata", "exe": "layer-worker",
                                  "args": ["--native", "fallback.gguf", "--max-context", "2048", "--spec", "0",
                                           "--api-key", "fixture-secret", "--block", "7"],
                                  "drafting": "auto",
                                  "mcp_servers": {"example": {"url": "https://example.test/mcp", "headers": {
                                      "Cookie": "fixture-secret", "X-Session-Token": "fixture-secret",
                                  }}},
                                  "env": {"FEATURE": "on", "STRATA_TELEMETRY_KEY": "fixture-secret"}}}
        with patch.object(adapter, "apply_saved_tuning",
                          side_effect=lambda original: {**original, "args": [*original["args"], "--batch", "2"],
                                                        "env": {**original["env"], "PRESET": "applied"}}):
            tuned = adapter.startup_tuning(cfg)
        recipe = {"version": 1, "profile": "active",
                  "settings": {"backend": "strata-split", "port": 0, "env": {"SPLIT_ONLY": "1"},
                               "strata_config": "split.json", "engine_options": {"--tile": 96}}}
        runtime_plan = {"path": None, "state": {"shared": None}, "active_recipe": recipe}
        with (patch.object(adapter, "StrataEngine", Worker),
              patch.object(adapter, "engine_args", side_effect=lambda value, *_: value["args"]),
              patch.object(adapter, "with_component_engine", side_effect=lambda value: value),
              patch.object(adapter, "engine_binary", side_effect=lambda path, _: path),
              patch.object(adapter, "mtp_retry_args", return_value=None),
              patch.object(adapter, "nodraft_retry_args", return_value=None),
              patch.object(adapter, "child_env", return_value={"UNRELATED_PROCESS_VALUE": "fixture-secret"})):
            for lazy in (False, True):
                tok = adapter.ByteTokenizer()
                worker = adapter.start_engine_or_fallback(tuned, "split-worker", None, {}, lazy, tok)
                service = adapter.Service(worker, tok, ChatTemplate(Path("serve/chat_template.jinja")))
                service.runtime_settings = RuntimeSettings(tuned, runtime_plan, clean_shared_defaults)
                listener = adapter.serve(service, port=0)

                def active():
                    with closing(http.client.HTTPConnection("127.0.0.1", listener.server_address[1], timeout=5)) as conn:
                        conn.request("GET", "/v1/recipe")
                        response = conn.getresponse()
                        assert response.status == 200
                        return json.load(response)

                try:
                    if lazy:
                        before = active()["settings"]
                        assert before["backend"] == "strata-split"
                        assert before["env"]["PRESET"] == "applied"
                        assert before["strata_settings"]["user_args"][-2:] == ["--batch", "2"]
                        worker._lazy_split_fallback(worker, RuntimeError("split worker did not start"))
                    snapshot = active()
                    assert "fixture-secret" not in json.dumps(snapshot)
                    assert "UNRELATED_PROCESS_VALUE" not in json.dumps(snapshot)
                    assert snapshot["settings"]["strata_settings"]["mcp_servers"] == {
                        "example": {"url": "https://example.test/mcp"},
                    }
                    path = Path(temp) / f"fallback-{int(lazy)}.json"
                    import_profile(path, snapshot, "replay", None)
                    restored, _ = resolve(read_document(path), {"profile": "replay"}, {})
                    assert restored["backend"] == "strata"
                    assert restored["strata_config"] is None
                    assert restored["env"] == {"FEATURE": "on"}
                    assert restored["model"] == str(Path(temp) / "fallback.gguf")
                    assert restored["context"] == 2048
                    assert restored["engine_options"] == {}
                    assert restored["strata_settings"]["drafting"] == "off"
                    assert restored["strata_settings"]["user_args"][-2:] == ["--block", "7"]
                    replay = strata_run_config({}, restored["strata_settings"])
                    strata_arguments(replay, engine_options(restored), restored["backend"])
                    args = adapter.user_args.merge(replay["args"], adapter.user_args.capture(replay))
                    assert len(args) == 8, args
                    assert dict(zip(args[::2], args[1::2], strict=True)) == {
                        "--native": str(Path(temp) / "fallback.gguf"), "--max-context": "2048",
                        "--spec": "0", "--block": "7",
                    }, args
                finally:
                    listener.shutdown()
                    listener.server_close()
