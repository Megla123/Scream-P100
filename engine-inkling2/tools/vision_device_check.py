"""Check projector selection and lifecycle with a helper that needs no model or GPU."""
import base64
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from stream_check import load_server


GPU = "GPU-abcdef12-3456-7890-abcd-ef0123456789"
HELPER = """#!/usr/bin/env python3
import os
from pathlib import Path
import sys

gpu = "--gpu" in sys.argv
warmup = "--warmup" in sys.argv
Path("launch").write_text(f'{os.environ["CUDA_VISIBLE_DEVICES"]}:{gpu}:{warmup}')
if gpu and warmup and os.environ.get("FAIL_GPU"):
    sys.exit(1)
gpu_ready = gpu and not os.environ.get("LEGACY_READY")
print("ready 2304" + (" gpu" if gpu_ready else "")
      + (" warmed" if warmup and not os.environ.get("NO_WARMUP_READY") else ""), flush=True)
for line in sys.stdin:
    image, rows = map(Path, line.split())
    payload = image.read_bytes()
    if payload != b"picture":
        print("err " + payload.decode(), flush=True)
        continue
    rows.write_bytes(bytes(2304 * 4))
    print("ok 1 2304 1", flush=True)
"""


LEGACY_CPU_HELPER = """#!/usr/bin/env python3
from pathlib import Path
import sys

print("ready 2304", flush=True)
for line in sys.stdin:
    image, rows = line.split()
    payload = Path(image).read_bytes()
    if payload == b"malformed":
        print(f"err cannot read image {image}", flush=True)
    elif payload == b"encode":
        print("err encode rc 3", flush=True)
    else:
        Path(rows).write_bytes(bytes(2304 * 4))
        print("ok 1 2304 1", flush=True)
"""


FAKE_CURL = """#!/usr/bin/env python3
import os
from pathlib import Path
import signal

Path(os.environ["CURL_PID"]).write_text(str(os.getpid()))
while True:
    signal.pause()
"""

SHUTDOWN_SERVER = """
import signal
import sys
import threading
from pathlib import Path
from stream_check import load_server

server = load_server(Path(sys.argv[1]))
signal.signal(signal.SIGTERM, server._stop)
def download():
    try:
        server.download_image("http://localhost/image", lambda: None)
    except server.ClientDisconnected:
        pass

threading.Thread(target=download, daemon=True).start()
while True:
    signal.pause()
"""


SHUTDOWN_DURING_SPAWN = """
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from stream_check import load_server

directory = Path(sys.argv[1])
eager = sys.argv[2] == "eager"
server = load_server(directory, extra_args=[
    "--vis", str(directory / "helper"), "--mmproj", "fake",
    "--vision-residency", "resident" if eager else "on-demand",
], settings={"INK2_IMG_DIR": str(directory), "INK2_VISION_DEVICE": "cpu"})
popen = subprocess.Popen
finish_shutdown = server._finish_shutdown
shutdown_started = threading.Event()

def launch(*args, **kwargs):
    proc = popen(*args, **kwargs)
    (directory / "projector.pid").write_text(str(proc.pid))
    # Deliver SIGTERM after Popen creates its child and before the caller publishes it.
    os.kill(os.getpid(), signal.SIGTERM)
    if not eager and not shutdown_started.wait(3):
        raise RuntimeError("shutdown handler did not run during worker spawn")
    return proc

def finish():
    shutdown_started.set()
    finish_shutdown()

server.subprocess.Popen = launch
server._finish_shutdown = finish
signal.signal(signal.SIGTERM, server._stop)
if eager:
    server.preload_vision()
    raise RuntimeError("eager preload returned after SIGTERM")

def start():
    try:
        server.start_vision(lambda: None)
    except server.ClientDisconnected:
        pass

threading.Thread(target=start, daemon=True).start()
while True:
    signal.pause()
"""


class VisionDevice(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.helper = self.directory / "helper"
        self.helper.write_text(HELPER)
        self.helper.chmod(0o755)

    def load(self, *args, **settings):
        module = load_server(self.directory, extra_args=[
            "--vis", os.fspath(self.helper), "--mmproj", "fake", *args,
        ], settings={"INK2_IMG_DIR": str(self.directory), "INK2_VISION_DEVICE": "cpu",
                     "INK2_VISION_RESIDENCY": "auto", **settings})
        self.addCleanup(module.PRIVATE_IMAGES.cleanup)
        self.addCleanup(module.stop_vision)
        return module

    @staticmethod
    def source(payload):
        return "data:image/png;base64," + base64.b64encode(payload).decode()

    def encode(self, module, payload=b"picture"):
        with TemporaryDirectory(dir=module.PRIVATE_IMAGES.name) as path:
            return module.encode_image(self.source(payload), Path(path), lambda: None)

    def launch_log(self, module):
        return (Path(module.PRIVATE_IMAGES.name) / "launch").read_text()

    def test_auto_cpu_starts_on_first_image(self):
        module = self.load("--vision-device", "cpu", INK2_VISION_DEVICE=GPU)
        module.preload_vision()
        self.assertIsNone(module.VIS["proc"])
        self.assertEqual(self.encode(module)[-1], 1)
        self.assertEqual(self.launch_log(module), ":False:False")

    def test_auto_gpu_preloads_and_reuses_same_process(self):
        module = self.load(INK2_VISION_DEVICE=GPU)
        module.preload_vision()
        before = module.VIS["proc"]
        self.assertEqual(self.launch_log(module), GPU + ":True:True")
        self.assertEqual(self.encode(module)[-1], 1)
        self.assertIs(module.VIS["proc"], before)

    def test_resident_cpu_preloads(self):
        module = self.load("--vision-residency", "resident")
        module.preload_vision()
        self.assertEqual(self.launch_log(module), ":False:False")
        self.assertIsNotNone(module.VIS["proc"])

    def test_on_demand_gpu_releases_projector_and_retains_embeddings(self):
        module = self.load("--vision-device", GPU, "--vision-residency", "on-demand")
        module.preload_vision()
        self.assertIsNone(module.VIS["proc"])
        with module.vision_batch():
            value = self.encode(module)
            self.assertEqual(self.launch_log(module), GPU + ":True:False")
        self.assertIsNone(module.VIS["proc"])
        with module.vision_batch():
            self.assertEqual(value, self.encode(module))
            self.assertIsNone(module.VIS["proc"])

    def test_failed_gpu_warmup_disposes_of_projector(self):
        module = self.load(INK2_VISION_DEVICE=GPU)
        with patch.dict(os.environ, {"FAIL_GPU": "1"}):
            with self.assertRaisesRegex(RuntimeError, "ink2_vis exited"):
                module.preload_vision()
        self.assertEqual(self.launch_log(module), GPU + ":True:True")
        self.assertIsNone(module.VIS["proc"])

    def test_gpu_ready_requires_warmup_confirmation(self):
        module = self.load(INK2_VISION_DEVICE=GPU)
        with patch.dict(os.environ, {"NO_WARMUP_READY": "1"}):
            with self.assertRaisesRegex(RuntimeError, "ink2_vis could not start"):
                module.preload_vision()
        self.assertIsNone(module.VIS["proc"])

    def test_resident_legacy_cpu_survives_malformed_image_and_recovers_from_backend_failure(self):
        self.helper.write_text(LEGACY_CPU_HELPER)
        module = self.load("--vision-residency", "resident")
        module.preload_vision()
        original = module.VIS["proc"]
        with self.assertRaisesRegex(module.VisionInputError, "could not decode this image"):
            self.encode(module, b"malformed")
        self.assertEqual(self.encode(module)[-1], 1)
        self.assertIs(module.VIS["proc"], original)
        with self.assertRaisesRegex(RuntimeError, "invalid ink2_vis response"):
            self.encode(module, b"encode")
        self.assertIsNotNone(original.poll())
        self.assertIsNone(module.VIS["proc"])
        self.assertEqual(self.encode(module, b"another picture")[-1], 1)
        self.assertIsNot(module.VIS["proc"], original)

    def test_on_demand_gpu_rejects_legacy_ready(self):
        module = self.load("--vision-device", GPU, "--vision-residency", "on-demand")
        with patch.dict(os.environ, {"LEGACY_READY": "1"}):
            with self.assertRaisesRegex(RuntimeError, "ink2_vis could not start"):
                self.encode(module)
        self.assertEqual(self.launch_log(module), GPU + ":True:False")
        self.assertIsNone(module.VIS["proc"])

    def test_shutdown_prevents_new_projector_launch(self):
        module = self.load()
        with (patch.object(module, "_finish_shutdown") as finish,
              patch.object(module.signal, "signal"),
              patch.object(module.subprocess, "Popen") as launch):
            module._stop()
            finish.assert_called_once_with()
            with self.assertRaises(module.ClientDisconnected):
                self.encode(module)
            launch.assert_not_called()

    def test_pid_only_shutdown_during_projector_spawn_reaps_child(self):
        env = dict(os.environ)
        env.pop("INK2_ENGINE_PID", None)
        pid_file = self.directory / "projector.pid"
        for mode in ("eager", "worker"):
            with self.subTest(mode=mode):
                pid_file.unlink(missing_ok=True)
                with subprocess.Popen([sys.executable, "-c", SHUTDOWN_DURING_SPAWN, str(self.directory), mode],
                                      cwd=Path(__file__).resolve().parent, env=env, start_new_session=True) as server:
                    try:
                        self.assertEqual(server.wait(timeout=5), 0)
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int(pid_file.read_text()), 0)
                    finally:
                        if server.poll() is None:
                            server.kill()
                        if pid_file.exists():
                            try:
                                os.kill(int(pid_file.read_text()), signal.SIGKILL)
                            except ProcessLookupError:
                                pass

    def test_http_distinguishes_bad_image_from_helper_failures(self):
        module = self.load("--vision-residency", "resident")
        module.TOKENS = SimpleNamespace(ids=lambda _: ([module.T_IMGPH], []))
        module.preload_vision()
        with module.ThreadingHTTPServer(("127.0.0.1", 0), module.H) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            thread.start()
            try:
                def request(payload):
                    client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                    try:
                        body = {"messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": self.source(payload)}}]}]}
                        client.request("POST", "/v1/chat/completions", json.dumps(body))
                        response = client.getresponse()
                        return response.status, json.loads(response.read())["error"]["message"]
                    finally:
                        client.close()

                original = module.VIS["proc"]
                self.assertEqual(request(b"input"), (400, "the projector could not decode this image"))
                self.assertIs(module.VIS["proc"], original)
                for error, message in ((b"encode", "failed to encode an image"),
                                       (b"write", "could not write the embedding file"),
                                       (b"read", "could not read the prepared image")):
                    with self.subTest(error=error):
                        self.assertEqual(self.encode(module)[-1], 1)
                        before = module.VIS["proc"]
                        status, detail = request(error)
                        self.assertEqual(status, 500)
                        self.assertIn(message, detail)
                        self.assertIsNotNone(before.poll())
                        self.assertIsNone(module.VIS["proc"])
                        # Clear the successful embedding so the next request exercises a new helper.
                        module.VIS["embeddings"].clear()
                        module.VIS["embedding_bytes"] = 0
            finally:
                server.shutdown()
                thread.join(timeout=3)

    def fake_curl(self):
        curl = self.directory / "curl"
        curl.write_text(FAKE_CURL)
        curl.chmod(0o755)
        pid_file = self.directory / "curl.pid"
        return pid_file, {"PATH": f"{self.directory}:{os.environ['PATH']}", "CURL_PID": str(pid_file)}

    def test_cancelled_download_kills_and_reaps_child(self):
        module = self.load()
        pid_file, env = self.fake_curl()
        deadline = time.monotonic() + 3

        def cancel_when_started():
            self.assertLess(time.monotonic(), deadline)
            if pid_file.exists() and pid_file.stat().st_size:
                raise module.ClientDisconnected

        with patch.dict(os.environ, env), self.assertRaises(module.ClientDisconnected):
            module.download_image("http://localhost/image", cancel_when_started)
        self.assertFalse(module.IMAGE_DOWNLOADS)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)

    def test_pid_only_shutdown_kills_and_reaps_download(self):
        pid_file, changes = self.fake_curl()
        env = dict(os.environ, **changes)
        env.pop("INK2_ENGINE_PID", None)
        with subprocess.Popen([sys.executable, "-c", SHUTDOWN_SERVER, str(self.directory)],
                              cwd=Path(__file__).resolve().parent, env=env, start_new_session=True) as server:
            curl_pid = None
            try:
                deadline = time.monotonic() + 3
                while curl_pid is None:
                    try:
                        curl_pid = int(pid_file.read_text())
                    except (FileNotFoundError, ValueError):
                        self.assertIsNone(server.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)
                os.kill(server.pid, signal.SIGTERM)
                self.assertEqual(server.wait(timeout=3), 0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(curl_pid, 0)
            finally:
                if server.poll() is None:
                    server.kill()
                if curl_pid is not None:
                    try:
                        os.kill(curl_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_invalid_gpu_selector_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.load("--vision-device", "0")


if __name__ == "__main__":
    unittest.main()
