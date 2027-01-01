"""Smoke-test a running M5N desktop server. Pass the Strata directory and optionally the port."""
import base64
import json
import struct
import sys
import urllib.request
import zlib
from pathlib import Path


def main():
    web = Path(sys.argv[1]) / "serve/web"
    url = "http://127.0.0.1:" + (sys.argv[2] if len(sys.argv) > 2 else "8080")

    def get(path, accept="*/*"):
        req = urllib.request.Request(url + path, headers={"Accept": accept})
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.read()

    for path in ("index.html", "app.js", "app.css", "chats-ui.js", "sprite.svg", "locales/de.json"):
        assert get("/" if path == "index.html" else "/web/" + path) == (web / path).read_bytes(), path
    health, props = json.loads(get("/health")), json.loads(get("/props"))
    assert health["loaded"] and props["build_info"] == "m5n"
    assert health["model"] == props["model_alias"]
    assert health["images"] == props["modalities"]["vision"]
    assert health["max_context"] == props["default_generation_settings"]["n_ctx"]
    assert b"llamacpp:" in get("/metrics", "text/plain")
    print("Strata assets, M5N API and Prometheus OK", health, flush=True)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    content = [{"type": "text", "text": "Reply with only the word OK."}]
    if health["images"]:
        # Small, solid red RGB PNG to exercise Strata's data URL request format.
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 128) * 128)) + chunk(b"IEND", b""))
        content = [{"type": "text", "text": "What color is this picture? Reply in one English word."},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]
    body = {"model": health["model"], "messages": [{"role": "user", "content": content}],
            "stream": True, "temperature": 0, "max_tokens": 256, "reasoning_effort": "low"}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Origin": url})
    answer = ""
    with urllib.request.urlopen(req, timeout=180) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if line.startswith(b"data: "):
                event = json.loads(line[6:])
                assert "error" not in event, event.get("error")
                answer += event["choices"][0]["delta"].get("content") or ""
        else:
            raise AssertionError("incomplete stream")
    assert answer.strip() and (not health["images"] or "red" in answer.lower()), answer
    stats = json.loads(get("/metrics"))
    assert stats["requests"][0]["output_tokens"] > 0
    assert stats["engine"]["model"] == health["model"]
    print("Streaming and monitor OK", answer.strip(), stats["requests"][0], stats["hardware_static"].get("gpu_name"))


if __name__ == "__main__":
    main()
