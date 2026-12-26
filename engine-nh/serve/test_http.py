#!/usr/bin/env python3
"""test_http.py [URL]: engine-nh's server end to end - thinking off and on, a tool call, a streamed reply, a follow-up turn
(the conversation reused). Prints each answer's parts, usage and the server's timings."""
import json
import sys
import time
import urllib.request

U = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8110") + "/v1/chat/completions"


def ask(body, label):
    t = time.time()
    req = urllib.request.Request(U, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    ch = r["choices"][0]
    m = ch["message"]
    print(f"=== {label}: {time.time() - t:.1f} s, finish {ch['finish_reason']}, usage {r.get('usage')}")
    if r.get("timings"):
        print("  timings:", json.dumps(r["timings"])[:240])
    print("  reasoning:", repr((m.get("reasoning_content") or "")[:300]))
    print("  content:", repr((m.get("content") or "")[:400]))
    if m.get("tool_calls"):
        print("  tool_calls:", json.dumps(m["tool_calls"])[:400])
    return m


ask({"model": "x", "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
     "max_tokens": 40, "chat_template_kwargs": {"enable_thinking": False}}, "thinking off")
q = [{"role": "user", "content": "What is 17 * 23? Give just the number at the end."}]
m = ask({"model": "x", "messages": q, "max_tokens": 1500}, "thinking on")
q += [{"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or ""},
      {"role": "user", "content": "And 17 * 24?"}]
ask({"model": "x", "messages": q, "max_tokens": 1500}, "follow-up turn (reuses the conversation)")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}},
                         "required": ["city"]}}}]
ask({"model": "x", "messages": [{"role": "user", "content": "What is the weather in Duluth right now, in Fahrenheit?"}], "tools": tools,
     "max_tokens": 600}, "tool call (thinking on)")
t = time.time()
n, first, text = 0, None, ""
req = urllib.request.Request(U, data=json.dumps({"model": "x", "stream": True, "max_tokens": 160, "chat_template_kwargs": {"enable_thinking": False},
                                                 "messages": [{"role": "user", "content": "Write two sentences about the Tesla P100."}]}).encode(),
                             headers={"Content-Type": "application/json"})
for line in urllib.request.urlopen(req, timeout=900):
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        continue
    c = json.loads(line[6:])["choices"][0]["delta"].get("content")
    if c:
        n += 1
        text += c
        if first is None:
            first = time.time() - t
print(f"=== stream: {n} pieces, first after {first:.2f} s, all in {time.time() - t:.2f} s: {text[:300]!r}")
