#!/usr/bin/env python3
"""test_drafts.py URL OUT.json: replies that repeat the conversation (code rewritten with small changes), greedy, thinking off; prints
write speed and the server's draft counts, saves the texts (compare two runs: drafts vs none)."""
import json
import sys
import time
import urllib.request

U = sys.argv[1] + "/v1/chat/completions"
CODE = '''def parse_config(path):
    settings = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if value.lower() in ("true", "false"):
                value = value.lower() == "true"
            elif value.isdigit():
                value = int(value)
            settings[key] = value
    return settings


def merge(defaults, overrides):
    out = dict(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out
'''
P = [
    "Rewrite this Python code with type hints added to every function. Keep everything else exactly the same and output only the code:\n\n" + CODE,
    "Rename the function parse_config to load_settings everywhere in this code and output the whole file, nothing else:\n\n" + CODE,
    "Add a docstring to each function in this code; keep the code itself unchanged. Output only the code:\n\n" + CODE,
]
res = []
for p in P:
    body = {"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": 900, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps(body).encode(),
                                                                headers={"Content-Type": "application/json"}), timeout=900))
    tm = r["timings"]
    n = r["usage"]["completion_tokens"]
    print(f"  {n:4d} tokens {n / tm['predicted_ms'] * 1000:6.1f} tok/s, drafts {tm.get('draft_n_accepted')} of {tm.get('draft_n')}  {p[:50]!r}",
          flush=True)
    res.append({"prompt": p[:60], "text": r["choices"][0]["message"]["content"], "n": n, "ms": tm["predicted_ms"]})
json.dump(res, open(sys.argv[2], "w"), indent=1)
tn = sum(x["n"] for x in res)
print(f"all: {tn} tokens at {tn / sum(x['ms'] for x in res) * 1000:.1f} tok/s")
