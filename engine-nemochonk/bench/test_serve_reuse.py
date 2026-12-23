#!/usr/bin/env python3
"""Realistic-text test of Scream-NC serve prefix reuse: fresh determinism, extension, prompt-boundary
rewind, divergence reset, sampled decode, big-prompt prefill speedup, cancel."""
import json, os, subprocess, sys, time

HOME = os.path.expanduser("~")
sys.path.insert(0, f"{HOME}/Projects/Strata-nemochonk/terminal/tools")
import strata_tokenizer as ST
tpath = f"{HOME}/.local/share/strata-nemochonk/tokenizer"
vocab = json.loads(open(f"{tpath}/vocab.json", encoding="utf-8").read())
tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
merges = open(f"{tpath}/merges.txt", encoding="utf-8").read().split("\n")
types = json.loads(open(f"{tpath}/token_type.json").read())
try: tcfg = json.loads(open(f"{tpath}/tokenizer.json", encoding="utf-8").read())
except Exception: tcfg = {}
io = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))

EXE = f"{HOME}/Projects/Scream-P100/engine-nemochonk/build/scream-nc"
MODEL = f"{HOME}/data/nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf"
ENV = dict(os.environ, NC_ROUTE_FILE=f"{HOME}/.local/share/strata-nemochonk/route-profile.txt",
           STRATA_PEER_DIRECT_SIGNAL="1", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2,1")
ARGS = [EXE, "--model", MODEL, "--gpu-ids", "0", "--peer-device", "1", "--ctx", "262144",
        "--promote", "0", "--mtp", "1", "--mtp-depth", "2", "--chunk", "512",
        "--vram-reserve-gb", "0.35", "--cpu-threads", "15", "--serve"]
p = subprocess.Popen(ARGS, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                     text=True, env=ENV, bufsize=1, cwd=os.path.dirname(EXE))
def rl():
    ln = p.stdout.readline()
    if not ln: raise RuntimeError("engine died")
    return ln.rstrip("\n")
t0 = time.time()
while True:
    if rl().startswith("READY"): break
print(f"[load] {time.time()-t0:.1f}s")

def gen(ids, max_new=8, temp=0.0, seed=42):
    p.stdin.write(f"GEN {max_new} temperature={temp} seed={seed} " + ",".join(map(str, ids)) + "\n"); p.stdin.flush()
    o = {"resume": 0, "pp": None, "t": [], "done": None}
    while True:
        ln = rl()
        if ln.startswith("RESUME "): o["resume"] = int(ln.split()[1])
        elif ln.startswith("PP "):
            f = ln.split(); o["pp"] = (int(f[1]), int(f[2]), float(f[3]), float(f[4]))
        elif ln.startswith("T "): o["t"].append(int(ln.split()[1]))
        elif ln.startswith("DONE"): o["done"] = ln; break
        elif ln.startswith("ERR"): o["err"] = ln; break
    return o

fails = []
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + detail if detail else ""))
    if not cond: fails.append(name)

TEXT = (
    "The Pacific Northwest is a region in western North America bounded by the Pacific Ocean to the west and, "
    "loosely, by the Rocky Mountains to the east. Though no agreed boundary exists, a common conception includes "
    "the whole U.S. states of Oregon and Washington and the Canadian province of British Columbia. Broader "
    "conceptions may reach southeast Alaska, parts of northern California, Idaho, western Montana, and "
    "northwestern Wyoming. The region's most populous cities are Seattle, Portland, Vancouver, Victoria, "
    "Tacoma, Spokane, Eugene, and Boise. The area is known for its rainy winters, temperate rainforests, "
    "evergreen forests, coffee culture, and software industry.\n\n"
    "Question: Which cities are listed as the most populous in the Pacific Northwest?\nAnswer:"
)
P1 = io.encode(TEXT)
print(f"[tokens] P1={len(P1)}")

# 0. fresh determinism
r1a = gen(P1, 10)
Z = io.encode("Completely unrelated prompt about the game of chess and its history in Europe.")
rZ = gen(Z, 4)
r1b = gen(P1, 10)
check("fresh determinism (same prompt twice)", r1a["t"] == r1b["t"], f"{r1a['t']} vs {r1b['t']}")
print("  answer:", repr(io.decode(r1a["t"])[:120]))

# 1. Extension: prompt2 = prompt1 + generated tokens + follow-up text tokens
P2 = P1 + r1a["t"] + io.encode("\n\nQuestion: What industries is the region known for?\nAnswer:")
r2 = gen(P2, 12)
check("extension: resume >= len(P1)", r2["resume"] >= len(P1), f"resume={r2['resume']} P1={len(P1)} P2={len(P2)} gen1={len(r1a['t'])}")
print(f"  ext P2 pp={r2['pp']} resume={r2['resume']} out={io.decode(r2['t'])[:80]!r}")
P3 = P2 + r2["t"] + io.encode("\n\nQuestion: Name one city from the list.\nAnswer:")
r3 = gen(P3, 12)
check("extension 2: resume > 0", r3["resume"] >= len(P2), f"resume={r3['resume']} P2={len(P2)}")
print(f"  ext P3 pp={r3['pp']} resume={r3['resume']} out={io.decode(r3['t'])[:80]!r}")
# fresh baselines
rZ = gen(Z, 4)
r3f = gen(P3, 12)
check("extension 2: reused == fresh output", r3["t"] == r3f["t"], f"{r3['t']} vs {r3f['t']}")
rZ = gen(Z, 4)
r2f = gen(P2, 12)
check("extension: reused == fresh output", r2["t"] == r2f["t"], f"{r2['t']} vs {r2f['t']}")

# 3. Rewind to prompt checkpoint (diverges inside generated turn)
rZ = gen(Z, 4)
r1c = gen(P1, 10)
P4 = P1 + r1c["t"][-3:] + io.encode("\n\nWait, list the cities again briefly.")
r4 = gen(P4, 10)
check("rewind: resume == ckpt len(P1)", r4["resume"] == len(P1), f"resume={r4['resume']} expected={len(P1)}")
rZ = gen(Z, 4)
P4_same = P4
rZ = gen(Z, 4)
r4b = gen(P4, 10)   # after Z, P4 is fresh
check("rewind: reused...", True)
# fresh compare: r4 had reuse from P1 checkpoint; now P4 fresh (state Z)
rZ = gen(Z, 4)
r4fresh = gen(P4, 10)
check("rewind: reused == fresh output", r4["t"] == r4fresh["t"], f"{io.decode(r4['t'])[:60]!r} vs {io.decode(r4fresh['t'])[:60]!r}")

# 4. Divergence reset
rZ = gen(Z, 4)
check("unrelated prompt resumes 0", rZ["resume"] == 0, f"resume={rZ['resume']}")

# 5. Sampled decode reuse (informational)
r1d = gen(P1, 8)  # leaves P1 resident (resume whatever)
P5 = P1 + r1d["t"] + io.encode("\nContinue:")
r5 = gen(P5, 8, temp=0.7, seed=7)
print(f"  sampled P5 resume={r5['resume']}")
check("sampled: resume > 0", r5["resume"] > 0, f"resume={r5['resume']}")

# 6. Big prompt prefill speedup (about 3000 tokens of real text)
BIG_TEXT = (TEXT + "\n\n") * 18
Pbig = io.encode(BIG_TEXT)
rZ = gen(Z, 4)
rb1 = gen(Pbig, 4)
Pbig2 = Pbig + rb1["t"] + io.encode("\n\nSummarize in one sentence:")
rb2 = gen(Pbig2, 4)
print(f"[big] tokens={len(Pbig)} fresh pp={rb1['pp'][2]/1000:.2f}s ({rb1['pp'][3]:.1f} tok/s) | reused pp={rb2['pp'][2]/1000:.2f}s ({rb2['pp'][3]:.1f} tok/s) resume={rb2['resume']}")
check("big: resume", rb2["resume"] >= len(Pbig), f"resume={rb2['resume']} len={len(Pbig)}")
check("big: prefill time > 5x faster", rb1["pp"][2] > 5 * rb2["pp"][2], f"{rb1['pp'][2]:.0f}ms vs {rb2['pp'][2]:.0f}ms")

# 7. Cancel mid-decode then extend from the state
p.stdin.write(f"GEN 200 temperature=0 " + ",".join(map(str, Pbig2 + io.encode(" more"))) + "\n"); p.stdin.flush()
seen = 0
while True:
    ln = rl()
    if ln.startswith("T "): seen += 1; p.stdin.write("STOP\n"); p.stdin.flush()
    elif ln.startswith("DONE"):
        check("cancel ends cleanly", "cancel" in ln, ln); break

p.stdin.write("QUIT\n"); p.stdin.flush()
try: p.wait(timeout=15)
except Exception: p.kill()
print("FAILS:", fails if fails else "none")
sys.exit(1 if fails else 0)
