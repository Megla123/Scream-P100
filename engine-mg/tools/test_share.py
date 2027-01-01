#!/usr/bin/env python3
"""test_share.py ENGINE MODEL TOKENS [DRAFTER] (30 Dec 2026): conversations that open with the same instructions go on from the end of them (mg.cu:
batch_adopt, first_message; MG_SNAP_START, MG_PARK_LOST), and that must not change a reply. TOKENS: int32 ids of a text of 17,000 tokens or more. Every
checked request is written twice: after other conversations, and in a second process that reads it whole. Messages end at multiples of the chunk after the
instructions, so both read the same chunks and the replies must be the same tokens. It also checks how much each request reused."""
import array
import os
import subprocess
import sys
import time

exe, model, tokf = sys.argv[1:4]
drafter = sys.argv[4:5]

EOM = 200008   # <|eot|>, the end of a message
T = [t for t in array.array("i", open(tokf, "rb").read()).tolist() if t != EOM]
assert len(T) >= 17000
C, N = 1024, 48


def start(**env):
    cmd = [exe, "--serve", "--native", model, "--max-context", "32768"] + (["--mtp", drafter[0], "--spec", "7"] if drafter else [])
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.environ.get("ENGINE_LOG", os.devnull), "a"), text=True, bufsize=1,
                         env={**os.environ, "MG_CHUNK": str(C), **env})
    while not p.stdout.readline().startswith("READY"):
        assert p.poll() is None, "the engine did not start"
    return p


def gen(p, ids, n=N, stop=0):   # stop: STOP after this many chunks of the prompt
    p.stdin.write(f"GEN {n} temperature=0 " + ",".join(map(str, ids)) + "\n")
    out, reused, chunks = [], 0, 0
    while True:
        w = p.stdout.readline().split()
        assert w, "the engine has ended"
        if w[0] == "RESUME":
            reused = int(w[1])
        elif w[0] == "PP":
            chunks += 1
            if chunks == stop:
                p.stdin.write("STOP\n")
        elif w[0] == "T":
            out.append(int(w[1]))
        elif w[0] in ("DONE", "ERR"):
            assert w[0] == "DONE", " ".join(w)
            return out, reused


def quit(p):
    p.stdin.write("QUIT\n")
    p.stdin.close()
    p.wait()


S = T[:5 * C - 1] + [EOM]   # the instructions
one, two = S + T[6000:6000 + C], S + T[8000:8000 + 2 * C]
# (name, ids, tokens to write, stop after, what it has to reuse; None: not checked)
R = [("one", one, 1, 0, None),
     ("two, the same instructions", two, N, 0, len(S)),
     ("one goes on", one + T[10500:10560], N, 0, len(one)),
     ("two goes on", two + T[10600:10660], N, 0, len(two)),
     ("something else", T[12000:12000 + 3 * C], 1, 0, None),
     ("three, after something else", S + T[11000:11100], N, 0, len(S)),
     ("three, edited", S + T[11200:11300], N, 0, len(S)),
     ("four, stopped after a chunk", S + T[13000:16500], 1, 1, None),
     ("five, after the stopped one", S + T[11400:11500], N, 0, len(S)),
     ("one, still whole", one + T[11600:11660], N, 0, len(one))]
t0 = time.time()
p, got = start(MG_PARK_LOST=str(C)), {}
for i, (_, ids, n, stop, want) in enumerate(R):
    out, reused = gen(p, ids, n, stop)
    if want is not None:
        got[i] = (out, reused)
quit(p)
t1 = time.time()
p, bad = start(MG_SNAPS="0", MG_PARK_MIB="0"), 0
for i, (out, reused) in got.items():
    name, ids, _, _, want = R[i]
    gen(p, [ids[0] + 1] * 20, 1)   # nothing shared: the next one is read from 0
    ref, r0 = gen(p, ids)
    same = next((k for k, (x, y) in enumerate(zip(out, ref)) if x != y), min(len(out), len(ref)))
    ok = out == ref and r0 == 0
    bad += not ok or reused != want
    print(f"{name:30s} {len(ids):6d} tokens, {reused:5d} reused" + (f" (NOT {want})" if reused != want else "") + ": " +
          ("the same reply" if ok else f"DIFFERENT from token {same}"), flush=True)
quit(p)
print(f"{len(got) - bad} of {len(got)} as they should be ({t1 - t0:.0f} s + {time.time() - t1:.0f} s)")
sys.exit(bad > 0)
