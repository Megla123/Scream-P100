#!/usr/bin/env python3
"""test_protocol.py [MOCK]: Strata's engine line protocol as q4e speaks it (src/q4e_serve.cpp), against q4e-mock (no GPU).

Each test starts the mock with its own settings and talks to it on stdin/stdout as Strata's server does: the handshake,
greedy replies, max_new, drafts (prompt lookup, the draft layer) that leave the reply unchanged, sampling with a seed (the
same with and without drafts), logit_bias, the conversation reuse (RESUME) through the recurrent states' copies, STOP while
writing and while reading, a STOP that came before a request line, refused lines, QUIT and the end of stdin.
Plain Python 3, no packages. MOCK defaults to engine-q4e/build/q4e-mock (serve/build_mock.sh builds it)."""
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MOCK = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "build" / "q4e-mock")
EOS = 248046
FALLBACK = list(range(1000, 1024))
TMP = Path(tempfile.mkdtemp(prefix="q4e-proto-"))


class Engine:
    def __init__(self, args=(), **env):
        e = dict(os.environ)
        e.update({k: str(v) for k, v in env.items()})
        with open(TMP / "engine.err", "a") as err:   # the engine's log; a pipe nobody reads would fill and stop it
            self.p = subprocess.Popen([MOCK, "--serve", "--native", "none.gguf", "--max-context", "4096", *args], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=e)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.info = self.line()
        self.ready = self.line()

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def line(self, timeout=10.0):
        return self.q.get(timeout=timeout)

    def send(self, text):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def gen(self, ids, max_new=100, keys="", stop_after=None, stop_on_pp=False):
        """-> (tokens, done fields, resume, pp lines); stop_after=n: STOP after the n-th token"""
        self.send(f"GEN {max_new}{' ' + keys if keys else ''} {','.join(map(str, ids))}")
        toks, resume, pps = [], None, []
        while True:
            line = self.line()
            assert line is not None, "the engine ended"
            head = line.split()[0]
            if head == "T":
                toks.append(int(line.split()[1]))
                if stop_after is not None and len(toks) == stop_after:
                    self.send("STOP")
            elif head == "PP":
                pps.append(line)
                if stop_on_pp and len(pps) == 1:
                    self.send("STOP")
            elif head == "RESUME":
                resume = int(line.split()[1])
            elif head == "DONE":
                return toks, line.split()[1:], resume, pps
            elif head == "ERR":
                return None, line, resume, pps
            else:
                raise AssertionError("unexpected line " + line)

    def close(self):
        try:
            self.send("QUIT")
            self.p.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
        return self.p.returncode


def script(path, rules):
    with open(path, "w") as f:
        for when, reply in rules:
            f.write("when " + ",".join(map(str, when)) + "\nreply " + ",".join(map(str, reply)) + "\n")
    return str(path)


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@test
def handshake():
    e = Engine()
    assert e.info.startswith("INFO engine=q4e ") and "logit_bias=1" in e.info, e.info
    assert e.ready == "READY 4096 stop", e.ready
    assert e.close() == 0


@test
def greedy_reply_and_length():
    e = Engine()
    toks, done, resume, _ = e.gen([1, 2, 3])
    assert toks == FALLBACK + [EOS], toks
    assert done[0] == "25" and done[1] == "3" and done[4] == "stop" and resume == 0, done
    toks, done, _, _ = e.gen([7, 8, 9], max_new=5)
    assert toks == FALLBACK[:5] and done[4] == "length", (toks, done)
    e.close()


@test
def script_rules():
    s = script(TMP / "s1.txt", [([5, 6], [70, 80, 90]), ([11], [12, 13])])
    e = Engine(Q4E_MOCK_SCRIPT=s)
    assert e.gen([1, 5, 6])[0] == [70, 80, 90, EOS]
    assert e.gen([5, 6, 4, 11])[0] == [12, 13, EOS]   # the trigger that ends latest
    e.close()


def long_reply(n=300):
    # repeats (prompt lookup finds them) and new tokens
    return [2000 + (i % 37) if (i // 50) % 2 else 3000 + i for i in range(n)]


@test
def drafts_leave_the_reply_unchanged():
    s = script(TMP / "s2.txt", [([5, 6], long_reply())])
    plain = Engine(Q4E_MOCK_SCRIPT=s)
    want = plain.gen([1, 5, 6], max_new=400)[0]
    plain.close()
    assert want == long_reply() + [EOS]
    for args in (["--lookup", "15"], ["--spec", "4"], ["--lookup", "15", "--spec", "4"]):
        e = Engine(args, Q4E_MOCK_SCRIPT=s)
        toks, done, _, _ = e.gen([1, 5, 6], max_new=400)
        assert toks == want, (args, toks[:20])
        acc, off = int(done[5]), int(done[6])
        assert 0 < acc <= off, (args, done)
        if "--spec" in args:
            assert acc < off, ("every 5th MTP draft is wrong", done)
        # max_new inside a window of drafts: exactly max_new tokens
        toks, done, _, _ = e.gen([1, 5, 6, 9], max_new=37)
        assert len(toks) == 37 and done[4] == "length", (len(toks), done)
        e.close()


@test
def sampling_seed_drafts_and_bias():
    s = script(TMP / "s3.txt", [([5, 6], long_reply(120))])
    runs = {}
    for name, args in (("plain", []), ("drafts", ["--lookup", "15", "--spec", "4"])):
        e = Engine(args, Q4E_MOCK_SCRIPT=s)
        runs[name] = e.gen([1, 5, 6], max_new=60, keys="temperature=1.0 seed=7")[0]
        again = e.gen([1, 5, 6], max_new=60, keys="temperature=1.0 seed=7")[0]
        other = e.gen([1, 5, 6], max_new=60, keys="temperature=1.0 seed=8")[0]
        assert runs[name] == again and runs[name] != other, name
        e.close()
    # a draft is accepted where the request's own draw equals it: the same draws, the same reply
    assert runs["plain"] == runs["drafts"], (runs["plain"][:10], runs["drafts"][:10])
    greedy = long_reply(120)
    assert runs["plain"] != greedy[:60]
    e = Engine(["--lookup", "15"])
    # greedy with a bias: the reply's 1000 banned, so 1001 (8) wins over 1007 (7.5), and then again (the toy reply starts over)
    assert e.gen([1, 2, 3], max_new=3, keys="logit_bias=1000:-100")[0] == [1001, 1001, 1001]
    assert e.gen([1, 2, 3], max_new=1, keys="logit_bias=1000:-100,1001:-5.5")[0] == [1007]
    # top_k=1 is greedy whatever the temperature
    assert e.gen([1, 2, 3], max_new=5, keys="temperature=2.0 top_k=1 seed=3")[0] == FALLBACK[:5]
    e.close()


@test
def conversation_reuse():
    e = Engine(Q4E_MOCK_CKPT=256)
    p = list(range(5000, 5300))
    toks, done, resume, _ = e.gen(p)
    assert resume == 0
    # the next turn extends the whole conversation: everything the engine holds is reused (the last reply token was never read)
    nxt = p + toks + [7, 7, 7]
    _, done, resume, _ = e.gen(nxt)
    assert resume == len(p) + len(toks) - 1, (resume, len(p), len(toks))
    assert int(done[7]) == resume and int(done[1]) == len(nxt)
    # a prompt that parts from it at 280: back to the recurrent states' copy at 256
    _, _, resume, _ = e.gen(p[:280] + [1, 2, 3])
    assert resume == 256, resume
    # the same prompt again: all but its last token
    q = p[:280] + [1, 2, 3]
    _, _, resume, _ = e.gen(q)
    assert resume == 256, resume   # the engine held the reply after q too, so it went back to its copy
    e.close()


@test
def stop_while_writing():
    s = script(TMP / "s4.txt", [([5, 6], list(range(3000, 3400)))])
    e = Engine(["--spec", "4"], Q4E_MOCK_SCRIPT=s, Q4E_MOCK_TOKEN_MS=20)
    t0 = time.time()
    toks, done, _, _ = e.gen([5, 6], max_new=1000, stop_after=5)
    assert done[4] == "cancel" and 5 <= len(toks) < 60, (len(toks), done)
    assert time.time() - t0 < 3
    assert int(done[0]) == len(toks)
    # the engine goes on with the next request
    assert e.gen([1, 2, 3])[0] == FALLBACK + [EOS]
    e.close()


@test
def stop_while_reading():
    e = Engine(Q4E_MOCK_CHUNK=64, Q4E_MOCK_CHUNK_MS=40)
    p = list(range(10000, 12000))
    t0 = time.time()
    toks, done, _, pps = e.gen(p, stop_on_pp=True)
    assert toks == [] and done[4] == "cancel" and done[0] == "0", done
    read = int(done[1])
    assert 0 < read < len(p) and time.time() - t0 < 2, (read, time.time() - t0)
    f = pps[0].split()
    assert len(f) == 5 and int(f[2]) == len(p), pps[0]
    # the part read stays: a prompt that goes on from it reads only the rest
    _, _, resume, _ = e.gen(p[:300])
    assert resume == read, (resume, read)
    e.close()


@test
def stop_before_a_request_does_not_cancel_it():
    e = Engine()
    e.send("STOP")
    toks, done, _, _ = e.gen([1, 2, 3])
    assert done[4] == "stop" and toks == FALLBACK + [EOS]
    # a STOP right behind the request's line cancels that request
    e.send("GEN 100 1,2,3\nSTOP")
    lines = []
    while not (lines and lines[-1].startswith("DONE")):
        lines.append(e.line())
    assert lines[-1].split()[5] == "cancel", lines
    e.close()


@test
def refused_lines():
    e = Engine()
    for bad in ("GEN x 1,2", "GEN 5 temperature=abc 1,2", "GEN 5 999999999", "GEN 5 1,,2", "GEN 0 1,2", "GEN 5 temperature=1 top_p=0 1",
                "GEN 5 logit_bias=3:200 1", "GEN 5 prefill=1 1,2", "GEN 5000 1,2,3", "BGEN 0 5 1,2", "GENI 5 x.sve 1,2", "VRAM 100",
                "HELLO", "GEN 5 1,2 3"):
        e.send(bad)
        line = e.line()
        assert line.startswith("ERR "), (bad, line)
    # keys q4e has nothing for are taken (said once on stderr)
    toks, done, _, _ = e.gen([1, 2, 3], max_new=4, keys="ckpt=0 keep=12 pin=7 logprobs=3 pcie_frac=0.5")
    assert toks == FALLBACK[:4], toks
    e.close()


@test
def quit_and_end_of_input():
    e = Engine()
    assert e.close() == 0
    e = Engine()
    e.p.stdin.close()
    assert e.p.wait(timeout=5) == 0
    # the requests queued before the end of stdin are answered, as a script that pipes them in expects
    e = Engine()
    e.send("GEN 100 1,2,3\nGEN 2 4,5")
    e.p.stdin.close()
    assert e.p.wait(timeout=5) == 0
    lines = []
    while not lines or lines[-1] is not None:
        lines.append(e.line())
    assert [x.split()[5] for x in lines[:-1] if x.startswith("DONE")] == ["stop", "length"], lines


def main():
    if not Path(MOCK).exists():
        sys.exit(f"no {MOCK}: build it with serve/build_mock.sh")
    failed = 0
    for fn in TESTS:
        t0 = time.time()
        try:
            fn()
            print(f"ok    {fn.__name__} ({time.time() - t0:.1f} s)")
        except Exception as ex:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}: {type(ex).__name__}: {ex}")
    print(f"{len(TESTS) - failed} of {len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
