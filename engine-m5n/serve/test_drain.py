# test_drain.py: a reply the server fails on must not leave its rest to the next request. Without the cards: this file is also the
# engine (it answers GEN from a script). Three replies that end early, each streamed and whole, and a plain question after each:
#   left        the client goes away halfway
#   surrogate   a tool call with "\ud800" in its arguments: the reply carries it as an escape
#   failure     an exception in the server halfway through a reply: an error, and the engine's late tokens go to nobody
#   python3 serve/test_drain.py NANO.gguf      (m5n_tok built: see README)
import json, os, queue, runpy, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
D = os.path.dirname(os.path.abspath(__file__))
SERVER = os.environ.get("TEST_SERVER", os.path.join(D, "m5n_server.py"))

if "--serve" in sys.argv:   # the engine: request n gets reply n. A None in it: the rest comes only after a STOP (or 3 s without one)
    lines, stop = queue.Queue(), threading.Event()
    def read():
        for s in sys.stdin.buffer:
            stop.set() if s.strip() == b"STOP" else lines.put(s)
        os._exit(0)
    def say(s):
        print(s, flush=True)
    threading.Thread(target=read, daemon=True).start()
    say("READY 4096 stop")
    for i, reply in enumerate(json.load(open(os.environ["TEST_REPLIES"]))):
        while not lines.get().startswith(b"GEN "):
            pass
        stop.clear()
        say("RESUME 0")
        for t in reply:
            if t is None:
                open(f"{os.environ['TEST_REPLIES']}.{i}", "w").close()   # (the test sees that it waits)
                if not stop.wait(3):
                    print("test_drain: no STOP came", file=sys.stderr, flush=True)
                time.sleep(0.3)   # late: the queue is empty when the server starts to drain it
            else:
                say(f"T {t}")
        n = sum(t is not None for t in reply)
        say(f"DONE {n} 10 1.0 1.0 {'cancel' if stop.is_set() else 'stop'} 0 0 0")
    threading.Event().wait()

if "--server" in sys.argv:   # the server, with a json.loads that fails on one tool call's arguments
    sys.argv.remove("--server")
    loads = json.loads
    def failing(s, *a, **k):
        if s == '{"fail": "here"}':
            raise RuntimeError("made to fail")
        return loads(s, *a, **k)
    json.loads = failing
    sys.argv[0] = SERVER
    runpy.run_path(SERVER, run_name="__main__")
    sys.exit()

M = sys.argv[1]
sys.argv = ["m5n_server.py", "--port", "1", "--model", M, "--engine", "/bin/true", "--tok", os.path.join(D, "m5n_tok")]
tok = runpy.run_path(SERVER, run_name="test")["TOK"]
def ids(text):
    return tok.ids(text, False)
left = ids("The client leaves in the middle of this. " * 20) + [None] + ids("The end of the bad reply.") + [2]
late = ids('[TOOL_CALLS]note[ARGS]{"text": "the end of the bad reply"}') + [2]
surrogate = ids('[TOOL_CALLS]note[ARGS]{"text": "\\ud800"}') + late
failure = ids('[TOOL_CALLS]note[ARGS]{"fail": "here"}[TOOL_CALLS]') + [None] + late
good = [ids(f"Answer {i}.") + [2] for i in range(6)]
tok.p.stdin.close()
tok.p.wait(10)

def request(port, stream):
    return urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps({"stream": stream, "messages": [
        {"role": "user", "content": "hello"}]}).encode(), {"Content-Type": "application/json"})

def leave(port, stream, waits):
    """a client that goes away halfway: once the engine waits (it made this file), and with a part of the stream not read"""
    r = request(port, stream)
    with socket.create_connection(("127.0.0.1", port), timeout=20) as c:
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(r.data) + r.data)
        if stream and not c.recv(256):
            raise RuntimeError("the server closed the stream")
        t_end = time.monotonic() + 20
        while not os.path.exists(waits):
            if time.monotonic() > t_end:
                raise RuntimeError("the reply did not start")
            time.sleep(0.05)

def ask(port, stream):
    """(the reply's text, its tool calls' arguments, its error)"""
    try:
        got = urlopen(request(port, stream), timeout=20).read().decode()
    except urllib.error.HTTPError as ex:
        return "", [], json.loads(ex.read())["error"]["message"]
    parts = [json.loads(s[6:]) for s in got.split("\n\n") if s.startswith("data: {")] if stream else [json.loads(got)]
    text, calls, error = "", [], None
    for p in parts:
        if "error" in p:
            error = p["error"]["message"]
            continue
        m = p["choices"][0]["delta" if stream else "message"]
        text += m.get("content") or ""
        calls += [c["function"]["arguments"] for c in m.get("tool_calls") or []]
    return text, calls, error

urlopen = urllib.request.build_opener(urllib.request.ProxyHandler({})).open   # (no proxy to 127.0.0.1)
failed = 0
with tempfile.TemporaryDirectory() as tmp, open(os.path.join(tmp, "log"), "w+") as log, socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    replies, engine = os.path.join(tmp, "replies.json"), os.path.join(tmp, "engine")
    with open(replies, "w") as f:
        json.dump([x for i, bad in enumerate((left, left, surrogate, surrogate, failure, failure)) for x in (bad, good[i])], f)
    with open(engine, "w") as f:
        f.write(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.abspath(__file__)}" --serve\n')
    os.chmod(engine, 0o755)
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--server", "--port", str(port), "--model", M, "--engine", engine,
                          "--tok", os.path.join(D, "m5n_tok")], env=dict(os.environ, TEST_REPLIES=replies), stderr=log)
    try:
        t_end = time.monotonic() + 60
        while True:
            if p.poll() is not None or time.monotonic() > t_end:
                raise RuntimeError("the server did not start")
            try:
                urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                time.sleep(0.2)
        end = json.dumps({"text": "the end of the bad reply"})
        def check(what, got, want):
            global failed
            failed += got != want
            print("PASS" if got == want else "FAIL", what, "" if got == want else f"{got!r}, not {want!r}")
        for i in range(6):
            stream, name = i % 2 == 0, ("left", "surrogate", "failure")[i // 2]
            what = f"{name}, {'streamed' if stream else 'whole'}: "
            if name == "left":
                leave(port, stream, f"{replies}.{2 * i}")
            else:
                check(what + "the reply", ask(port, stream), ("", ['{"text": "\\ud800"}', end], None) if name == "surrogate" else ("", [], "made to fail"))
            check(what + "the next request's own reply", ask(port, False), (f"Answer {i}.", [], None))
        log.seek(0)
        check("the engine was told to stop each time", log.read().count("no STOP came"), 0)
    except Exception as ex:
        failed += 1
        print(f"FAIL {ex!r}")
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        if failed:
            log.seek(0)
            print(log.read()[-1500:])
sys.exit(failed > 0)
