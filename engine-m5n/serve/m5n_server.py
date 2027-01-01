#!/usr/bin/env python3
"""m5n_server.py --port N [--host H] [--alias A] --model NANO.gguf [-c CTX] --engine m5n --tok m5n_tok   (19 Dec 2026)

An OpenAI-compatible HTTP server for Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on engine-m5n, also answering what a llama-server
client (our node and bridge) asks: /health (loaded: false while the engine loads), /props, /slots, /tokenize, /apply-template,
/metrics, /v1/models and /v1/chat/completions with and without "stream".

- The engine is `m5n --serve --native MODEL --max-context CTX`, q4e's line protocol on its stdin / stdout (q4e_serve.hpp): token
  ids only. It keeps one conversation and goes back to a snapshot of its recurrent states where a new prompt parts from it.
- The prompt is the GGUF's own Jinja chat template (Mistral's: [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS] with the
  reasoning effort low / high / max, [INST] ... [/INST], [THINK] ... [/THINK], [TOOL_CALLS]name[ARGS]{json}, [TOOL_RESULTS]),
  rendered as transformers does (sandboxed, trim_blocks, lstrip_blocks, tojson without ASCII escapes) with an empty bos_token:
  the tokenizer adds the BOS the vocabulary asks for.
- Tokens come from m5n_tok (llama.cpp's own tekken tokenizer, the vocabulary only, a process that stays up); text back from the
  GGUF's vocabulary (GPT-2 byte level).
- The reply: [THINK] ... [/THINK] streams as reasoning_content, the rest as content, each [TOOL_CALLS]name[ARGS]{json} as a
  tool call. EOS (</s>) ends it.
- Effort: reasoning_effort or chat_template_kwargs.reasoning_effort; none / minimal / low -> low, medium / high -> high,
  xhigh / max -> max; none given: M5N_EFFORT (high, the template's own default).
- Drafts: M5N_LOOKUP=3 has the engine verify prompt-lookup drafts (the conversation's own earlier tokens) in windows of up to 4.
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: M5N_TEMP (0.7) and M5N_TOP_P (0.95).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
- Pictures (--mmproj, 20 Dec): data: URLs; the engine encodes them on the cards (24 Dec; --vis-on cpu: m5n_vis on the CPU), cached
  by hash, and reads their rows by GENI
  (--vision). SIGTERM stops the engine and the tokenizer too.
"""
import argparse
import base64
import codecs
import collections
import ctypes
import json
import os
import queue
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import hashlib
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def ctx_arg(s):
    """-c: a count of positions, or 128k / 256k / 512k / 768k / 1m (k = 1024; all tested, 128k the default). A position takes memory from the
    expert slots only once the conversation reaches it (M5N_KVGROW); past 128k it is 2 KB a card and 8 KB of RAM (M5N_KVRAM)"""
    t = s.strip().lower()
    n = int(t[:-1]) * 1024 if t.endswith("k") else int(t[:-1]) * 1048576 if t.endswith("m") else int(t)
    if not 8192 <= n <= 1048576:
        raise argparse.ArgumentTypeError(f"-c {s}: from 8192 to 1048576 (1m, the model's own) positions")
    return n


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--alias", default="mistral5-nano")
ap.add_argument("--model", required=True)
ap.add_argument("-c", "--ctx", type=ctx_arg, default=131072, help="128k (default), 256k, 512k, 768k or 1m, or a count of positions")
ap.add_argument("--engine", required=True, help="engine-m5n's m5n")
ap.add_argument("--tok", required=True, help="m5n_tok (the tokenizer that stays up)")
ap.add_argument("--mmproj", default="", help="the model's vision projector (mmproj GGUF): pictures")
ap.add_argument("--vis-on", choices=["cards", "cpu"], default=os.environ.get("M5N_VIS_ON", "cards"),
                help="where pictures are encoded: by the engine on the cards, or by m5n_vis on the CPU (also the way out when the cards cannot)")
ap.add_argument("--vis", default="", help="m5n_vis (default: beside --tok)")
ap.add_argument("--vis-threads", type=int, default=int(os.environ.get("M5N_VIS_THREADS", "14")))
ap.add_argument("--vis-max-tokens", type=int, default=int(os.environ.get("M5N_VIS_MAX_TOKENS", "1024")),
                help="a picture's most encoder rows (a bigger one is scaled down: the CPU encode takes about 60 ms a row)")
ap.add_argument("--no-webui", action="store_true", help="disable the Strata web interface")
A, _unknown = ap.parse_known_args()

import gguf  # noqa: E402  (llama.cpp's gguf-py, in the venv that runs this)
import jinja2  # noqa: E402
import jinja2.sandbox  # noqa: E402

EOS, T_INST, T_INST_END, T_TOOL_CALLS, T_ARGS, T_CALL_ID, T_THINK, T_THINK_END = 2, 3, 4, 9, 32, 33, 34, 35
EFFORT = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max",
          "max": "max", "maximum": "max"}
EFFORT_DEFAULT = os.environ.get("M5N_EFFORT", "high")
TEMP_DEFAULT = float(os.environ.get("M5N_TEMP", "0.7"))
LOOKUP = int(os.environ.get("M5N_LOOKUP", "0"))   # drafts a window from the conversation itself (0: none; 3: a window of 4)
TOP_P_DEFAULT = float(os.environ.get("M5N_TOP_P", "0.95"))
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600
# The engine (src/q4e_serve.cpp) refuses a GEN unless prompt + max_new + 8 fit the context: the server keeps the same
# 8 positions free, so a shortened answer is never refused, and a prompt with no room left gets a 400 (#74).
ENGINE_SPARE = 8

r = gguf.GGUFReader(A.model)
f = r.fields["tokenizer.ggml.tokens"]
TOKS = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
tt = r.fields["tokenizer.ggml.token_type"]
TYPES = [int(tt.parts[i][0]) for i in tt.data]
tf = r.fields.get("tokenizer.chat_template")
TEMPLATE = bytes(tf.parts[tf.data[0]]).decode("utf-8")
del r, f, tt, tf
CONTROL = {i for i, t in enumerate(TYPES) if t == 3}
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(i):
    t = TOKS[i]
    return t.encode() if i in CONTROL else bytes(BYTEDEC.get(ch, ord("?")) for ch in t)


# ------------------------------------------------------------------ the template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _encoded(obj):
    """JSON for the wire. A lone surrogate (a tool call with "\\ud800" in its arguments) has no UTF-8 bytes: it stays an escape."""
    try:
        return json.dumps(obj, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        return json.dumps(obj).encode()


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = _tojson
_env.globals["raise_exception"] = _raise
TMPL = _env.from_string(TEMPLATE)


def _part_text(p):
    if not isinstance(p, dict):
        return {"type": "text", "text": str(p)}
    ty = p.get("type")
    if ty in ("text", "input_text", "output_text"):
        return {"type": "text", "text": p.get("text") or ""}
    if ty in ("image_url", "image", "input_image"):
        return {"type": "text", "text": "[image: this server was started without --mmproj]"}
    if ty == "thinking":
        return {"type": "thinking", "thinking": p.get("thinking") or ""}
    return {"type": "text", "text": p.get("text") or json.dumps(p, ensure_ascii=False)}


def clean_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        m = dict(m)
        role = m.get("role") or "user"
        if role == "developer":
            role = "system"
        m["role"] = role
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [_part_text(p) for p in c]
            if role != "assistant":   # thinking parts only in the assistant's messages
                m["content"] = [p if p["type"] == "text" else {"type": "text", "text": p.get("thinking", "")} for p in m["content"]]
        elif c is not None and not isinstance(c, str):
            m["content"] = json.dumps(c, ensure_ascii=False)
        if role == "assistant":
            calls = []
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = (tc or {}).get("function") or {}
                calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": fn.get("name") or "", "arguments": fn.get("arguments") or {}}})
            if calls:
                m["tool_calls"] = calls
        out.append(m)
    return out


def effort_of(body):
    v = body.get("reasoning_effort")
    if v is None:
        v = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")


def render(messages, tools, effort, bos=""):
    tl = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type", "function") == "function":
            fn = t.get("function", t)
            tl.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                         "parameters": fn.get("parameters") or {}}})
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       eos_token="</s>", add_generation_prompt=True)


# ------------------------------------------------------------------ the tokenizer (m5n_tok, kept up)
def _pdeath():
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG: this server gone, the child goes
    except Exception:
        pass


class Tok:
    def __init__(self):
        self.lock = threading.Lock()
        self.p = None

    def ids(self, text, bos):
        s = self.csv(text, bos)[1]
        return [int(x) for x in s.split(b",")] if s else []

    def csv(self, text, bos):
        """The text's token ids as the engine's GEN line takes them: (how many, b"ID,ID,..."). 27 Dec: m5n_tok keeps the ids of the pieces it has
        seen, and nothing here goes over them one by one (a 25k prompt of a running conversation: 150-300 ms -> a few)."""
        b = text.encode("utf-8")
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                # no PR_SET_PDEATHSIG here: it fires when the THREAD that started the child ends (a request's), and the next
                # request found the tokenizer killed under it (19 Dec). m5n_tok ends by itself when its stdin closes.
                self.p = subprocess.Popen([A.tok, "--model", A.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                ready = self.p.stdout.readline()
                if not ready.startswith(b"ready"):
                    raise RuntimeError("m5n_tok did not start")
            self.p.stdin.write(f"{len(b)} {1 if bos else 0} t\n".encode() + b)
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
            if ans and ans[0] == b"okt":
                n, k = int(ans[1]), int(ans[2])
                out = self.p.stdout.read(k + 1)[:k]
                if len(out) != k:
                    raise RuntimeError("m5n_tok: a short answer")
                return n, out
        if not ans or ans[0] != b"ok":
            raise RuntimeError("m5n_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
        return len(ans) - 1, b",".join(ans[1:])   # (an m5n_tok built before 27 Dec)


TOK = Tok()


# ------------------------------------------------------------------ pictures (--mmproj; 20 Dec): m5n_vis kept up, the engine's GENI
IMG_PAD = 10                      # [IMG]: the engine's image_pad; a picture is a run of them (the engine gives them their rows), or of
                                  # another control token when the text has a literal [IMG] (prompt_ids)
IMG_RE = re.compile("(\\d+)")   # a picture's place in the rendered prompt (private-use characters around its index)


def _img_source(p):
    v = p.get("image_url", p.get("image", p.get("url")))
    if isinstance(v, dict):
        v = v.get("url", v.get("data"))
    if not isinstance(v, str) or not v:
        raise ValueError("an image part without a url")
    if v.startswith("data:"):
        head, _, b64 = v.partition(",")
        if ";base64" not in head:
            raise ValueError("an image data: URL that is not base64")
        return base64.b64decode(b64)
    raise ValueError("images are taken as data: URLs only")


def take_images(messages):
    """The messages with each picture replaced by a text marker (its index), and the pictures' bytes in that order."""
    pics, out = [], []
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
                    pics.append(_img_source(p))
                    parts.append({"type": "text", "text": f"{len(pics) - 1}"})
                else:
                    parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out, pics


class Pic:
    def __init__(self, sha):
        self.sha = sha
        self.n, self.post = 0, []   # its rows, the token ids that follow it
        self.pix = self.rows = None   # files: the prepared pixels (--vis-on cards), the encoder's rows


VIS_DIR_MIN = 1 << 30    # /dev/shm is used for the pictures' files when it has this much free
VIS_DIR_KEEP = 256 << 20  # the cache of pictures gives up its oldest ones while less than this is free


def free_bytes(d):
    try:
        st = os.statvfs(d)
        return st.f_bavail * st.f_frsize
    except OSError:
        return 0


class Vis:
    """Pictures become rows (the SVE1 records GENI reads), kept by the hash of the picture's bytes: a conversation's next turn sends the
    same picture again without a second encode. m5n_vis, kept up, prepares the pixels and the engine encodes them (its VIS command, under
    LOCK); with --vis-on cpu, or when the engine refuses, m5n_vis (another process, mtmd on the CPU) makes the rows."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cards = A.vis_on == "cards"
        self.p = {}   # "pixels" / "rows" -> m5n_vis in that mode
        bases = [d for d in (os.environ.get("M5N_VIS_DIR"), "/dev/shm", tempfile.gettempdir()) if d and os.path.isdir(d)]
        for base in dict.fromkeys(bases):   # what a server that was killed left there
            for d in os.listdir(base):
                m = re.fullmatch(r"m5n-vis-pid(\d+)-\w+", d)
                if m and not os.path.exists("/proc/" + m[1]):
                    shutil.rmtree(os.path.join(base, d), ignore_errors=True)
        # A picture's rows take 10-15 MB and up to 32 are kept, so a small /dev/shm (Docker gives a container 64 MB) fills up and the
        # writes fail with ENOSPC. M5N_VIS_DIR if given, else /dev/shm when it has VIS_DIR_MIN free, else the temporary directory.
        base = bases[0] if os.environ.get("M5N_VIS_DIR") else next((d for d in bases if free_bytes(d) >= VIS_DIR_MIN), max(bases, key=free_bytes))
        if base != "/dev/shm":
            print(f"m5n_server: pictures' files in {base} (/dev/shm: {free_bytes('/dev/shm') >> 20} MiB free)", file=sys.stderr, flush=True)
        self.dir = tempfile.mkdtemp(prefix=f"m5n-vis-pid{os.getpid()}-", dir=base)
        self.cache = {}   # sha -> Pic; insertion order = age
        self.exe = A.vis or os.path.join(os.path.dirname(os.path.abspath(A.tok)), "m5n_vis")

    def _ask(self, mode, data, sha):   # the file it wrote and the numbers of its answer: rows, ms, the ids after the picture
        p = self.p.get(mode)
        if p is None or p.poll() is not None:
            cmd = [self.exe, "--model", A.model, "--mmproj", A.mmproj, "--threads", str(A.vis_threads), "--max-tokens", str(A.vis_max_tokens)]
            p = self.p[mode] = subprocess.Popen(cmd + (["--pixels"] if mode == "pixels" else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))   # (it ends with its stdin; a death signal would come with this thread)
            first = p.stdout.readline().split()
            if first != ([b"ready", b"pixels"] if mode == "pixels" else [b"ready"]):
                p.kill()
                raise RuntimeError("m5n_vis did not start" + (" (an older build without --pixels?)" if first == [b"ready"] else ""))
        pic, out = os.path.join(self.dir, sha + ".img"), os.path.join(self.dir, sha + (".pix" if mode == "pixels" else ".sve"))
        with open(pic, "wb") as f:
            f.write(data)
        try:
            p.stdin.write(f"{out}\t{pic}\n".encode())
            p.stdin.flush()
            ans = p.stdout.readline().decode("utf-8", "replace").split()
        finally:
            os.unlink(pic)
        if not ans or ans[0] != "ok":
            raise RuntimeError("m5n_vis: " + (" ".join(ans[1:12]) or "it ended"))
        return out, [int(x) for x in ans[1:]]

    def prepare(self, data):
        """What the prompt needs of a picture: how many rows it has and the ids after it (with --vis-on cpu its rows too)."""
        sha = hashlib.sha256(data).hexdigest()
        with self.lock:
            if sha in self.cache:
                pic = self.cache[sha] = self.cache.pop(sha)
                return pic
            pic = Pic(sha)
            if self.cards:
                try:
                    pic.pix, v = self._ask("pixels", data, sha)
                except (RuntimeError, OSError) as ex:
                    if "cannot read the picture" in str(ex):
                        raise ValueError(str(ex))
                    print(f"m5n_server: {ex}; the picture on the CPU", file=sys.stderr, flush=True)
            if pic.pix is None:
                pic.rows, v = self._ask("rows", data, sha)
                print(f"m5n_server: a picture, {v[0]} rows in {v[1]} ms on the CPU", file=sys.stderr, flush=True)
            pic.n, pic.post = v[0], v[2:]
            self.cache[sha] = pic
            return pic

    def rows(self, data):
        """A picture's rows file; the caller holds LOCK (the engine is free)."""
        pic = self.prepare(data)
        if pic.rows:
            return pic.rows
        out = os.path.join(self.dir, pic.sha + ".sve")
        ENGINE.send(f"VIS {pic.pix}\t{out}")
        ans = None
        while ans is None:
            ans = ENGINE.line(1.0)
        if ans.startswith("VIS "):
            pic.rows = out
            print(f"m5n_server: a picture, {pic.n} rows in {ans.split()[2]} ms on the cards", file=sys.stderr, flush=True)
        else:
            print(f"m5n_server: {ans}; the picture on the CPU", file=sys.stderr, flush=True)
            with self.lock:
                pic.rows, v = self._ask("rows", data, pic.sha)
            if v[0] != pic.n:
                pic.rows = None
                raise RuntimeError(f"m5n_vis: {v[0]} rows where the prompt has {pic.n}")
            print(f"m5n_server: a picture, {v[0]} rows in {v[1]} ms on the CPU", file=sys.stderr, flush=True)
        os.unlink(pic.pix)
        pic.pix = None
        return pic.rows

    def trim(self):   # the 32 used last stay, fewer when the directory runs short of room (LOCK held: no request is about to read a file)
        with self.lock:
            while len(self.cache) > 32 or (len(self.cache) > 1 and free_bytes(self.dir) < VIS_DIR_KEEP):
                pic = self.cache.pop(next(iter(self.cache)))
                for f in (pic.pix, pic.rows):
                    try:
                        if f:
                            os.unlink(f)
                    except OSError:
                        pass

    def embeddings(self, datas, alive):
        """The file for GENI: the pictures' records in prompt order. Under LOCK."""
        emb = tempfile.NamedTemporaryFile(prefix="geni-", suffix=".sve", dir=self.dir, delete=False)
        try:
            with emb:
                for d in datas:
                    alive()
                    with open(self.rows(d), "rb") as g:
                        emb.write(g.read())
        except BaseException:
            os.unlink(emb.name)
            raise
        self.trim()
        return emb.name


VIS = None


def prompt_ids(text, pics):
    """The rendered prompt's token ids (how many, b"ID,ID,..."); with pictures also their bytes in prompt order and their keys (img_keys: a hash
    of each picture's bytes, so a later turn's prefix matches without its rows)
    and the token its cells are made of."""
    if not pics:
        return TOK.csv(text, True), None, None, None
    if VIS is None:
        raise ValueError("this server was started without --mmproj: no pictures")
    pieces = IMG_RE.split(text)
    n, ids, datas, keys, spans = 0, [], [], [], []
    for j, piece in enumerate(pieces):
        if j % 2 == 0:
            if piece or j == 0:
                k, s = TOK.csv(piece, j == 0)
                if k:
                    n += k
                    ids.append(s)
        else:
            pic = VIS.prepare(pics[int(piece)])
            spans.append((len(ids), pic.n, pic.post))
            n += pic.n + len(pic.post)
            ids.append(None)   # its cells, once the whole text is known (below)
            datas.append(pics[int(piece)])
            keys.append(pic.sha[:16])
    # The cells are a run of IMG_PAD ([IMG]). When the text has that token too (a literal "[IMG]" in a message, a file or a tool's
    # result) the engine would take it for a picture: then the cells get a control token that this prompt does not have, and GENI says
    # which (img_pad=N). It never reaches the model: the engine gives every cell its picture's row. Otherwise nothing is sent, so
    # ordinary pictures work with an engine built before img_pad too.
    pad, cell = IMG_PAD, b"%d" % IMG_PAD
    text_ids = [s for s in ids if s is not None] + [b",".join(b"%d" % t for t in post) for _, _, post in spans]
    if any(b"," + cell + b"," in b"," + s + b"," for s in text_ids):
        seen = set()
        for s in text_ids:
            seen.update(s.split(b","))
        pad = next((i for i in sorted(CONTROL) if b"%d" % i not in seen), None)
        if pad is None:
            raise RuntimeError("no unused control token for the pictures' cells")
        cell = b"%d" % pad
    for at, count, post in spans:
        ids[at] = b",".join([cell] * count + [b"%d" % t for t in post])
    return (n, b",".join(ids)), datas, keys, pad

# ------------------------------------------------------------------ the engine (q4e's line protocol)
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "t_start": 0.0,
         "info": ""}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0,
         "draft_accepted": 0, "draft_offered": 0}
LOCK = threading.RLock()

# Speed-graph history, sampled server-side once a second. Decode is a 2 s sliding-window rate;
# prefill is the cumulative mean over newly read tokens, frozen while generating.
HISTORY = 60
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25
SPEED_KEPT = 500
MON_HIST = {"tok_s": collections.deque(maxlen=HISTORY), "prefill_tok_s_mean": collections.deque(maxlen=HISTORY),
            "disk_read_mb": collections.deque(maxlen=HISTORY), "disk": {}}
SPEED_WIN = collections.deque(maxlen=SPEED_KEPT)
LIVE_RATE = {"tok_s": None, "prefill_tok_s_mean": None, "disk_read_mb": None, "disk_write_mb": None, "disks": {}}
_DISK_PREV = None
_DISK_SKIP = re.compile(r"(?:^|[a-z])\dp\d+$|^sd[a-z]+\d+$|^vd[a-z]+\d+$|^hd[a-z]+\d+$|^dm-\d+$|^loop\d+$|^ram\d+$")
_RATE_WIN = collections.deque()
_RATE_REQUEST = None


def _monitor_sample():
    global _RATE_REQUEST
    now = time.time()
    st = dict(STATE)
    # A new request can start before the sampler sees its zero-token reading phase.
    # Never difference its token count against the previous request's window.
    request = (st.get("requests"), st.get("t_start"))
    if request != _RATE_REQUEST:
        _RATE_WIN.clear()
        _RATE_REQUEST = request
    generating = bool(st.get("busy")) and st.get("n_decoded", 0) > 0
    reading = bool(st.get("busy")) and not st.get("n_decoded")
    if generating:
        if _RATE_WIN and st["n_decoded"] < _RATE_WIN[-1][1]:
            _RATE_WIN.clear()
        _RATE_WIN.append((now, st["n_decoded"]))
        while _RATE_WIN and now - _RATE_WIN[0][0] > RATE_WINDOW_S:
            _RATE_WIN.popleft()
        if len(_RATE_WIN) >= 2 and _RATE_WIN[-1][0] - _RATE_WIN[0][0] >= RATE_MIN_SPAN_S:
            rate = (_RATE_WIN[-1][1] - _RATE_WIN[0][1]) / (_RATE_WIN[-1][0] - _RATE_WIN[0][0])
        else:
            rate = st["n_decoded"] / max(RATE_MIN_SPAN_S, now - st["t_start"]) if st.get("t_start") else 0.0
        LIVE_RATE["tok_s"] = round(rate, 1)
        MON_HIST["tok_s"].append(round(rate, 2))
    else:
        LIVE_RATE["tok_s"] = None
        _RATE_WIN.clear()
        MON_HIST["tok_s"].append(0.0)
    if reading:
        elapsed = now - st["t_start"] if st.get("t_start") else 0.0
        LIVE_RATE["prefill_tok_s_mean"] = round(st["n_done"] / elapsed, 1) if st.get("n_done") and elapsed > 0 else None
        MON_HIST["prefill_tok_s_mean"].append(round(st["n_done"] / elapsed, 2) if st.get("n_done") and elapsed > 0 else 0.0)
    elif st.get("busy"):
        MON_HIST["prefill_tok_s_mean"].append(0.0)
    else:
        LIVE_RATE["prefill_tok_s_mean"] = None
        MON_HIST["prefill_tok_s_mean"].append(0.0)
    _disk_sample(now)


def _disk_totals():
    out = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if len(p) >= 10 and not _DISK_SKIP.search(p[2]):
                out[p[2]] = (int(p[5]), int(p[9]))
    return out


def _disk_zero():
    LIVE_RATE["disk_read_mb"] = LIVE_RATE["disk_write_mb"] = None
    LIVE_RATE["disks"] = {}
    MON_HIST["disk_read_mb"].append(0.0)
    for dq in MON_HIST["disk"].values():
        dq.append(0.0)


def _disk_sample(now):
    global _DISK_PREV
    try:
        totals = _disk_totals()
    except (OSError, ValueError):
        _disk_zero()
        return
    prev, _DISK_PREV = _DISK_PREV, (now, totals)
    if prev is None or now <= prev[0]:
        _disk_zero()
        return
    dt = now - prev[0]
    disks, read, write = {}, 0.0, 0.0
    for name, (r, w) in totals.items():
        pr, pw = prev[1].get(name, (r, w))
        rr, rw = round((r - pr) * 512 / dt / 2 ** 20, 2), round((w - pw) * 512 / dt / 2 ** 20, 2)
        disks[name] = {"read": rr, "write": rw}
        read += rr
        write += rw
        dq = MON_HIST["disk"].setdefault(name, collections.deque(maxlen=HISTORY))
        dq.append(rr)
    for name in list(MON_HIST["disk"]):
        if name not in totals:
            del MON_HIST["disk"][name]
    LIVE_RATE["disks"] = disks
    LIVE_RATE["disk_read_mb"] = round(read, 2)
    LIVE_RATE["disk_write_mb"] = round(write, 2)
    MON_HIST["disk_read_mb"].append(LIVE_RATE["disk_read_mb"])


def _monitor_loop():
    while True:
        try:
            _monitor_sample()
        except Exception:
            pass
        time.sleep(1.0)


def _speed_stats():
    rng, mean = {}, {}
    for key in ("decode", "prefill"):
        v = [r[key] for r in SPEED_WIN if r.get(key) not in (None, 0) and r[key] > 0]
        rng[key] = {"min": min(v), "max": max(v), "n": len(v)} if v else None
        mean[key] = round(sum(v) / len(v), 2) if v else None
    return {"range": rng, "mean": mean}


class Engine:
    max_context = A.ctx

    def __init__(self):
        self.ready = threading.Event()
        self._wait_cb = threading.local()
        self._spawn_q = queue.Queue()
        self._spawner = threading.Thread(target=self._spawn_loop, daemon=True)
        self._spawner.start()
        self._start()

    def _spawn_loop(self):
        # Keep one long-lived thread as Popen's parent so PR_SET_PDEATHSIG works on reloads too.
        while True:
            cmd, env, reply = self._spawn_q.get()
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        preexec_fn=_pdeath, env=env)
                reply.put((proc, None))
            except Exception as exc:
                reply.put((None, exc))

    def _spawn(self, cmd, env):
        reply = queue.Queue(maxsize=1)
        self._spawn_q.put((cmd, env, reply))
        proc, exc = reply.get()
        if exc is not None:
            raise exc
        return proc

    def _start(self):
        self.unloaded = False
        self.ready.clear()
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx)] + (["--vision"] if A.mmproj else [])
        if LOOKUP > 0:   # 21 Dec: prompt-lookup drafts verified in windows of up to 4 tokens (the same tokens, faster on repeats)
            cmd += ["--lookup", str(LOOKUP)]
        print("m5n_server: starting " + " ".join(cmd), file=sys.stderr, flush=True)
        env = dict(os.environ, M5N_MMPROJ=A.mmproj) if A.mmproj else None
        p = self._spawn(cmd, env)
        self.p = p
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, args=(p,), daemon=True)
        self.reader.start()

    def alive(self):
        return self.ready.is_set() and not self.unloaded

    @property
    def progress(self):
        return STATE["n_cache"] + STATE["n_done"], STATE["n_total"]

    def unload(self):
        # Strata holds the same lock as generation during load and unload.
        if self.unloaded:
            return
        self.unloaded = True
        self.ready.clear()
        STATE.update(ready=False, n_total=0, n_cache=0, n_done=0, n_decoded=0)
        p = self.p
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        self.reader.join()
        self.ready.clear()
        STATE["ready"] = False
        p.stdin.close()
        p.stdout.close()

    def restart(self):
        if self.unloaded:
            self._start()
        cb = getattr(self._wait_cb, "fn", None)
        deadline = time.monotonic() + 300
        while not self.ready.wait(timeout=1.0):
            if time.monotonic() >= deadline:
                raise RuntimeError("M5N did not finish loading in five minutes")
            if cb:
                cb()

    def _read(self, p):
        for line in p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                if not self.unloaded and self.p is p:
                    STATE["ready"] = True
                    self.ready.set()
                    print(f"m5n_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = p.wait()
        if self.unloaded or self.p is not p:
            return
        print(f"m5n_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
        os._exit(1)

    def send(self, s):
        self.p.stdin.write((s if isinstance(s, bytes) else s.encode()) + b"\n")
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self):
        """The rest of an answer nobody reads any more, up to its DONE or ERR: left in the queue, it would be the next request's.
        It returns in step or not at all: an engine that does not get there in 600 s is killed, and the server ends with it (_read)."""
        def late():
            try:
                print("m5n_server: no end of an answer 600 s after its STOP", file=sys.stderr, flush=True)
            finally:
                self.p.kill()
        t = threading.Timer(600, late)
        t.daemon = True
        try:
            t.start()
        except RuntimeError:   # no thread left for it
            self.p.kill()
        try:
            self.send("STOP")
        except OSError:   # the engine is gone, and the server is about to be
            pass
        while not (self.line(1.0) or "").startswith(("DONE ", "ERR ")):
            pass
        t.cancel()


ENGINE = None
WEB = None


def gen_line(ids, mx, body, emb=None, keys=None, img_pad=None):
    kv = [f"img_keys={','.join(keys)}"] if emb else []
    if emb and img_pad not in (None, IMG_PAD):
        kv.append(f"img_pad={img_pad}")

    def num(key, name, conv=float):
        v = body.get(key)
        if v is not None:
            try:
                kv.append(f"{name}={conv(v)}")
            except (TypeError, ValueError):
                pass

    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")
    num("temperature", "temperature")
    num("top_p", "top_p")
    num("top_k", "top_k", int)
    num("min_p", "min_p")
    num("repeat_penalty", "penalty_repeat")
    num("frequency_penalty", "penalty_freq")
    num("presence_penalty", "penalty_present")
    num("repeat_last_n", "penalty_last_n", int)
    num("seed", "seed", int)
    return " ".join(["GENI" if emb else "GEN", str(mx)] + kv + ([emb] if emb else [])).encode() + b" " + ids


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
class Parts:
    def __init__(self):
        self.mode = "c"          # c content, r reasoning, name / id / args inside a [TOOL_CALLS]
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.name, self.args = [], []
        self.calls = 0
        self.content_started = False

    def _flush(self, out):
        t = self.dec.decode(b"", final=True)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        if t:
            self._text(t, out)

    def _text(self, t, out):
        if self.mode == "r":
            out.append(("r", t))
        elif self.mode == "c":
            if not self.content_started:   # the answer's first characters after [/THINK]: no leading blank lines
                t = t.lstrip("\n")
                if not t:
                    return
                self.content_started = True
            out.append(("c", t))
        elif self.mode == "name":
            self.name.append(t)
        elif self.mode == "args":
            self.args.append(t)

    def _end_call(self, out):
        if self.mode in ("name", "args", "id"):
            name = "".join(self.name).strip()
            raw = "".join(self.args).strip()
            try:
                args = _encoded(json.loads(raw)).decode() if raw else "{}"
            except ValueError:
                args = raw
            if name:
                out.append(("tool", {"name": name, "arguments": args}))
                self.calls += 1
            self.name, self.args = [], []
            self.mode = "c"

    def feed(self, tok):
        out = []
        if tok in CONTROL:
            self._flush(out)
            if tok == T_THINK:
                self._end_call(out)
                self.mode = "r"
            elif tok == T_THINK_END:
                self.mode = "c"
            elif tok == T_TOOL_CALLS:
                self._end_call(out)
                self.mode = "name"
            elif tok == T_CALL_ID:
                if self.mode == "name":
                    self.mode = "id"
            elif tok == T_ARGS:
                if self.mode in ("name", "id"):
                    self.mode = "args"
            elif tok == EOS:
                self._end_call(out)
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._flush(out)
        self._end_call(out)
        return out


# ------------------------------------------------------------------ HTTP
class ClientDisconnected(Exception):
    pass


class ChatStream:
    def __init__(self, handler, cid, created):
        self.h = handler
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}
        self.last = time.monotonic()
        self.calls = 0

    def start(self):
        h = self.h
        h.close_connection = True
        h.connection.settimeout(10)
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.event({"role": "assistant", "content": None})

    def write(self, data):
        try:
            self.h.wfile.write(data)
            self.h.wfile.flush()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.last = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + _encoded(obj) + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            self.event({"reasoning_content" if kind == "r" else "content": val})
            return
        self.event({"tool_calls": [{"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                    "function": {"name": val["name"], "arguments": val["arguments"]}}]})
        self.calls += 1


def monitor_data():
    st, tot, ss = dict(STATE), dict(TOTALS), _speed_stats()
    return {"ready": st.get("ready", False), "busy": st.get("busy", False),
            "n_total": st.get("n_total", 0), "n_cache": st.get("n_cache", 0),
            "n_done": st.get("n_done", 0), "n_decoded": st.get("n_decoded", 0),
            "requests": st.get("requests", 0), "info": st.get("info", ""),
            "alias": A.alias, "model": A.model, "ctx": A.ctx,
            "drafter": f"prompt lookup ({LOOKUP})" if LOOKUP else "", "vision": bool(A.mmproj),
            "prompt_tokens": tot.get("prompt_tokens", 0), "prompt_seconds": tot.get("prompt_seconds", 0.0),
            "cached_tokens": tot.get("cached_tokens", 0), "predicted": tot.get("predicted", 0),
            "draft_accepted": tot.get("draft_accepted", 0), "draft_offered": tot.get("draft_offered", 0),
            "predicted_seconds": tot.get("predicted_seconds", 0.0),
            "tok_s": LIVE_RATE["tok_s"], "prefill_tok_s_mean": LIVE_RATE["prefill_tok_s_mean"],
            "disk_read_mb": LIVE_RATE["disk_read_mb"], "disk_write_mb": LIVE_RATE["disk_write_mb"],
            "disks": LIVE_RATE.get("disks", {}),
            "history": {"tok_s": list(MON_HIST["tok_s"]), "prefill_tok_s_mean": list(MON_HIST["prefill_tok_s_mean"]),
                        "disk_read_mb": list(MON_HIST["disk_read_mb"]),
                        "disk": {name: list(dq) for name, dq in MON_HIST["disk"].items()}},
            "speed_range": ss["range"], "speed_mean": ss["mean"]}


_MONITOR_HTML = None
_MONITOR_MTIME = None


def render_monitor():
    global _MONITOR_HTML, _MONITOR_MTIME
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor.html")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return _MONITOR_HTML or ""
    if _MONITOR_HTML is None or mtime != _MONITOR_MTIME:
        with open(path, encoding="utf-8") as f:
            _MONITOR_HTML = f.read()
        _MONITOR_MTIME = mtime
    return _MONITOR_HTML


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj.encode() if isinstance(obj, str) else _encoded(obj)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except ConnectionError:
            self.close_connection = True

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return self.rfile.read(n) if n > 0 else b""

    def _gone(self, streaming):
        poller = select.poll()
        poller.register(self.connection, 0 if streaming else select.POLLIN)
        for _, events in poller.poll(0):
            if events & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                return True
            if events & select.POLLIN:
                try:
                    return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True
        return False

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/monitor/data" and not A.no_webui:
            return self._send(200, monitor_data())
        if path in ("/", "/monitor") and not A.no_webui:
            return self._send(200, render_monitor(), "text/html; charset=utf-8")
        if path == "/health":
            if not STATE["ready"]:
                return self._send(503, {"status": "loading", "loaded": False, "error": {"message": "Loading model", "code": 503}})
            return self._send(200, {"status": "ok"})
        if path == "/props":
            return self._send(200, {"default_generation_settings": {"n_ctx": A.ctx, "params": {"temperature": TEMP_DEFAULT}},
                                    "total_slots": 1, "model_path": A.model, "model_alias": A.alias, "chat_template": TEMPLATE,
                                    "build_info": "m5n", "modalities": {"vision": bool(A.mmproj), "audio": False}})
        if path == "/slots":
            st = STATE
            reading = st["busy"] and not st["n_decoded"]
            return self._send(200, [{"id": 0, "id_task": st["requests"], "n_ctx": A.ctx, "is_processing": st["busy"],
                                     "n_prompt_tokens": st["n_cache"] + st["n_done"] if reading else st["n_total"],
                                     "n_prompt_tokens_processed": st["n_done"], "n_prompt_tokens_cache": st["n_cache"],
                                     "n_prompt_tokens_total": st["n_total"],
                                     "next_token": [{"n_decoded": st["n_decoded"], "has_next_token": st["busy"]}]}])
        if path == "/metrics":
            m = [("requests_processing", "gauge", 1 if STATE["busy"] else 0),
                 ("prompt_tokens_total", "counter", TOTALS["prompt_tokens"]),
                 ("prompt_seconds_total", "counter", round(TOTALS["prompt_seconds"], 6)),
                 ("prompt_tokens_cached_total", "counter", TOTALS["cached_tokens"]),
                 ("tokens_predicted_total", "counter", TOTALS["predicted"]),
                 ("tokens_predicted_seconds_total", "counter", round(TOTALS["predicted_seconds"], 6))]
            return self._send(200, "".join(f"# TYPE llamacpp:{k} {t}\nllamacpp:{k} {v}\n" for k, t, v in m), "text/plain; version=0.0.4")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "m5n",
                                                                "meta": {"n_ctx_train": 1048576, "n_ctx": A.ctx}}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            body = json.loads(self._body() or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected an object")
        except Exception as ex:
            return self._send(400, {"error": f"bad json: {ex}"})
        try:
            if path == "/tokenize":
                return self._send(200, {"tokens": TOK.ids(body.get("content") or "", bool(body.get("add_special")))})
            if path == "/apply-template":
                return self._send(200, {"prompt": render(body.get("messages") or [], body.get("tools"), effort_of(body), "<s>")})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(body)
        return self._send(404, {"error": "not found"})

    def chat(self, body):
        t0 = time.time()
        if not STATE["ready"] and not (WEB and ENGINE.unloaded):
            return self._send(503, {"error": {"message": "Loading model", "code": 503}})
        try:
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            msgs, pics = take_images(body.get("messages") or [])
            (n_ids, ids), used, keys, img_pad = prompt_ids(render(msgs, tools, effort_of(body)), pics)
        except jinja2.exceptions.TemplateError as ex:
            return self._send(400, {"error": {"message": f"chat template: {ex}"}})
        except ValueError as ex:
            return self._send(400, {"error": {"message": str(ex)}})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        t_tok = time.time() - t0
        room = A.ctx - n_ids - 1 - ENGINE_SPARE
        if room < 1:
            return self._send(400, {"error": {"message": f"prompt of {n_ids} tokens exceeds the context of {A.ctx}",
                                              "type": "exceed_context_size_error"}})
        try:
            mx = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
        except (TypeError, ValueError):
            return self._send(400, {"error": {"message": "invalid max_tokens"}})
        mx = max(1, min(mx or A.ctx, room))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)
        stream = ChatStream(self, cid, created) if body.get("stream") else None

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

        acquired = False
        done = emb = None
        owed = False   # the engine still owes the end of this answer
        try:
            if stream:
                stream.start()
            service()
            acquired = LOCK.acquire(blocking=False)
            limit = time.monotonic() + QUEUE_SECONDS
            while not acquired:
                if time.monotonic() > limit:
                    raise TimeoutError("timed out waiting for the engine")
                service()
                acquired = LOCK.acquire(timeout=1)
            if WEB:
                ENGINE._wait_cb.fn = service
                try:
                    WEB.ensure_loaded()
                finally:
                    ENGINE._wait_cb.fn = None
            STATE.update(busy=True, n_total=n_ids, n_cache=0, n_done=0, n_decoded=0, t_start=time.time())
            STATE["requests"] += 1
            if WEB:
                WEB.begin(n_ids, mx)
            if used:
                emb = VIS.embeddings(used, service)
            line = gen_line(ids, mx, body, emb, keys, img_pad)
            owed = True
            ENGINE.send(line)
            pp = Parts()
            think, content, calls = [], [], []
            out = []
            while done is None:
                line = ENGINE.line(1.0)
                if line is None:
                    service()
                    continue
                if line.startswith("T "):
                    tok = int(line[2:])
                    out.append(tok)
                    STATE["n_decoded"] = len(out)
                    if WEB:
                        WEB.token(len(out))
                    for kind, val in pp.feed(tok):
                        if stream:
                            stream.part(kind, val)
                        if kind == "tool":
                            calls.append(val)
                        else:
                            (think if kind == "r" else content).append(val)
                elif line.startswith("RESUME "):
                    STATE["n_cache"] = int(line.split()[1])
                elif line.startswith("PP "):
                    p = line.split()
                    STATE["n_done"] = int(p[1]) - STATE["n_cache"]
                    if stream:
                        stream.keepalive()
                    elif self._gone(False):
                        raise ClientDisconnected
                elif line.startswith("DONE "):
                    owed = False
                    done = line.split()
                elif line.startswith("ERR "):
                    owed = False
                    raise RuntimeError("engine: " + line[4:])
            for kind, val in pp.finish():
                if stream:
                    stream.part(kind, val)
                if kind == "tool":
                    calls.append(val)
                else:
                    (think if kind == "r" else content).append(val)
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused>
            n, prompt_ms, decode_ms, fin, reused = int(done[1]), float(done[3]), float(done[4]), done[5], int(done[8])
            draft_acc, draft_off = int(done[6]), int(done[7])
            finish = "tool_calls" if calls else ("stop" if fin == "stop" else "length" if fin == "length" else "stop")
            read = n_ids - reused
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": prompt_ms, "prompt_per_second": read / max(prompt_ms / 1000, 1e-9),
                       "predicted_n": n, "predicted_ms": decode_ms, "predicted_per_second": n / max(decode_ms / 1000, 1e-9),
                       "draft_n": draft_off, "draft_n_accepted": draft_acc}
            usage = {"prompt_tokens": n_ids, "completion_tokens": n, "total_tokens": n_ids + n,
                     "prompt_tokens_details": {"cached_tokens": reused}}
            TOTALS["prompt_tokens"] += read
            TOTALS["prompt_seconds"] += prompt_ms / 1000
            TOTALS["cached_tokens"] += reused
            TOTALS["predicted"] += n
            TOTALS["predicted_seconds"] += decode_ms / 1000
            TOTALS["draft_accepted"] += draft_acc
            TOTALS["draft_offered"] += draft_off
            SPEED_WIN.append({"decode": n / (decode_ms / 1000) if decode_ms > 0 and n > 0 else None,
                              "prefill": read / (prompt_ms / 1000) if prompt_ms > 0 and read > 0 else None})
            if WEB:
                WEB.completed(finish, timings, draft_acc, draft_off)
            print(f"m5n_server: request: prompt {n_ids} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
                  f"tokenize {1000 * t_tok:.0f} ms, {n} written in {decode_ms / 1000:.1f} s ({timings['predicted_per_second']:.1f} tok/s), "
                  f"{len(calls)} tool calls, {fin}", file=sys.stderr, flush=True)
            if stream:
                stream.event({}, finish, usage=usage, timings=timings)
                stream.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "".join(content).strip() or (None if calls else ""),
                       "reasoning_content": "".join(think).strip()}
            if calls:
                message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in calls]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": A.alias,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                    "usage": usage, "timings": timings})
        except ClientDisconnected:
            self.close_connection = True
            print("m5n_server: the client left", file=sys.stderr, flush=True)
        except Exception as ex:
            print(f"m5n_server: failed: {ex}", file=sys.stderr, flush=True)
            if stream:
                try:
                    stream.data({"error": {"message": str(ex)}})
                except ClientDisconnected:
                    pass
                return
            return self._send(500, {"error": {"message": str(ex)}})
        finally:
            if acquired:
                if owed:
                    ENGINE.drain()   # so the next request starts clean, whatever went wrong here
                STATE.update(busy=False)
                if WEB:
                    WEB.end()
                LOCK.release()
            if emb:
                try:
                    os.unlink(emb)
                except OSError:
                    pass


def _stop(*_):
    try:
        if ENGINE:
            ENGINE.p.terminate()
        if TOK.p:
            TOK.p.terminate()
        if VIS:
            shutil.rmtree(VIS.dir, ignore_errors=True)
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    strata_dir = os.environ.get("M5N_STRATA_DIR")
    if strata_dir and not A.no_webui:
        if not os.path.isdir(os.path.join(strata_dir, "serve")):
            sys.exit(f"m5n_server: M5N_STRATA_DIR={strata_dir!r} has no serve/ directory")
        sys.path.insert(0, strata_dir)
        from strata_web import StrataWeb
    ENGINE = Engine()
    if A.mmproj:
        VIS = Vis()
    threading.Thread(target=lambda: TOK.ids("", False), daemon=True).start()   # the tokenizer up before the first request
    if not A.no_webui:  # the Speed graphs' 1 s history; --no-webui turns the whole monitor off
        threading.Thread(target=_monitor_loop, daemon=True).start()
    handler = H
    if strata_dir and not A.no_webui:
        WEB = StrataWeb(A, ENGINE, TOK, VIS, LOCK)
        handler = WEB.handler(H)
    srv = ThreadingHTTPServer((A.host, A.port), handler)
    srv.daemon_threads = True
    print(f"m5n_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}", file=sys.stderr, flush=True)
    srv.serve_forever()
