#!/usr/bin/env python3
"""serve_qwen4.py STRATA_DIR: Strata v0.2.9 taught Qwen4-35B-A3B: its chat template in the server (serve/frontend.py,
serve/server.py) and its pre-tokenizer in the picture encoder (tools/vision/gguf_meta.h).

The server's changes are behind the config's "family": "qwen4" (profile/qwen4-35b-q4_k_xl-768k.template.json sets it); a
config without it runs as before, so one Strata checkout serves Flash-Next and Qwen4 alike. Six changes:
  - the reasoning-effort words: Qwen4's template takes off / low / high (its default) / xhigh. A client's "medium" reads as high,
    "high" as high, "max" as xhigh, "none" turns thinking off (the template's empty <think></think>).
  - transformers' {% generation %} / {% endgeneration %} tags (the assistant-token mask) are dropped before Jinja compiles the
    template: plain Jinja does not know them, and the rendered text is the same.
  - the config's "family" key picks that table.
  - the picture encoder reads the model's pre-tokenizer "qwen4" as "qwen35" in its copy of the GGUF header: the pinned
    llama.cpp does not know "qwen4" (a newer one reads it as "qwen35" too). The encoder uses the vocabulary only to mark
    where the picture goes; the server tokenizes the text. strata-vision has to be built after this change.
  - a request's logit_bias with --batch on the q4e engine (INFO engine=q4e): Strata refuses it for any engine running batch
    slots; q4e applies it in the slot. Other engines are refused as before.
  - a batch read q4e refuses for room ("... has nowhere to go": the prompt and the decoding conversation are both longer than
    an extra slot) waits for that conversation to end: Strata gave up after 6 refusals (~5 s) with a 503, so a second chat
    with a long prompt failed while the first one still wrote. Such refusals count 1/400, and after each the request gives
    the control lines back and waits up to a second (a reply that ends wakes it): ~40 minutes of tries (10 Dec; the first
    version of 8 Dec tried again at once and gave up after ~2 minutes; it is upgraded in place).
Idempotent: a file that has the change already is left alone. Run by setup.sh --model qwen4_35b.
"""
import re
import sys
from pathlib import Path

D = Path(sys.argv[1]) / "serve"
done = 0


def sub(p, old, new):
    global done
    s = p.read_text(encoding="utf-8")
    if new in s:
        return
    if s.count(old) != 1:
        sys.exit(f"serve_qwen4.py: {p} does not look like Strata v0.2.9's (the text to change is not there once)")
    p.write_text(s.replace(old, new), encoding="utf-8")
    done += 1


fe = D / "frontend.py"
sub(fe, """_EFFORT_QWEN = dict(EFFORT)
_NUMERIC_EFFORT = False
""", """_EFFORT_QWEN = dict(EFFORT)
_NUMERIC_EFFORT = False

# Qwen4 (Qwen4-35B-A3B, the config's "family": "qwen4"): its template takes xhigh, high (its default), low and off; medium is
# not one of them, so it reads as high, the template's own middle level
EFFORT_QWEN4 = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
                "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}
""")
sub(fe, """    EFFORT.update(EFFORT_DEEPSEEK if family == "deepseek41" else _EFFORT_QWEN)""",
    """    EFFORT.update(EFFORT_DEEPSEEK if family == "deepseek41" else EFFORT_QWEN4 if family == "qwen4" else _EFFORT_QWEN)""")
sub(fe, """        self.source = Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)""", """        self.source = Path(path).read_text(encoding="utf-8")
        # Qwen4's template marks the assistant's text with transformers' {% generation %} block (for the assistant-token mask),
        # which plain Jinja does not know: the tags go, their content stays, the rendered text is the same
        self.template = env.from_string(re.sub(r"\\{%-?\\s*(?:end)?generation\\s*-?%\\}", "", self.source))""")
s = fe.read_text(encoding="utf-8")
if not re.search(r"^import re$", s, re.M):
    fe.write_text(s.replace("import jinja2\n", "import re\nimport jinja2\n", 1), encoding="utf-8")
    done += 1
sub(D / "server.py", """        svc.set_family(svc.model_arch if svc.model_arch == "deepseek41" else None)""",
    """        # "family": "qwen4" in the config (Qwen4-35B-A3B: its own effort words, docs/QWEN4-35B.md); otherwise as before
        svc.set_family(svc.model_arch if svc.model_arch == "deepseek41" else "qwen4" if cfg.get("family") == "qwen4" else None)""")
sub(Path(sys.argv[1]) / "tools" / "vision" / "gguf_meta.h",
    """            if (keep) gguf_set_val_str(out, key.c_str(), v.c_str());\n""",
    """            // Qwen4-35B-A3B: a llama.cpp without the "qwen4" pre-tokenizer loads the vocabulary as "qwen35"\n"""
    """            if (key == "tokenizer.ggml.pre" && v == "qwen4") v = "qwen35";\n"""
    """            if (keep) gguf_set_val_str(out, key.c_str(), v.c_str());\n""")
sub(D / "logit_bias.py", """        if getattr(engine, "batch", 0):""",
    """        # q4e applies a request's list in its batch slot too (BGEN takes the same keys as GEN, each slot its own picker)
        if getattr(engine, "batch", 0) and getattr(engine, "info", {}).get("engine") != "q4e":""")
# a batch read q4e refuses for room: Strata's block, or this change's first version (8 Dec: 1/400 a refusal, but the next try
# took another free slot at once, so the 2,400 tries were over in ~2 minutes and a waiting agent's request ended empty)
_REFUSED_TAIL = """                        print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        continue
"""
_REFUSED_V0 = """                        refused += 1
""" + _REFUSED_TAIL
_REFUSED_V1 = """                        # q4e's "... has nowhere to go": no slot holds this prompt while another conversation decodes;
                        # it waits for that one to end (a long reply takes minutes) instead of a 503 after 6 tries
                        refused += 1 / 400 if "has nowhere to go" in str(e) else 1
""" + _REFUSED_TAIL
_REFUSED_V2 = """                        # q4e's "... has nowhere to go": no slot holds this prompt while another conversation decodes;
                        # it waits for that one to end (a long reply takes minutes) instead of a 503 after 6 tries: a try a
                        # second at most (a reply that ends wakes it sooner), the control lines given back meanwhile, 2,400
                        # tries (~40 minutes; 10 Dec: without the wait the next try took another free slot at once and the
                        # tries were over in ~2 minutes, an agent's request ending without a token)
                        nowhere = "has nowhere to go" in str(e)
                        refused += 1 / 400 if nowhere else 1
                        if not nowhere or round(refused * 400) % 60 == 1:
                            print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                                  f"({refused:.3g}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        if nowhere:   # (the control lines taken again after the wait, as the wait for a free slot does)
                            if holding:
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                self.slot_cv.wait(timeout=1.0)
                            if cancel.is_set():
                                return
                            ok = yield from self._take_control(cancel, len(prompt))
                            if not ok:
                                return
                            holding, born = True, self.gen
                        continue
"""
s = (D / "server.py").read_text(encoding="utf-8")
if _REFUSED_V2 not in s:
    old = _REFUSED_V1 if s.count(_REFUSED_V1) == 1 else _REFUSED_V0
    sub(D / "server.py", old, _REFUSED_V2)
print(f"serve_qwen4.py: {D}: {done} change(s)" if done else f"serve_qwen4.py: {D}: already taught Qwen4")
