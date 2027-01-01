#!/usr/bin/env python3
"""Reference generation CLI (CPU/NumPy oracle for the CUDA engine).

Usage: python3 run_ref.py MODEL_DIR --ids 1,1784,8961 --gen 8
       python3 run_ref.py MODEL_DIR --text "The capital of France is" --gen 8
       (text mode needs the `tokenizers` pip package)
Greedy only. Prints generated token ids and, if tokenizers is available,
their decoded text. Use these ids to verify engine-casc3 on the P100 host.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ref"))
import numpy as np  # noqa: E402
from model import RefModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ids", default="")
    ap.add_argument("--text", default="")
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--mtp-test", action="store_true")
    a = ap.parse_args()
    tok = None
    if a.text:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
        ids = tok.encode(a.text).ids
    else:
        ids = [int(x) for x in a.ids.split(",") if x.strip()]
    m = RefModel(a.model)
    nxt, h, lg = None, None, None
    for t in ids:
        lg, h = m.step(t)
        nxt = int(np.argmax(lg))
    out = []
    for _ in range(a.gen):
        out.append(nxt)
        if a.mtp_test:
            d = m.mtp_draft_logits(nxt, h[-1])
            print(f"mtp draft after {nxt}: {int(np.argmax(d))}")
        lg, h = m.step(nxt)
        nxt = int(np.argmax(lg))
    print("generated_ids:", out)
    if tok is not None:
        print("generated_text:", repr(tok.decode(out)))
    m.w.close()


if __name__ == "__main__":
    main()
