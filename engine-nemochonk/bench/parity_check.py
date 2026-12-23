#!/usr/bin/env python3
"""Parity checks for engine-nemochonk (scream-nc).

What it verifies, on a fixed prompt set:
  1. determinism: the same command run twice produces the same greedy token IDs;
  2. MTP equivalence: greedy output is identical with --mtp 0 and --mtp 1
     (also with NC_LOOKUP=0 to separate the MTP head from n-gram lookup drafting);
  3. optional llama.cpp reference: KL divergence and top-1/top-16 agreement
     between the engine's prefill logits (`--dump-taps DIR` -> last_logits.bin)
     and a float32 reference logits file produced by llama.cpp for the same
     prompt token IDs.

The script is intentionally dependency-free (standard library only).

Usage:
  python engine-nemochonk/bench/parity_check.py \\
      --bin engine-nemochonk/build/scream-nc \\
      --model /data/nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \\
      --args "--gpu-ids 0 --peer-device 1 --ctx 8192 --promote 0 --chunk 512 --vram-reserve-gb 0.35 --cpu-threads 15" \\
      --gen 48

  # with a llama.cpp reference logits file (float32, vocab_size values):
  python engine-nemochonk/bench/parity_check.py ... --ref-logits ref_logits.bin --max-kl 0.01

Note: the engine must be built for the architecture of the cards you run it on
(sm_60 for Tesla P100). A full run needs ~110 GB RAM for the MXFP4_MOE GGUF.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

# Fixed prompt set (raw text prompts; --ids can be used instead for tokenizer parity).
PROMPTS = {
    "code": "Write a Python function primes_up_to(n) that returns the primes up to n "
            "using the Sieve of Eratosthenes. Start the function with primes = [].",
    "prose": "Write two short paragraphs about why old server fans are loud.",
    "qa": "A train leaves at 09:00 travelling 60 km/h and a bus leaves at 09:30 "
          "travelling 90 km/h on the same road. When does the bus catch the train?",
}


def run(cmd, env=None, log_path=None):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, env=env)
    if log_path:
        with open(log_path, "w") as f:
            f.write("CMD: " + " ".join(cmd) + "\n\nSTDOUT:\n" + p.stdout + "\nSTDERR:\n" + p.stderr)
    return p


def read_ids(path):
    with open(path) as f:
        s = f.read().strip()
    return [int(x) for x in s.split(",")] if s else []


def run_engine(a, prompt, mtp, out_dir, extra_env=None, dump_taps=False, tag=""):
    ids_file = os.path.join(out_dir, f"ids_{prompt}_{tag or mtp}.txt")
    cmd = [a.bin, "--model", a.model, "--prompt", PROMPTS[prompt],
           "--gen", str(a.gen), "--temp", "0", "--mtp", str(mtp),
           "--dump-ids", ids_file]
    if a.args:
        cmd += a.args.split()
    if dump_taps:
        td = os.path.join(out_dir, f"taps_{prompt}_{tag or mtp}")
        cmd += ["--dump-taps", td]
    env = os.environ.copy()
    env.setdefault("NC_LOOKUP", "1")
    if extra_env:
        env.update(extra_env)
    p = run(cmd, env=env, log_path=os.path.join(out_dir, f"log_{prompt}_{tag or mtp}.txt"))
    if p.returncode != 0:
        raise RuntimeError(f"engine failed ({p.returncode}) for {prompt} mtp={mtp}: {p.stderr[-500:]}")
    ids = read_ids(ids_file)
    return ids, (os.path.join(out_dir, f"taps_{prompt}_{tag or mtp}") if dump_taps else None)


def compare_ids(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return False, i, a[i], b[i], len(a), len(b)
    if len(a) != len(b):
        return False, n, None, None, len(a), len(b)
    return True, None, None, None, len(a), len(b)


def read_logits(path):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) % 4:
        raise ValueError(f"{path}: size {len(raw)} not a multiple of 4")
    import array
    arr = array.array("f")
    arr.frombytes(raw)
    return arr


def topk(x, k=16):
    idx = sorted(range(len(x)), key=lambda i: x[i], reverse=True)[:k]
    return idx


def softmax(x):
    m = max(x)
    ex = [math.exp(v - m) for v in x]
    s = sum(ex)
    return [v / s for v in ex]


def xlogy(x, y):
    return 0.0 if x <= 0 else x * math.log(y)


def compare_logits(ref, eng):
    if len(ref) != len(eng):
        raise ValueError(f"vocab size mismatch: ref {len(ref)} vs engine {len(eng)}")
    tr, te = topk(ref, 16), topk(eng, 16)
    top1 = tr[0] == te[0]
    overlap = len(set(tr) & set(te))
    pr, pe = softmax(ref), softmax(eng)
    # symmetric KL: 0.5*(KL(ref||eng) + KL(eng||ref))
    kl_ref = sum(pr[i] * math.log(pr[i] / pe[i]) for i in range(len(pr)) if pr[i] > 0)
    kl_eng = sum(pe[i] * math.log(pe[i] / pr[i]) for i in range(len(pr)) if pe[i] > 0)
    return dict(top1=top1, top1_ref=tr[0], top1_eng=te[0], top16_overlap=overlap,
                kl_ref_eng=kl_ref, kl_eng_ref=kl_eng, kl_sym=0.5 * (kl_ref + kl_eng),
                max_abs=max(abs(ref[i] - eng[i]) for i in range(len(ref))))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default="engine-nemochonk/build/scream-nc")
    ap.add_argument("--model", required=True)
    ap.add_argument("--args", default="",
                    help="extra engine arguments (GPU ids, peer-device, ctx, chunk, ...)")
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--prompts", default="code,prose,qa",
                    help="comma list of prompt names or 'all' (default code,prose,qa)")
    ap.add_argument("--ref-logits", default=None,
                    help="float32 vocab logits from llama.cpp for prompt 'qa' (or --ref-prompt)")
    ap.add_argument("--ref-prompt", default="qa")
    ap.add_argument("--max-kl", type=float, default=0.02)
    ap.add_argument("--keep", action="store_true", help="keep the temporary output dir")
    a = ap.parse_args()
    names = list(PROMPTS) if a.prompts == "all" else [x.strip() for x in a.prompts.split(",")]
    for n in names:
        if n not in PROMPTS:
            ap.error(f"unknown prompt {n}")
    if not os.path.isfile(a.bin):
        ap.error(f"engine binary not found: {a.bin} (build it with engine-nemochonk/build.sh)")

    out = tempfile.mkdtemp(prefix="nc-parity-")
    print(f"parity_check: out={out}")
    ok = True
    try:
        for name in names:
            ids0a, _ = run_engine(a, name, 0, out, tag="mtp0_run1")
            ids0b, taps0 = run_engine(a, name, 0, out, tag="mtp0_run2", dump_taps=True)
            det = ids0a == ids0b
            print(f"[{name}] determinism (--mtp 0 twice): {'PASS' if det else 'FAIL'}")
            ok &= det
            ids1, _ = run_engine(a, name, 1, out, tag="mtp1")
            eq, at, va, vb, la, lb = compare_ids(ids0a, ids1)
            print(f"[{name}] greedy --mtp 0 vs --mtp 1: {'PASS' if eq else 'FAIL'}"
                  + ("" if eq else f" first_diff={at} mtp0_tok={va} mtp1_tok={vb} len={la}/{lb}"))
            ok &= eq
            ids1n, _ = run_engine(a, name, 1, out, tag="mtp1_nolookup",
                                  extra_env={"NC_LOOKUP": "0"})
            eq2, at2, va2, vb2, la2, lb2 = compare_ids(ids0a, ids1n)
            print(f"[{name}] greedy --mtp 0 vs --mtp 1 (NC_LOOKUP=0): {'PASS' if eq2 else 'FAIL'}"
                  + ("" if eq2 else f" first_diff={at2} mtp0_tok={va2} mtp1_tok={vb2} len={la2}/{lb2}"))
            ok &= eq2

        if a.ref_logits:
            if a.ref_prompt not in names:
                ap.error("--ref-prompt must be one of the prompts being run")
            ids, taps = run_engine(a, a.ref_prompt, 0, out, tag="ref", dump_taps=True)
            eng_path = os.path.join(taps, "last_logits.bin")
            if not os.path.isfile(eng_path):
                raise RuntimeError(f"engine did not write {eng_path} (does this build support --dump-taps?)")
            cmp = compare_logits(read_logits(a.ref_logits), read_logits(eng_path))
            passed = cmp["top1"] and cmp["kl_sym"] <= a.max_kl
            print(f"[llama.cpp ref, {a.ref_prompt}] top1={'PASS' if cmp['top1'] else 'FAIL'} "
                  f"ref={cmp['top1_ref']} eng={cmp['top1_eng']} top16_overlap={cmp['top16_overlap']}/16 "
                  f"KL(ref||eng)={cmp['kl_ref_eng']:.6f} KL(eng||ref)={cmp['kl_eng_ref']:.6f} "
                  f"KL_sym={cmp['kl_sym']:.6f} (limit {a.max_kl}) max_abs={cmp['max_abs']:.4g} -> "
                  f"{'PASS' if passed else 'FAIL'}")
            ok &= passed
    finally:
        if a.keep:
            print(f"kept: {out}")
        else:
            shutil.rmtree(out, ignore_errors=True)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
