#!/usr/bin/env python3
"""compare_nh.py REF_DIR OUR_DIR: engine-nh against llama.cpp (engine-m5n/ref/ref_dump with
--names nemotron_h_block_out-). Logits: per position KL(ref || ours), the same top-1, top-5 overlap.
Blocks: per block the cosine and the largest relative difference of the last position."""
import os, sys
import numpy as np
ref, our = sys.argv[1], sys.argv[2]
E, V, NL = 2688, 131072, 52
def load(d, n, w):
    a = np.fromfile(os.path.join(d, n), dtype=np.float32)
    return a.reshape(-1, w)
for b in range(NL):
    n = f"nemotron_h_block_out-{b}.bin"
    if not (os.path.exists(os.path.join(ref, n)) and os.path.exists(os.path.join(our, n))):
        continue
    r, o = load(ref, n, E)[-1], load(our, n, E)[-1]
    cos = float(np.dot(r, o) / (np.linalg.norm(r) * np.linalg.norm(o) + 1e-30))
    rel = float(np.max(np.abs(r - o)) / (np.max(np.abs(r)) + 1e-30))
    print(f"block {b:2d}: cos {cos:.6f}  max rel diff {rel:.2e}")
lr, lo = load(ref, "logits.bin", V), load(our, "logits.bin", V)
n = min(len(lr), len(lo))
lr, lo = lr[len(lr) - n:], lo[len(lo) - n:]   # one side may hold only the last positions (ref_dump --last): align at the end
kls, same, top5 = [], 0, []
for i in range(n):
    a = lr[i] - lr[i].max(); b = lo[i] - lo[i].max()
    pa = np.exp(a) / np.exp(a).sum(); pb = np.exp(b) / np.exp(b).sum()
    kls.append(float(np.sum(pa * (np.log(pa + 1e-300) - np.log(pb + 1e-300)))))
    same += int(lr[i].argmax() == lo[i].argmax())
    top5.append(len(set(np.argsort(-lr[i])[:5]) & set(np.argsort(-lo[i])[:5])))
kls = np.array(kls)
print(f"positions {n}: KL mean {kls.mean():.5f} median {np.median(kls):.5f} max {kls.max():.5f} (at {int(kls.argmax())}); "
      f"same top-1 {same}/{n}; top-5 overlap {np.mean(top5):.2f}/5")
# NLL of the prompt's own next tokens (lower = predicts the real text better): ours vs the reference
tp = os.path.join(ref, "tokens.bin")
if os.path.exists(tp):
    tk = np.fromfile(tp, dtype=np.int32)
    tk = tk[len(tk) - n:]
    def nll(L):
        out = []
        for i in range(min(len(L), len(tk)) - 1):
            a = L[i] - L[i].max()
            out.append(float(np.log(np.exp(a).sum()) - a[tk[i + 1]]))
        return np.array(out)
    nr, no = nll(lr), nll(lo)
    print(f"next-token NLL over {len(nr)} positions: reference {nr.mean():.4f}, ours {no.mean():.4f} "
          f"(ours lower at {(no < nr).sum()}, higher at {(no > nr).sum()})")
