#!/bin/bash
# profile_run.sh: a chat routing profile for the expert RAM tier. Set B's write speed with the shipped profile, set A through a server
# counting routes (NH_ROUTES), a mixed profile (each per layer normalized, equal weight), set B again with it (serve/test_profile.py).
#   M=Cascade-3-Q8_0.gguf [TOK=m5n_tok] [OUT=/tmp/nh-routes] serve/profile_run.sh   (PYTHONPATH: gguf-py, as for run_server.sh)
D=$(cd "$(dirname "$0")/.." && pwd)
M=${M:?M=the model GGUF}
TOK=${TOK:-$D/../engine-m5n/serve/m5n_tok}
OUT=${OUT:-/tmp/nh-routes}
cd "$D/.." && bash engine-nh/build.sh > /tmp/nh-build.log 2>&1 || { grep error /tmp/nh-build.log | head; exit 1; }
tail -1 /tmp/nh-build.log
srv() {   # $1: the profile for the RAM tier, $2: an NH_ROUTES file or nothing
    NH_ROUTES=$2 NH_ENGINE_ARGS="--expert-ram-gib 1.5 --chunk 4096 --reserve-mib 16 --expert-profile $1" \
        python3 "$D/serve/nh_server.py" --port 8110 --host 127.0.0.1 --alias nemotron-test --model "$M" -c 131072 --engine "$D/nh" \
        --tok "$TOK" > /tmp/nh-http.log 2>&1 &
    SP=$!
    for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8110/health | grep -q '"ok"' && break; sleep 2; done
}
stop() { kill $SP; sleep 4; }
echo "=== B with the docs/code/prose profile"
srv "$D/data/expert-routes.bin" ""; python3 "$D/serve/test_profile.py" http://127.0.0.1:8110 B; stop
echo "=== A collecting routes"
rm -f "$OUT-chat.bin"
srv "$D/data/expert-routes.bin" "$OUT-chat.bin"; python3 "$D/serve/test_profile.py" http://127.0.0.1:8110 A; stop
python3 - "$D/data/expert-routes.bin" "$OUT-chat.bin" "$OUT-mixed.bin" <<'P'
import sys
import numpy as np
a = np.fromfile(sys.argv[1], dtype=np.uint32).reshape(52, 128).astype(np.float64)
b = np.fromfile(sys.argv[2], dtype=np.uint32).reshape(52, 128).astype(np.float64)
moe = a.sum(1) > 0
print("chat picks a MoE layer:", int(b[moe][0].sum()))
c = np.zeros_like(a)
c[moe] = a[moe] / a[moe].sum(1, keepdims=True) + b[moe] / b[moe].sum(1, keepdims=True)
np.round(c * 1e6).astype(np.uint32).tofile(sys.argv[3])
def cold(x):
    v = sorted((x[l, e], l, e) for l in range(52) if moe[l] for e in range(128))
    return set((l, e) for _, l, e in v[:151])
ca, cm = cold(a), cold(c)
tot = b[moe].sum()
print("coldest 151 shared by the docs and mixed profiles:", len(ca & cm))
print("chat picks hitting the docs profile's coldest 151: %.2f%%, the mixed profile's: %.2f%%"
      % (sum(b[l, e] for l, e in ca) / tot * 100, sum(b[l, e] for l, e in cm) / tot * 100))
P
echo "=== B with the mixed profile"
srv "$OUT-mixed.bin" ""; python3 "$D/serve/test_profile.py" http://127.0.0.1:8110 B; stop
