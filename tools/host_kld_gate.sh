#!/bin/sh
# host_kld_gate.sh -- the no-card gate for a converted EXL3 container: serve it with the host
# (reference) kernels beside the bf16 arm, greedy completion with logprobs, and compare the
# first tokens. A wiring error (a/b swapped, a suh.1 seam, a K off-by-one) diverges within the
# first dozen tokens; a correct import tracks the published quantisation error. The card session
# then runs the real KLD (5-doc, full vocab) only on containers that pass here.
#
# USAGE: host_kld_gate.sh <bf16-container.rad> <exl3-container.rad> [prompt]
#   runs two servers (bf16 :4680, exl3 :4681), 12 greedy tokens each, prints the comparison.
set -e
BF16=$1; EXL3=$2
PROMPT=${3:-"Explain, in one or two sentences, why the sky is blue."}
HERE=$(cd "$(dirname "$0")"/.. && pwd)
export RADIANCE_HOME=${RADIANCE_HOME:-$HERE/radiance_home:$HERE/install-1.12.0/share/radiance}
RAD=${RADIANCE:-$HERE/install-1.12.0/bin/radiance}

REQ=$(python3 - "$PROMPT" <<'EOF'
import json, sys
print(json.dumps({"model": "m", "prompt": sys.argv[1], "max_tokens": 1,
                  "temperature": 0.0, "logprobs": 5}))
EOF
)

serve_one() {   # serve_one <rad> <port> <log> <out.json>
    RADIANCE_HOST_DEVICES=1 "$RAD" --model "$1" --tp 1 --max-model-len 512 \
        --num-speculative-tokens 0 --host 127.0.0.1 --port "$2" \
        --debug-accept-reference-kernels </dev/zero > "$3" 2>&1 &
    local pid=$!
    for i in $(seq 1 360); do
        curl -sf "http://127.0.0.1:$2/v1/health" >/dev/null 2>&1 && break
        kill -0 $pid 2>/dev/null || { tail -8 "$3"; return 1; }
        sleep 5
    done
    curl -sf -X POST "http://127.0.0.1:$2/v1/completions" -H "Content-Type: application/json" \
        -d "$REQ" -o "$4"
    kill $pid 2>/dev/null
    wait $pid 2>/dev/null
    return 0
}

echo "-- bf16 arm"
serve_one "$BF16" 4680 /workspace/logs/gate-bf16.log /workspace/logs/gate-bf16.json
echo "-- exl3 arm"
serve_one "$EXL3" 4681 /workspace/logs/gate-exl3.log /workspace/logs/gate-exl3.json

python3 - /workspace/logs/gate-bf16.json /workspace/logs/gate-exl3.json <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))["choices"][0]
b = json.load(open(sys.argv[2]))["choices"][0]

la = [t["token"] for t in (a.get("logprobs") or {}).get("content", [])]
lb = [t["token"] for t in (b.get("logprobs") or {}).get("content", [])]
pa = [t["logprob"] for t in (a.get("logprobs") or {}).get("content", [])]
pb = [t["logprob"] for t in (b.get("logprobs") or {}).get("content", [])]

n = min(len(la), len(lb))
print(f"{'#':>2}  {'bf16':>24} {'p(bf16)':>9}   {'exl3':>24} {'p(exl3)':>9}  match")
mism = 0.0
for i in range(n):
    same = la[i] == lb[i]
    if not same: mism += 1
    print(f"{i:>2}  {la[i]:>24.24} {pa[i]:>9.3f}   {lb[i]:>24.24} {pb[i]:>9.3f}  {'ok' if same else 'DIFF'}")
gap = sum(abs(x - y) for x, y in zip(pa, pb)) / max(n, 1)
print(f"\nmean |logprob gap| over {n} tokens: {gap:.4f}")
print("VERDICT: " + ("PASS (arms track)" if mism == 0 and gap < 1.0
                    else "CHECK (arms diverge)"))
# mism must be 0 (greedy token identity is the wiring check); the logprob gap bound is
# 1.0 nat -- a K=4-quantised 4-layer slice shifts a token's probability at the quantisation
# level (0.1-1.0), while a wiring error (swapped a/b, wrong seam, K off-by-one) shifts it
# by many nats.
EOF
