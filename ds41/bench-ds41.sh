#!/bin/sh
# One compact BetterBench run against ds41/serve-ds41.sh (port 8010), with the vendored harness.
# Results: <SERVE>/bench/radiance-linux/<YYYYMMDD>-radiance-<ver>-srcbuild-ds41-compact/runs/<time>-<label>/
#   ds41/bench-ds41.sh [label]
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC="$REPO"
D=/run/media/adam-zhang/SERVE
BB="$D/bench/tools/betterbench"
CONFIG="$REPO/ds41/ds41-compact.json"
URL=http://127.0.0.1:8010
[ -d "$BB/betterbench" ] || { echo "no BetterBench at $BB -- is the shared drive mounted?" >&2; exit 1; }
curl -sf "$URL/health" >/dev/null || { echo "no server on $URL" >&2; exit 1; }
VER=$(git -C "$SRC" describe --tags --dirty)
SHA=$(git -C "$SRC" rev-parse --short HEAD)
LABEL=${1:-baseline}
SESSION="$D/bench/radiance-linux/$(date +%Y%m%d)-radiance-${VER#v}-srcbuild-ds41-compact"
RUN="$SESSION/runs/$(date +%Y%m%d-%H%M%S)-$LABEL"
mkdir -p "$RUN"
export BETTERBENCH_HOME="$SESSION" BETTERBENCH_NO_UPDATE_CHECK=1
export PYTHONPATH="$BB" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONUNBUFFERED=1
MODEL=$(curl -s "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
CAP_W=$(( $(cat /sys/class/drm/card1/device/hwmon/hwmon*/power1_cap) / 1000000 ))
telemetry() {
    echo "time,card,busy_pct,power_w,junction_c,sclk_mhz,mclk_live_mhz,vram_used_mib"
    while :; do
        t=$(date +%s)
        for c in card1 card2; do
            d=/sys/class/drm/$c/device; h=$(echo "$d"/hwmon/hwmon*)
            echo "$t,$c,$(cat "$d/gpu_busy_percent"),$(( $(cat "$h/power1_average") / 1000000 )),$(( $(cat "$h/temp2_input") / 1000 )),$(( $(cat "$h/freq1_input") / 1000000 )),$(( $(cat "$h/freq2_input") / 1000000 )),$(( $(cat "$d/mem_info_vram_used") / 1048576 ))"
        done
        sleep 1
    done
}
telemetry > "$RUN/cards.csv" 2>/dev/null &
TPID=$!
trap 'kill $TPID 2>/dev/null || true' EXIT INT TERM
curl -s "$URL/metrics" > "$RUN/metrics-before.txt"
curl -s "$URL/stats" > "$RUN/stats-before.json"
mkdir -p "$REPO/ds41/tune/results"
echo "$RUN" > "$REPO/ds41/tune/results/last-bench-run"
rc=0
python3 -X utf8 -m betterbench.cli run --endpoint "$URL/v1" --model "$MODEL" --name "ds41-$LABEL" \
    --out "$RUN/results.json" --config "$CONFIG" --max-model-len 262144 \
    --note server=radiance --note server_engine="radiance $VER ($SHA), radiance-ds4.1-vibes (PR 266 plus tuning), ROCm 10.1" \
    --note host_specs="$(python3 -I "$REPO/ds41/compact_report.py" --host-specs)" \
    --note os=linux --note model_file=deepseek-v4.1-flash-1017-uncensored.rad --note power_cap_w="$CAP_W" \
    --note tp=2 --note tp_wire=exact --note kv_dtype=bf16 --note placement=expert_tiered \
    --note max_num_seqs=4 --note max_model_len=262144 --note host_pool_mib=36864 \
    --note speculation="prompt lookup K16 adaptive, ngram max 8" --note expert_profile=expert-train.json \
    --note config=ds41-compact > "$RUN/bench.log" 2>&1 || rc=$?
curl -s "$URL/metrics" > "$RUN/metrics-after.txt"
curl -s "$URL/stats" > "$RUN/stats-after.json"
tail -3 "$RUN/bench.log"
[ "$rc" -eq 0 ] || { echo "FAILED (BetterBench exit $rc): $RUN" >&2; exit "$rc"; }
python3 -I "$REPO/ds41/compact_report.py" "$RUN/results.html" || true
echo "done: $RUN"
