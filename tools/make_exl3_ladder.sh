#!/bin/sh
# make_exl3_ladder.sh -- the EXL3 size ladder, end to end on the host: for each published point of
# turboderp's Qwen3.8-27B conversion, rad-convert (the bf16 source with the ONE ladder recipe,
# importing the point's trellis from $EXL3_SRC), rad-info the container, and an engine host
# declare (RADIANCE_HOST_DEVICES: every op must resolve in the reference backend).
#
# The card session runs the same containers through the exl3_dense kernel (KLD against the bf16
# arm, the GEMM speed pass). The host pass is what this script is: no GPU, no CUDA -- the
# conversion is import-only and the declare uses the reference kernels.
#
# USAGE: make_exl3_ladder.sh <bf16-source-dir> <exports-root> [size ...]
#   <bf16-source-dir>   the Qwen3.8-27B bf16 checkpoint (config.json, safetensors, tokenizer)
#   <exports-root>      a directory holding one lfs-pulled branch per size:
#                       <exports-root>/SC_<size>bpw_<hash>/  (config.json + model*.safetensors)
#   [size ...]          the points to build (default: all nine, 1.40 1.60 1.80 2.00 2.20 3.00 4.00 5.00 6.00)
set -e
SRC=$1; ROOT=$2; shift 2
HERE=$(cd "$(dirname "$0")"/.. && pwd)
RADIANCE=${RADIANCE:-$HERE/install-1.12.0/bin}
# the plugin home: this tree's standalone builds share $HERE/radiance_home (arch + quantiser + kernels)
export RADIANCE_HOME=${RADIANCE_HOME:-$HERE/radiance_home:$HERE/install-1.12.0/share/radiance}
WORK=${WORK:-/workspace/models}
mkdir -p "$WORK"

# size -> the published branch (the plain, text arms; the _V6 ones ship a vision tower this entry
# does not serve)
BRANCH() {
    case $1 in
        1.40) echo SC_1.40bpw_H3 ;;
        1.60) echo SC_1.60bpw_H3 ;;
        1.80) echo SC_1.80bpw_H3 ;;
        2.00) echo SC_2.00bpw_H3 ;;
        2.20) echo SC_2.20bpw_H3 ;;
        3.00) echo SC_3.00bpw_H4 ;;
        4.00) echo SC_4.00bpw_H5 ;;
        5.00) echo SC_5.00bpw_H6 ;;
        6.00) echo SC_6.00bpw_H6 ;;
    esac
}

[ $# -eq 0 ] && set 1.40 1.60 1.80 2.00 2.20 3.00 4.00 5.00 6.00

[ -s "$SRC/tokenizer.json" ] || curl -sfL --retry 3 -o "$SRC/tokenizer.json" \
    "https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/tokenizer.json" || true

FAIL=0
for SIZE in "$@"; do
    BR=$(BRANCH "$SIZE")
    EXL3_DIR=$ROOT/$BR
    [ -s "$EXL3_DIR/config.json" ] || { echo "SKIP $SIZE: $EXL3_DIR/config.json missing (lfs pull it first)"; FAIL=1; continue; }
    OUT=$WORK/q38-27b-exl3-${SIZE}bpw.rad
    echo "== $SIZE bpw ($BR)"

    echo "-- convert"
    EXL3_SRC=${EXL3_SRC_OVERRIDE:-turboderp/Qwen3.8-27B-exl3/$BR} \
    "$RADIANCE/rad-convert" "$SRC" \
        --recipe $HERE/recipes/q38-27b-exl3-ladder.recipe \
        --set quantization_config.quant_method=exl3 \
        --tokenizer "$SRC/tokenizer.json" \
        -o "$OUT" 2>&1 | tail -12

    echo "-- info"
    du -sh "$OUT"
    "$RADIANCE/rad-info" "$OUT" 2>&1 | grep -E "exl3k|weights|size|arch" | head -8

    echo "-- host declare"
    RADIANCE_HOST_DEVICES=1 "$RADIANCE/radiance" --model "$OUT" \
        --tp 1 --max-model-len 4096 \
        --debug-graph --debug-accept-reference-kernels > "$WORK/declare-${SIZE}.log" 2>&1
    rc=$?
    dense=$(grep -cE "exl3k[1-8] " "$WORK/declare-${SIZE}.log")
    missing=$(grep -oE "declares op '[a-z_0-9]+'" "$WORK/declare-${SIZE}.log" | sort -u | sed "s/declares op //" | tr '\n' ' ')
    if [ $rc -eq 0 ]; then
        echo "PASS: $SIZE declared on the host (log $WORK/declare-${SIZE}.log)"
    else
        echo "FAIL: $SIZE declare rc=$rc missing=[$missing]"; FAIL=1
    fi
done
[ $FAIL -eq 0 ] && echo "ladder host pass: OK" || echo "ladder host pass: FAILURES"
exit $FAIL
