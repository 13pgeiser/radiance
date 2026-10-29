#!/bin/bash
# convert_test.sh PYTHON RAD_CONVERT RADIANCE_HOME WORKDIR -- the end-to-end convert (ctest exl3_import_convert):
#  1. a synthetic DeepSeek-shaped EXL3 checkpoint (tests/make_fixture.py) through tools/exl3_convert.sh, and every
#     entry of the container checked against the checkpoint (tests/check_container.py); then the same with experts
#     that differ inside their layer (--mixed-experts), which the inventory must report and the container must
#     hold as each layer's most common form for its expert group and the rest as tensors of the layer;
#  2. the same container with one codes byte flipped must FAIL the check (the check can fail);
#  3. a checkpoint with a half-integer K and a linear not in 128s must be refused before rad-convert runs, each
#     by name, with no container written.
# Exit 77 (skipped) without numpy.
set -euo pipefail
py=$1 conv=$2 home=$3 work=$4
here=$(cd "$(dirname "$0")/.." && pwd)
"$py" -c 'import numpy' 2>/dev/null || { echo "SKIPPED: $py with numpy is needed"; exit 77; }
"$py" -I "$here/../../tests/night/vectors/check_vectors.py"
rm -rf "$work" && mkdir -p "$work/models" "$work/out"
export RAD_CONVERT=$conv RADIANCE_HOME=$home PYTHON=$py

"$py" -I "$here/tests/make_fixture.py" "$work/models/dsv4-exl3"
"$here/tools/exl3_convert.sh" "$work/models/dsv4-exl3" "$work/out/dsv4.rad"
"$py" -I "$here/tests/check_container.py" "$work/out/dsv4.rad" "$work/models/dsv4-exl3" --arch deepseekv4

"$py" -I "$here/tests/make_fixture.py" "$work/models/mixed-exl3" --mixed-experts
"$here/tools/exl3_convert.sh" "$work/models/mixed-exl3" "$work/out/mixed.rad" | tee "$work/mixed.log"
grep -q "^mixed       3 experts in 3 layers" "$work/mixed.log" || { echo "FAIL: the mixed experts were not reported"; exit 1; }
"$py" -I "$here/tests/check_container.py" "$work/out/mixed.rad" "$work/models/mixed-exl3" --arch deepseekv4

# 2b. the base-import filter: MTP (an extra prefix) and a vision tower stay out, and the hole file,
# the space check and the declaration cover only the text tensors that are written
"$py" -I "$here/tests/make_fixture.py" "$work/models/text-exl3" --vision
EXL3_IMPORT_SKIP="mtp.,model.visual." "$here/tools/exl3_convert.sh" "$work/models/text-exl3" "$work/out/text.rad" \
    > "$work/text.log" 2>&1
"$py" -I "$here/tests/check_container.py" "$work/out/text.rad" "$work/models/text-exl3" --arch deepseekv4 \
    --exclude mtp. --exclude model.visual.
"$py" -I -c '
import json, sys
rad, inv = sys.argv[1], sys.argv[2]
b = json.load(open(inv))["bytes"]
linears, plain = json.load(open(inv))["exl3"], json.load(open(inv))["plain"]
assert not [n for n in linears if n.startswith(("mtp.", "model.visual."))], "a skipped linear is in the plan"
assert not [n for n in plain if n.startswith(("mtp.", "model.visual."))], "a skipped tensor is in the plan"
exact = sum(r["rows"] * ((r["cols"] * r["bits"] + 7) // 8) + 2 * (r["rows"] + r["cols"]) for r in linears.values())
exact += sum(r["bytes"] for r in plain.values())
assert b["canonical_exact"] == exact, (b["canonical_exact"], exact)
assert b["exl3"] - sum(r["canonical_bytes"] for r in linears.values()) >= 0
' "$work/out/text.rad" "$work/out/text.rad.inventory.json"

"$py" -I -c '
import sys; sys.path.insert(0, sys.argv[3])
from check_container import Rad
r = Rad(sys.argv[1]); b = bytearray(r.b)
e = next(x for x in r.entries if x["name"] == "model.layers.0.self_attn.q_proj.weight")
b[e["planes"][0][0] + 5] ^= 0x10
open(sys.argv[2], "wb").write(b)' "$work/out/dsv4.rad" "$work/out/mutated.rad" "$here/tests"
if "$py" -I "$here/tests/check_container.py" "$work/out/mutated.rad" "$work/models/dsv4-exl3" --arch deepseekv4; then
    echo "FAIL: a flipped codes byte passed the check"; exit 1
fi

"$py" -I "$here/tests/make_fixture.py" "$work/models/bad-exl3" --half-k --odd-dims
if "$here/tools/exl3_convert.sh" "$work/models/bad-exl3" "$work/out/bad.rad" > "$work/bad.log" 2>&1; then
    echo "FAIL: the bad checkpoint converted"; exit 1
fi
grep -q "half-integer K = 3.5" "$work/bad.log" || { echo "FAIL: the half-integer K was not named"; exit 1; }
grep -q "wkv_a: \[192, 256\].*multiples of 128" "$work/bad.log" || { echo "FAIL: the 192-row linear was not named"; exit 1; }
[ ! -e "$work/out/bad.rad" ] || { echo "FAIL: a container was written for the bad checkpoint"; exit 1; }
echo "convert_test: PASS"
