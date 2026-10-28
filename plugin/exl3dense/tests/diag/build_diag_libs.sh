#!/bin/sh
# Build the two libraries the offline diagnosis drives: the decoder/oracle (exl3_decode.c,
# exl3_layout.c) and the library's host reference (exl3dense_linear.cpp + _ref.cpp).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
CC=${CC:-gcc}
CXX=${CXX:-g++}
"$CC" -O2 -std=c99 -ffp-contract=off -fPIC -shared -o "$HERE/libexl3lin.so" \
    "$ROOT/plugin/exl3import/common/exl3_decode.c" "$ROOT/plugin/exl3import/common/exl3_layout.c" -lm
"$CXX" -O2 -std=c++17 -ffp-contract=off -fPIC -shared \
    -I "$ROOT/plugin/exl3dense" -I "$ROOT/plugin/exl3import/common" \
    -I "$ROOT/plugin/exl3import/include" -I "$ROOT/abi" \
    -o "$HERE/libexl3dense.so" \
    "$ROOT/plugin/exl3dense/exl3dense_linear.cpp" "$ROOT/plugin/exl3dense/exl3dense_linear_ref.cpp" \
    "$ROOT/plugin/exl3import/common/exl3_decode.c" -lm
# The plain f16-weight GEMM (the GDN a/b projections): exl3dense_gemm_f16.cpp alone, no trellis.
"$CXX" -O2 -std=c++17 -ffp-contract=off -fPIC -shared \
    -I "$ROOT/plugin/exl3dense" -I "$ROOT/abi" \
    -o "$HERE/libgemmf16.so" \
    "$ROOT/plugin/exl3dense/exl3dense_gemm_f16.cpp" -lm
echo "built $HERE/libexl3lin.so, $HERE/libexl3dense.so and $HERE/libgemmf16.so"
