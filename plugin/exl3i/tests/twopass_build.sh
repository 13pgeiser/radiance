#!/bin/bash
# twopass_build.sh -- build exl3i (the plugin .so), its host tests and its device tests / bench by hand, as
# plugin/exl3i/CMakeLists.txt does, for a machine without the radiance CMake tree (a compile check) or for a quick card run.
#   OUT=<dir> [CXX=<hip clang++>] [HIPFLAGS="..."] [LINK=<c++>] [LINKFLAGS="..."] [CC=cc] \
#     [XREF_C=<rad-exl3-mix>/v3/infer/ref/exl3i_ref.c] plugin/exl3i/tests/twopass_build.sh [host|device|all]
# CXX / HIPFLAGS default to hipcc with the plugin's device flags (cmake/RadAddPlugin.cmake: -O3 -DNDEBUG -g0,
# -ffp-contract=off, VOPD off, uncompressed): hipcc --offload-arch=gfx1201 -std=c++17 + those (with a bare clang: -x hip
# --offload-arch=gfx1201 --rocm-path=<rocm>). Without -ffp-contract=off the A4 g128 half-step terms differ from the C
# reference (test_a4 section A, 17 cases) -- the tests compare against -ffp-contract=off arithmetic. Nothing is relocatable device code, so every object carries its own
# gfx1201 code and the links are host links: LINK (default $CXX) with LINKFLAGS (a bare clang: -L<rocm lib> -lamdhip64).
# Prints each step; exits non-zero on the first failure.
# host: the plan test and the two-pass host test, built and RUN. device: the plugin (exl3i.so), exl3i_gpu_test,
# test_twopass, bench_twopass, and a check that every device object carries gfx1201 code (not run: they need the card).
set -euo pipefail
WHAT=${1:-all}
HERE=$(cd "$(dirname "$0")/.." && pwd)            # plugin/exl3i
ROOT=$(cd "$HERE/../.." && pwd)                    # the radiance tree
OUT=${OUT:?set OUT to a build directory}
CC=${CC:-cc}
CXX=${CXX:-hipcc}
HIPFLAGS=${HIPFLAGS:---offload-arch=gfx1201 -O3 -DNDEBUG -g0 -std=c++17 -ffp-contract=off -mllvm -amdgpu-enable-vopd=false --no-offload-compress}
LINK=${LINK:-$CXX}
LINKFLAGS=${LINKFLAGS:-}
mkdir -p "$OUT"
I="-I$HERE -I$HERE/tests -I$HERE/../exl3r4d -I$HERE/../exl3import/include -I$HERE/../exl3import/common -I$ROOT/abi"
COMMON="$HERE/../exl3import/common"
ID=$(git -C "$HERE" describe --always --dirty=+dirty --abbrev=12 2>/dev/null || echo nogit)
step() { echo "== $*"; }

if [ "$WHAT" = host ] || [ "$WHAT" = all ]; then
  step "host: exl3i_plan_test"
  $CC -std=c11 -O2 -ffp-contract=off -Wall -Wextra $I "$HERE/tests/exl3i_plan_test.c" "$COMMON/exl3i_decode.c" \
      "$COMMON/exl3_decode.c" -lm -o "$OUT/exl3i_plan_test"
  "$OUT/exl3i_plan_test"
  step "host: exl3i_plan_tab_test"
  ${CXXHOST:-c++} -std=c++17 -O2 -Wall -Wextra $I "$HERE/tests/exl3i_plan_tab_test.cpp" -o "$OUT/exl3i_plan_tab_test"
  "$OUT/exl3i_plan_tab_test"
  step "host: exl3i_twopass_host_test"
  DEFS=""; EXTRA=()
  if [ -f "$ROOT/libr4d/r4d_fp8_frag.h" ]; then
    ${CXXHOST:-c++} -std=c++17 -O2 -c "$HERE/tests/exl3i_twopass_frag.cpp" -o "$OUT/tp_frag.o"; EXTRA+=("$OUT/tp_frag.o")
  else DEFS="$DEFS -DEXL3I_NO_LIBR4D"; fi
  if [ -n "${XREF_C:-}" ] && [ -f "$XREF_C" ]; then
    $CC -std=c11 -O2 -ffp-contract=off -w "-DEXL3I_XREF_C=\"$XREF_C\"" -c "$HERE/tests/exl3i_twopass_xref.c" -o "$OUT/tp_xref.o"
    EXTRA+=("$OUT/tp_xref.o"); DEFS="$DEFS -DEXL3I_HAVE_XREF"
  fi
  $CC -std=c11 -O2 -ffp-contract=off -Wall -Wextra $I $DEFS "$HERE/tests/exl3i_twopass_host_test.c" \
      "$HERE/tests/exl3i_twopass_ref.c" "$HERE/tests/exl3i_a4_ref.c" "$HERE/nt.c" "$HERE/rows.c" \
      "$COMMON/exl3i_decode.c" "$COMMON/exl3_decode.c" \
      "${EXTRA[@]}" -lm -lstdc++ -o "$OUT/exl3i_twopass_host_test"
  "$OUT/exl3i_twopass_host_test"
fi

if [ "$WHAT" = device ] || [ "$WHAT" = all ]; then
  step "device: the plugin's objects (gfx1201)"
  pids=()
  for f in exl3i_nt_cb0 exl3i_nt_cb1 exl3i_nt_cb2 exl3i_a8_prep exl3i_a8_gemm exl3i_a4_prep exl3i_a4_gemm; do
    $CXX $HIPFLAGS -fPIC -falign-functions=4096 $I -c "$HERE/$f.hip" -o "$OUT/$f.o" -Rpass-analysis=kernel-resource-usage \
        > "$OUT/$f.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { cat "$OUT"/*.log | grep -E 'error' | head -20; exit 1; }; done
  for f in nt rows; do
    $CC -std=c11 -O2 -fPIC -ffp-contract=off -Wall -Wextra $I "-DEXL3I_BUILD_TARGET=\"gfx1201\"" "-DEXL3I_BUILD_ID=\"$ID\"" \
        -c "$HERE/$f.c" -o "$OUT/$f.o"
  done
  for f in exl3i_decode exl3_decode exl3_layout; do
    $CC -std=c11 -O2 -fPIC -ffp-contract=off $I -c "$COMMON/$f.c" -o "$OUT/c_$f.o"
  done
  $CC -std=c11 -O2 -ffp-contract=off $I -c "$HERE/tests/exl3i_twopass_ref.c" -o "$OUT/tp_ref.o"
  $CC -std=c11 -O2 -ffp-contract=off $I -I"$HERE/tests" -c "$HERE/tests/exl3i_a4_ref.c" -o "$OUT/a4_ref.o"
  step "device: exl3i.so"
  $LINK -shared -fPIC "$OUT"/exl3i_nt_cb0.o "$OUT"/exl3i_nt_cb1.o "$OUT"/exl3i_nt_cb2.o "$OUT"/exl3i_a8_prep.o \
      "$OUT"/exl3i_a8_gemm.o "$OUT"/exl3i_a4_prep.o "$OUT"/exl3i_a4_gemm.o \
      "$OUT"/nt.o "$OUT"/rows.o "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o $LINKFLAGS -lm -o "$OUT/exl3i.so"
  step "device: exl3i_gpu_test, test_twopass, test_a4, test_ks, test_r16, test_aq, bench_twopass"
  pids=()
  for f in exl3i_gpu_test test_twopass test_a4 test_ks test_r16 test_aq bench_twopass; do
    $CXX $HIPFLAGS $I -c "$HERE/tests/$f.hip" -o "$OUT/t_$f.o" > "$OUT/t_$f.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { grep -hE 'error' "$OUT"/t_*.log | head -20; exit 1; }; done
  $LINK "$OUT"/t_exl3i_gpu_test.o "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o "$OUT"/c_exl3_layout.o $LINKFLAGS -ldl -lm \
      -o "$OUT/exl3i_gpu_test"
  $LINK "$OUT"/t_test_twopass.o "$OUT"/tp_ref.o "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o $LINKFLAGS -ldl -lm \
      -o "$OUT/test_twopass"
  $LINK "$OUT"/t_test_a4.o "$OUT"/tp_ref.o "$OUT"/a4_ref.o "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o $LINKFLAGS \
      -ldl -lm -o "$OUT/test_a4"
  $LINK "$OUT"/t_test_ks.o "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o $LINKFLAGS -ldl -lm -o "$OUT/test_ks"
  $LINK "$OUT"/t_test_r16.o "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o $LINKFLAGS -ldl -lm -o "$OUT/test_r16"
  $LINK "$OUT"/t_test_aq.o "$OUT"/tp_ref.o "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o $LINKFLAGS -ldl -lm -o "$OUT/test_aq"
  $LINK "$OUT"/t_bench_twopass.o "$OUT"/exl3i_a8_prep.o "$OUT"/exl3i_a8_gemm.o "$OUT"/exl3i_a4_prep.o "$OUT"/exl3i_a4_gemm.o \
      "$OUT"/c_exl3i_decode.o "$OUT"/c_exl3_decode.o $LINKFLAGS -ldl -lm -o "$OUT/bench_twopass"
  step "device: gfx1201 code in every device object"
  BUNDLER=${BUNDLER:-clang-offload-bundler}
  for f in exl3i_nt_cb0 exl3i_nt_cb1 exl3i_nt_cb2 exl3i_a8_prep exl3i_a8_gemm exl3i_a4_prep exl3i_a4_gemm; do
    if command -v llvm-objcopy > /dev/null && command -v "$BUNDLER" > /dev/null; then
      llvm-objcopy --dump-section=.hip_fatbin="$OUT/$f.fatbin" "$OUT/$f.o"
      "$BUNDLER" --list --type=o --input="$OUT/$f.fatbin" | grep -q 'gfx1201' || { echo "$f: no gfx1201 code"; exit 1; }
      echo "  $f: $("$BUNDLER" --list --type=o --input="$OUT/$f.fatbin" | grep gfx1201)"
    else
      echo "  (no llvm-objcopy / clang-offload-bundler on PATH: bundle check skipped)"; break
    fi
  done
  step "device: register use and scratch of the A8 and A4 kernels"
  grep -hE 'Function Name|VGPRs:|ScratchSize|Occupancy' "$OUT"/exl3i_a8_prep.log "$OUT"/exl3i_a8_gemm.log \
      "$OUT"/exl3i_a4_prep.log "$OUT"/exl3i_a4_gemm.log \
    | sed -E 's/.*remark: +//; s/ \[-Rpass-analysis=kernel-resource-usage\]//' | paste - - - - | sed 's/\t/  /g'
  echo "built $ID into $OUT"
fi
