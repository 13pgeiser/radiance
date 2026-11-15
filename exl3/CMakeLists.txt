# radiance-exl3 in the tree: EXL3 trellis experts (exllamav3's format) for radiance.
#
# Imported from mikoskinen/r9700-exact-serving's exl3/current branch (radiance-exl3, Apache-2.0;
# LICENSE and NOTICE here). Built with the tree's own rad_add_plugin, like libr4d and libquant:
#   kernels/exl3r4d     the gfx1201 kernel library (moe_exl3_gate_up / moe_exl3_down and friends)
#   kernels/exl3ref     the host reference library for the same ops (declares itself a reference)
#   quantizers/exl3     the `exl3` quantiser, which imports packed EXL3 planes into a .rad
#   common/             the canonical EXL3 decode and layout, shared by all three, and its C tests
#   include/            the interface headers: op schemas, operand positions, EXL3_IFACE_VERSION
# arch/common/exl3/ vendors include/exl3_abi.h, include/exl3_encoding.h and common/exl3_decode.h for
# the architecture plugins (arch/common is installed on its own); exl3_vendor_check holds the copies
# to these.
#
# Each subdirectory still builds on its own against an installed radiance
# (`cmake -S exl3/kernels/exl3r4d -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`).
set(EXL3_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
set(EXL3_IN_TREE ON)
enable_language(C)
# The subdirectories refuse an ABI they were not written against; the tree's number is the one in
# abi/rad_abi.h (the package config states the same later, for installed builds).
file(STRINGS "${PROJECT_SOURCE_DIR}/abi/rad_abi.h" _exl3_abi_line REGEX "^#define[ \t]+RAD_ABI_VERSION[ \t]")
string(REGEX MATCH "[0-9]+" RADIANCE_ABI_VERSION "${_exl3_abi_line}")
if(RAD_BUILD_TESTS)
  enable_testing()
endif()
# The docs check (exl3ref_ops_doc) reads tools/ops_doc_check.sh from this source tree.
set(RADIANCE_SRC ${PROJECT_SOURCE_DIR})

add_subdirectory(common)
add_subdirectory(quantizers/exl3)
add_subdirectory(kernels/exl3ref)
add_subdirectory(kernels/exl3r4d)

if(RAD_BUILD_TESTS)
  # The architecture plugins' copies of the interface headers must be these, apart from
  # exl3_encoding.h's one include path ("../common/exl3_decode.h" -> "exl3_decode.h").
  set(_v ${PROJECT_SOURCE_DIR}/arch/common/exl3)
  add_test(NAME exl3_vendor_check
           COMMAND sh -c "cmp \"$0/include/exl3_abi.h\" \"$1/exl3_abi.h\" && cmp \"$0/common/exl3_decode.h\" \"$1/exl3_decode.h\" && sed 's|\"../common/exl3_decode.h\"|\"exl3_decode.h\"|' \"$0/include/exl3_encoding.h\" | cmp - \"$1/exl3_encoding.h\""
                   ${EXL3_ROOT} ${_v})
  set_tests_properties(exl3_vendor_check PROPERTIES LABELS "host;unit")
endif()
