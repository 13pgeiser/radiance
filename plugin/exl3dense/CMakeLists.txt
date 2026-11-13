# exl3dense -- the canonical-EXL3 dense dequant kernel library.
#
# Standalone against an installed radiance 1.17.0 (plugin ABI 35):
#   cmake -S plugin/exl3dense -B build-exl3dense -G Ninja \
#         -DCMAKE_PREFIX_PATH=/path/to/radiance-1.12.0
#   cmake --build build-exl3dense -j4
# In radiance's tree it is an ordinary kernel plugin (rad_add_plugin is already defined).
#
# Host only without a HIP compiler: the host oracle row still builds and runs. With RAD_HIP_FOUND
# the device source is added for the engine's GPU targets (gfx1201 in the pinned 1.12.0 install).
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(exl3dense LANGUAGES C CXX)
  set(RAD_PLUGIN_INSTALL_HOME "${CMAKE_BINARY_DIR}/home" CACHE PATH "the \$RADIANCE_HOME this build installs under")
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  set(EXL3DENSE_ABI 35)
  if(NOT RADIANCE_ABI_VERSION EQUAL EXL3DENSE_ABI)
    message(FATAL_ERROR "exl3dense is written against radiance plugin ABI ${EXL3DENSE_ABI} "
                        "(radiance 1.17.0); the radiance found has ABI ${RADIANCE_ABI_VERSION}. "
                        "Point CMAKE_PREFIX_PATH at a matching install (RADIANCE_VERSION).")
  endif()
endif()

enable_language(C)

set(EXL3IMPORT ${CMAKE_CURRENT_SOURCE_DIR}/../exl3import)
set(EXL3DENSE_COMMON
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_ref.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear_ref.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exports.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/embed_tq.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/embed_exl3i.cpp
    ${EXL3IMPORT}/common/exl3_decode.c
    ${EXL3IMPORT}/common/exl3i_decode.c)
set(EXL3DENSE_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${EXL3IMPORT}/common
    ${EXL3IMPORT}/include)

if(NOT RAD_HIP_FOUND)
  message(STATUS "exl3dense: this radiance has no device build -- only the host oracle row is built")
  rad_add_plugin(exl3dense kernels SOURCES ${EXL3DENSE_COMMON} INCLUDES ${EXL3DENSE_INCLUDES})
else()
  get_property(_exl3dense_langs GLOBAL PROPERTY ENABLED_LANGUAGES)
  if(NOT "HIP" IN_LIST _exl3dense_langs)
    enable_language(HIP)
  endif()
  rad_add_plugin(exl3dense kernels
                  SOURCES ${EXL3DENSE_COMMON} INCLUDES ${EXL3DENSE_INCLUDES}
                  HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense.hip
                              ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear.hip
                              ${CMAKE_CURRENT_SOURCE_DIR}/embed_tq.hip
                              ${CMAKE_CURRENT_SOURCE_DIR}/embed_exl3i.hip)
  target_compile_definitions(exl3dense PRIVATE EXL3DENSE_WITH_DEVICE=1)
endif()

# exl3_decode.c's orderings are bit-exact: an FMA that fused a multiply into a Hadamard sum would
# move the host oracle (and so the device-vs-oracle check) off exllamav3's own decode.
set_source_files_properties(${EXL3IMPORT}/common/exl3_decode.c ${EXL3IMPORT}/common/exl3i_decode.c
                            PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
                                       C_STANDARD 99 C_STANDARD_REQUIRED ON)
target_compile_options(exl3dense PRIVATE -ffp-contract=off)
find_library(EXL3DENSE_LIBM m)
if(EXL3DENSE_LIBM)
  target_link_libraries(exl3dense PRIVATE ${EXL3DENSE_LIBM})
endif()

# The host-only synthetic check: canonical planes in, host oracle out, compared against
# exl3_decode_rows + rad_f32_to_bf16. No card, no engine, no radiance runtime needed.
enable_testing()
add_executable(exl3dense_synthetic_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/synthetic_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_ref.cpp
               ${EXL3IMPORT}/common/exl3_decode.c)
target_include_directories(exl3dense_synthetic_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_synthetic_test PRIVATE radiance::abi)
target_compile_options(exl3dense_synthetic_test PRIVATE -ffp-contract=off)
if(EXL3DENSE_LIBM)
  target_link_libraries(exl3dense_synthetic_test PRIVATE ${EXL3DENSE_LIBM})
endif()
add_test(NAME exl3dense_synthetic COMMAND exl3dense_synthetic_test)
set_tests_properties(exl3dense_synthetic PROPERTIES LABELS host)

# The fused linear's host check: the reference against an independent oracle that forms the full
# f32 weight with exl3_decode_rows and multiplies, plus the malformed-call refusals.
add_executable(exl3dense_linear_host_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/linear_host_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear_ref.cpp
               ${EXL3IMPORT}/common/exl3_decode.c)
target_include_directories(exl3dense_linear_host_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_linear_host_test PRIVATE radiance::abi)
target_compile_options(exl3dense_linear_host_test PRIVATE -ffp-contract=off)
if(EXL3DENSE_LIBM)
  target_link_libraries(exl3dense_linear_host_test PRIVATE ${EXL3DENSE_LIBM})
endif()
add_test(NAME exl3dense_linear_host COMMAND exl3dense_linear_host_test)
set_tests_properties(exl3dense_linear_host PROPERTIES LABELS host)


# embed_exl3i's host check: the host row against the exl3i oracle (exl3i_decode_rows + one RNE bf16) over every codebook,
# integer / fractional / sub-1 rates and both row orders, the layout hook and the malformed calls.
add_executable(exl3dense_embed_exl3i_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/embed_exl3i_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/embed_exl3i.cpp
               ${EXL3IMPORT}/common/exl3_decode.c
               ${EXL3IMPORT}/common/exl3i_decode.c)
target_include_directories(exl3dense_embed_exl3i_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_embed_exl3i_test PRIVATE radiance::abi)
target_compile_options(exl3dense_embed_exl3i_test PRIVATE -ffp-contract=off)
if(EXL3DENSE_LIBM)
  target_link_libraries(exl3dense_embed_exl3i_test PRIVATE ${EXL3DENSE_LIBM})
endif()
add_test(NAME exl3dense_embed_exl3i COMMAND exl3dense_embed_exl3i_test)
set_tests_properties(exl3dense_embed_exl3i PROPERTIES LABELS host)

# The device row against the host row, bit for bit, and its time at the 27B's table (n_vocab 248320, n_embd 5120)
# beside embed_tq's (label gpu: needs a card; not run by -L host).
if(RAD_HIP_FOUND)
  add_executable(exl3dense_embed_exl3i_gpu_test
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/embed_exl3i_gpu_test.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/embed_exl3i.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/embed_exl3i.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/embed_tq.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/embed_tq.cpp
                 ${EXL3IMPORT}/common/exl3_decode.c
                 ${EXL3IMPORT}/common/exl3i_decode.c)
  target_include_directories(exl3dense_embed_exl3i_gpu_test PRIVATE ${EXL3DENSE_INCLUDES})
  target_link_libraries(exl3dense_embed_exl3i_gpu_test PRIVATE radiance::abi)
  target_compile_options(exl3dense_embed_exl3i_gpu_test PRIVATE -ffp-contract=off)
  if(EXL3DENSE_LIBM)
    target_link_libraries(exl3dense_embed_exl3i_gpu_test PRIVATE ${EXL3DENSE_LIBM})
  endif()
  add_test(NAME exl3dense_embed_exl3i_gpu COMMAND exl3dense_embed_exl3i_gpu_test)
  set_tests_properties(exl3dense_embed_exl3i_gpu PROPERTIES LABELS gpu)
endif()
