# exl3dense -- the canonical-EXL3 dense dequant kernel library.
#
# Standalone against an installed radiance 1.12.0 (plugin ABI 27):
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
  set(EXL3DENSE_ABI 27)
  if(NOT RADIANCE_ABI_VERSION EQUAL EXL3DENSE_ABI)
    message(FATAL_ERROR "exl3dense is written against radiance plugin ABI ${EXL3DENSE_ABI} "
                        "(radiance 1.12.0); the radiance found has ABI ${RADIANCE_ABI_VERSION}. "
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
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_rec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_copy.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_dump.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_gemm_f16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exports.cpp
    ${EXL3IMPORT}/common/exl3_decode.c)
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
                              ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_copy.hip
                              ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_dump.hip
                              ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_gemm_f16.hip
                              ${CMAKE_CURRENT_SOURCE_DIR}/embed_q.hip
                              ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_wmma.hip)
  target_compile_definitions(exl3dense PRIVATE EXL3DENSE_WITH_DEVICE=1)
endif()

# exl3_decode.c's orderings are bit-exact: an FMA that fused a multiply into a Hadamard sum would
# move the host oracle (and so the device-vs-oracle check) off exllamav3's own decode.
set_source_files_properties(${EXL3IMPORT}/common/exl3_decode.c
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

# WS-A's real blocks (tests/night/vectors in the night worktree). The test is built always; its
# ctest entry exists only when the directory was named at configure time, since the vectors are
# outside this plugin.
set(EXL3DENSE_VECTOR_DIR "" CACHE PATH "WS-A EXL3 vector directory (tests/night/vectors)")
add_executable(exl3dense_vector_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_ref.cpp
               ${EXL3IMPORT}/common/exl3_decode.c)
target_include_directories(exl3dense_vector_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_vector_test PRIVATE radiance::abi)
target_compile_options(exl3dense_vector_test PRIVATE -ffp-contract=off)
if(EXL3DENSE_LIBM)
  target_link_libraries(exl3dense_vector_test PRIVATE ${EXL3DENSE_LIBM})
endif()
if(EXL3DENSE_VECTOR_DIR)
  add_test(NAME exl3dense_vectors COMMAND exl3dense_vector_test ${EXL3DENSE_VECTOR_DIR})
  set_tests_properties(exl3dense_vectors PROPERTIES LABELS host)
endif()

# The fused linear's host check: the reference against an independent oracle that forms the full
# f32 weight with exl3_decode_rows and multiplies, plus the malformed-call refusals.
add_executable(exl3dense_linear_host_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/linear_host_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear_ref.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_rec.cpp
               ${EXL3IMPORT}/common/exl3_decode.c)
target_include_directories(exl3dense_linear_host_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_linear_host_test PRIVATE radiance::abi)
target_compile_options(exl3dense_linear_host_test PRIVATE -ffp-contract=off)
if(EXL3DENSE_LIBM)
  target_link_libraries(exl3dense_linear_host_test PRIVATE ${EXL3DENSE_LIBM})
endif()
add_test(NAME exl3dense_linear_host COMMAND exl3dense_linear_host_test)
set_tests_properties(exl3dense_linear_host PROPERTIES LABELS host)

# The record conversion against exl3_decode.c's independent tile reader, every served K.
add_executable(exl3dense_rec_host_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/rec_host_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_rec.cpp
               ${EXL3IMPORT}/common/exl3_decode.c)
target_include_directories(exl3dense_rec_host_test PRIVATE ${EXL3DENSE_INCLUDES})
target_compile_options(exl3dense_rec_host_test PRIVATE -ffp-contract=off)
if(EXL3DENSE_LIBM)
  target_link_libraries(exl3dense_rec_host_test PRIVATE ${EXL3DENSE_LIBM})
endif()
add_test(NAME exl3dense_rec_host COMMAND exl3dense_rec_host_test)
set_tests_properties(exl3dense_rec_host PROPERTIES LABELS host)

# The column-window copy: a bf16 block into a wider buffer's window, and nothing else. Host row,
# refusals, and the untouched columns.
add_executable(exl3dense_copy_host_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/copy_host_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_copy.cpp)
target_include_directories(exl3dense_copy_host_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_copy_host_test PRIVATE radiance::abi)
target_compile_options(exl3dense_copy_host_test PRIVATE -ffp-contract=off)
add_test(NAME exl3dense_copy_host COMMAND exl3dense_copy_host_test)
set_tests_properties(exl3dense_copy_host PROPERTIES LABELS host)

# The plain f16 weight the engine's gemm_nt cannot take: the host reference against an independent
# f64 oracle, and the refusals (a wrong dtype, a strided weight, a row narrower than K, rows past M).
add_executable(exl3dense_gemm_f16_host_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemm_f16_host_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_gemm_f16.cpp)
target_include_directories(exl3dense_gemm_f16_host_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_gemm_f16_host_test PRIVATE radiance::abi)
target_compile_options(exl3dense_gemm_f16_host_test PRIVATE -ffp-contract=off)
add_test(NAME exl3dense_gemm_f16_host COMMAND exl3dense_gemm_f16_host_test)
set_tests_properties(exl3dense_gemm_f16_host PROPERTIES LABELS host)

# The debugging dump: two dumps concatenate with their headers, the values are the operand's f32, and
# nothing at all happens when EXL3DENSE_DUMP is unset.
add_executable(exl3dense_dump_host_test
               ${CMAKE_CURRENT_SOURCE_DIR}/tests/dump_host_test.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_dump.cpp)
target_include_directories(exl3dense_dump_host_test PRIVATE ${EXL3DENSE_INCLUDES})
target_link_libraries(exl3dense_dump_host_test PRIVATE radiance::abi)
target_compile_options(exl3dense_dump_host_test PRIVATE -ffp-contract=off)
add_test(NAME exl3dense_dump_host COMMAND exl3dense_dump_host_test)
set_tests_properties(exl3dense_dump_host PROPERTIES LABELS host)

# The device-vs-oracle test. Built whenever HIP is available, but registered with ctest only
# through -DEXL3DENSE_GPU_TESTS=ON: a GPU run needs the orchestrator's permit and the gpu0 flock.
option(EXL3DENSE_GPU_TESTS "register the device-vs-oracle test (needs a permitted GPU run)" OFF)
if(RAD_HIP_FOUND)
  add_executable(exl3dense_gpu_test
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu_vector_test.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_ref.cpp
                 ${EXL3IMPORT}/common/exl3_decode.c)
  target_include_directories(exl3dense_gpu_test PRIVATE ${EXL3DENSE_INCLUDES})
  target_link_libraries(exl3dense_gpu_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${EXL3DENSE_LIBM})
  target_compile_options(exl3dense_gpu_test PRIVATE -ffp-contract=off)
  set_target_properties(exl3dense_gpu_test PROPERTIES HIP_ARCHITECTURES "${RAD_GPU_TARGETS}")
  if(EXL3DENSE_GPU_TESTS AND EXL3DENSE_VECTOR_DIR)
    add_test(NAME exl3dense_gpu COMMAND exl3dense_gpu_test ${EXL3DENSE_VECTOR_DIR})
    set_tests_properties(exl3dense_gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  endif()

  # The fused linear's device check (both bands against the host reference) and its case runner,
  # the hook exllamav3_linear_compare.py drives against the native operator.
  add_executable(exl3dense_linear_gpu_test
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu_linear_test.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_wmma.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_linear_ref.cpp
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_rec.cpp
                 ${EXL3IMPORT}/common/exl3_decode.c)
  target_include_directories(exl3dense_linear_gpu_test PRIVATE ${EXL3DENSE_INCLUDES})
  target_link_libraries(exl3dense_linear_gpu_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${EXL3DENSE_LIBM})
  target_compile_options(exl3dense_linear_gpu_test PRIVATE -ffp-contract=off)
  set_target_properties(exl3dense_linear_gpu_test PROPERTIES HIP_ARCHITECTURES "${RAD_GPU_TARGETS}")
  if(EXL3DENSE_GPU_TESTS AND EXL3DENSE_VECTOR_DIR)
    add_test(NAME exl3dense_linear_gpu COMMAND exl3dense_linear_gpu_test ${EXL3DENSE_VECTOR_DIR})
    set_tests_properties(exl3dense_linear_gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  endif()

  # The dump's device row against its host row: byte-identical, and inert without the variable.
  add_executable(exl3dense_dump_gpu_test
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/dump_gpu_test.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_dump.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_dump.cpp)
  target_include_directories(exl3dense_dump_gpu_test PRIVATE ${EXL3DENSE_INCLUDES})
  target_link_libraries(exl3dense_dump_gpu_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME})
  target_compile_options(exl3dense_dump_gpu_test PRIVATE -ffp-contract=off)
  set_target_properties(exl3dense_dump_gpu_test PROPERTIES HIP_ARCHITECTURES "${RAD_GPU_TARGETS}")
  add_test(NAME exl3dense_dump_gpu COMMAND exl3dense_dump_gpu_test)
  set_tests_properties(exl3dense_dump_gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)

  # The column-window copy on the card: the same bytes as the host row, with the destination window
  # strided and every column around it untouched.
  add_executable(exl3dense_copy_gpu_test
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/copy_gpu_test.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_copy.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_copy.cpp)
  target_include_directories(exl3dense_copy_gpu_test PRIVATE ${EXL3DENSE_INCLUDES})
  target_link_libraries(exl3dense_copy_gpu_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME})
  target_compile_options(exl3dense_copy_gpu_test PRIVATE -ffp-contract=off)
  set_target_properties(exl3dense_copy_gpu_test PROPERTIES HIP_ARCHITECTURES "${RAD_GPU_TARGETS}")
  add_test(NAME exl3dense_copy_gpu COMMAND exl3dense_copy_gpu_test)
  set_tests_properties(exl3dense_copy_gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)

  # The f16-weight GEMM on the card: bit-identical to the host reference at the real projection's
  # geometry, for both destination dtypes, and the launch row's refusals.
  add_executable(exl3dense_gemm_f16_gpu_test
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemm_f16_gpu_test.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_gemm_f16.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/exl3dense_gemm_f16.cpp)
  target_include_directories(exl3dense_gemm_f16_gpu_test PRIVATE ${EXL3DENSE_INCLUDES})
  target_link_libraries(exl3dense_gemm_f16_gpu_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME})
  target_compile_options(exl3dense_gemm_f16_gpu_test PRIVATE -ffp-contract=off)
  set_target_properties(exl3dense_gemm_f16_gpu_test PROPERTIES HIP_ARCHITECTURES "${RAD_GPU_TARGETS}")
  add_test(NAME exl3dense_gemm_f16_gpu COMMAND exl3dense_gemm_f16_gpu_test)
  set_tests_properties(exl3dense_gemm_f16_gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
endif()
