# exl3i -- the gfx1201 kernel library for EXL3-V3's dense linear (exl3i_dense). Built from the repository's top level,
# or on its own against an installed radiance:
#
#   cmake -S plugin/exl3i -B build-exl3i -DCMAKE_PREFIX_PATH=<radiance install prefix>
#
# DEVICE ONLY (exl3r4d's rules: a device build targeting gfx1201). The kernel is exl3r4d's (../exl3r4d: its common
# device header and argument block) with the decode a rate policy; the two codebooks compile as two translation units.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(exl3i LANGUAGES C CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  enable_testing()
  set(EXL3I_STANDALONE ON)
endif()
enable_language(C)

if(NOT RADIANCE_ABI_VERSION EQUAL 35)
  message(FATAL_ERROR "exl3i is written against radiance ABI 35; the radiance found is ABI ${RADIANCE_ABI_VERSION}")
endif()

set(EXL3I_C_FLAGS -ffp-contract=off -Wall -Wextra)
set(EXL3I_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/../exl3import/common)
set(EXL3I_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../exl3r4d
    ${CMAKE_CURRENT_SOURCE_DIR}/../exl3import/include ${EXL3I_COMMON})

# The host plan test needs no device: the run-time plan against the oracle, every fractional rate and lane.
add_executable(exl3i_plan_test tests/exl3i_plan_test.c ${EXL3I_COMMON}/exl3i_decode.c ${EXL3I_COMMON}/exl3_decode.c)
target_include_directories(exl3i_plan_test PRIVATE ${EXL3I_INCLUDES})
target_compile_options(exl3i_plan_test PRIVATE -ffp-contract=off)
find_library(EXL3I_LIBM m)
if(EXL3I_LIBM)
  target_link_libraries(exl3i_plan_test ${EXL3I_LIBM})
endif()
add_test(NAME exl3i_plan_test COMMAND exl3i_plan_test)
set_tests_properties(exl3i_plan_test PROPERTIES LABELS "host")

set(EXL3I_HIP OFF)
if(RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
  rad_plugin_gpu_targets(EXL3I_TARGETS "^gfx1201$")
  if(EXL3I_TARGETS)
    set(EXL3I_HIP ON)
  else()
    message(STATUS "exl3i: left out -- this build targets '${RAD_GPU_TARGETS}', and the library is gfx1201 code")
  endif()
else()
  message(STATUS "exl3i: left out -- no device build (RAD_HIP_FOUND=${RAD_HIP_FOUND}, RAD_WITH_HIP=${RAD_WITH_HIP})")
endif()

if(EXL3I_HIP)
  if(EXL3I_STANDALONE AND NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "${EXL3I_TARGETS}")
  endif()
  if(EXL3I_STANDALONE)
    enable_language(HIP)
  endif()
  rad_add_plugin(exl3i kernels
    SOURCES rows.c nt.c ${EXL3I_COMMON}/exl3i_decode.c ${EXL3I_COMMON}/exl3_decode.c
    HIP_SOURCES exl3i_nt_cb0.hip exl3i_nt_cb1.hip
    INCLUDES ${EXL3I_INCLUDES}
    GPU_TARGETS ${EXL3I_TARGETS})
  set_target_properties(exl3i PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
  target_compile_options(exl3i PRIVATE $<$<COMPILE_LANGUAGE:C>:${EXL3I_C_FLAGS}>)
  option(EXL3I_ALIGN_PAGE "start every exl3i device function on a 4 KB boundary (exl3r4d's P9-L7)" ON)
  if(EXL3I_ALIGN_PAGE)
    target_compile_options(exl3i PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-falign-functions=4096>)
  endif()
  string(REPLACE ";" " " _exl3i_bt "${EXL3I_TARGETS}")
  # The build id the plugin reports (rad_plugin_info's description): the tree's commit, "+dirty" with local changes.
  # A tree copied off its checkout has no git: -DEXL3I_BUILD_ID=<commit> says which it is.
  set(EXL3I_BUILD_ID "" CACHE STRING "the build id to report (default: git describe of the source tree)")
  set(_exl3i_id "${EXL3I_BUILD_ID}")
  if(NOT _exl3i_id)
    execute_process(COMMAND git -C ${CMAKE_CURRENT_SOURCE_DIR} describe --always --dirty=+dirty --abbrev=12
                    OUTPUT_VARIABLE _exl3i_id OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT _exl3i_id)
    set(_exl3i_id "nogit")
  endif()
  target_compile_definitions(exl3i PRIVATE "EXL3I_BUILD_TARGET=\"${_exl3i_bt}\"" "EXL3I_BUILD_ID=\"${_exl3i_id}\"")
  if(EXL3I_LIBM)
    target_link_libraries(exl3i PRIVATE ${EXL3I_LIBM})
  endif()

  # The device selftest (tests/exl3i_gpu_test.hip): the row through its plugin ABI against the C oracle.
  add_executable(exl3i_gpu_test tests/exl3i_gpu_test.hip ${EXL3I_COMMON}/exl3i_decode.c ${EXL3I_COMMON}/exl3_decode.c
                 ${EXL3I_COMMON}/exl3_layout.c)
  set_source_files_properties(tests/exl3i_gpu_test.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(exl3i_gpu_test PRIVATE ${EXL3I_INCLUDES} ${RADIANCE_INCLUDE_DIR})
  find_library(EXL3I_DL dl)
  if(EXL3I_DL)
    target_link_libraries(exl3i_gpu_test ${EXL3I_DL})
  endif()
  if(EXL3I_LIBM)
    target_link_libraries(exl3i_gpu_test ${EXL3I_LIBM})
  endif()
  add_test(NAME exl3i_gpu_test COMMAND exl3i_gpu_test $<TARGET_FILE:exl3i>)
  set_tests_properties(exl3i_gpu_test PROPERTIES LABELS "gpu")
endif()
