# gemma4_exl3 architecture plugin: gemma4_bf16 with EXL3-V3 trunk linears
# Out-of-tree build against installed Radiance 2.2.0 (ABI 43)

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(gemma4_exl3 LANGUAGES C CXX)
  set(RAD_PLUGIN_INSTALL_HOME "${CMAKE_BINARY_DIR}/home" CACHE PATH "the \$RADIANCE_HOME this build installs under")
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  set(GEMMA4_EXL3_ABI 43)
  if(NOT RADIANCE_ABI_VERSION EQUAL GEMMA4_EXL3_ABI)
    message(FATAL_ERROR "gemma4_exl3 is written against radiance plugin ABI ${GEMMA4_EXL3_ABI} (radiance 2.2.0); "
                        "the radiance found has ABI ${RADIANCE_ABI_VERSION}. Point CMAKE_PREFIX_PATH at a matching "
                        "install (RADIANCE_VERSION).")
  endif()
endif()

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/RADIANCE_VERSION" _gemma4_exl3_pin LIMIT_COUNT 1)
string(REGEX MATCH "^([0-9]+\\.[0-9]+\\.[0-9]+)" _pin_m "${_gemma4_exl3_pin}")
set(GEMMA4_EXL3_PIN_VER "${CMAKE_MATCH_1}")

if(EXISTS "${RADIANCE_INCLUDE_DIR}/../bin/radiance")
  file(STRINGS "${RADIANCE_INCLUDE_DIR}/../bin/radiance" _rad_versions REGEX "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  if(NOT GEMMA4_EXL3_PIN_VER IN_LIST _rad_versions)
    message(FATAL_ERROR "gemma4_exl3 pinned to radiance ${GEMMA4_EXL3_PIN_VER} but install is ${_rad_versions}")
  endif()
endif()

# exl3_dense_op.h (the dense EXL3 projection helpers) is qwen35_exl3's: included, not copied.
set(GEMMA4_EXL3_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/../qwen35_exl3
    ${CMAKE_CURRENT_SOURCE_DIR}/../exl3import/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../exl3import/common
)

rad_add_plugin(gemma4_exl3 architectures
  SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/gemma4_exl3.cpp
  INCLUDES
    ${GEMMA4_EXL3_INCLUDES}
)

# Test executable for the gemma4_exl3 declared graph (no GPU, no model file)
enable_testing()
add_executable(gemma4_exl3_test
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemma4_exl3_test.cpp
)
target_include_directories(gemma4_exl3_test PRIVATE
  ${GEMMA4_EXL3_INCLUDES}
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${RADIANCE_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../tests
)
target_link_libraries(gemma4_exl3_test PRIVATE stdc++)
add_test(NAME gemma4_exl3_test COMMAND gemma4_exl3_test)
