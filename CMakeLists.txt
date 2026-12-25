cmake_minimum_required(VERSION 3.26)
if(NOT APPLE)
  message(FATAL_ERROR "moloverlay requires macOS with Metal (Apple Silicon)")
endif()
project(moloverlay LANGUAGES CXX OBJCXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

set(KERNELS_METAL "${CMAKE_CURRENT_SOURCE_DIR}/src/moloverlay/kernels.metal")
set(KERNELS_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/kernels_metal.h")
add_custom_command(
  OUTPUT "${KERNELS_HEADER}"
  COMMAND "${CMAKE_COMMAND}"
    "-DINPUT=${KERNELS_METAL}"
    "-DOUTPUT=${KERNELS_HEADER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
  DEPENDS "${KERNELS_METAL}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
  COMMENT "Embedding kernels.metal into kernels_metal.h"
  VERBATIM
)

nanobind_add_module(_core NB_STATIC src/moloverlay/_core.mm "${KERNELS_HEADER}")
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_options(_core PRIVATE -fobjc-arc)
target_include_directories(_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(_core PRIVATE "-framework Metal" "-framework Foundation")

install(TARGETS _core LIBRARY DESTINATION moloverlay)

if(NOT CMAKE_CROSSCOMPILING)
  nanobind_add_stub(_core_stub
    MODULE _core
    OUTPUT _core.pyi
    PYTHON_PATH $<TARGET_FILE_DIR:_core>
    DEPENDS _core
    INCLUDE_PRIVATE
  )
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/_core.pyi DESTINATION moloverlay)
endif()
