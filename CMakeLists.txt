cmake_minimum_required(VERSION 3.26)
project(moloverlay LANGUAGES CXX OBJCXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC src/moloverlay/_core.mm)
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_options(_core PRIVATE -fobjc-arc -Wno-c23-extensions)
target_link_libraries(_core PRIVATE "-framework Metal" "-framework Foundation")

nanobind_add_stub(_core_stub
  MODULE _core
  OUTPUT _core.pyi
  PYTHON_PATH $<TARGET_FILE_DIR:_core>
  DEPENDS _core
  INCLUDE_PRIVATE
)

install(TARGETS _core LIBRARY DESTINATION moloverlay)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/_core.pyi DESTINATION moloverlay)
