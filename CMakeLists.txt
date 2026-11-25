cmake_minimum_required(VERSION 3.26)
project(metalrocs LANGUAGES CXX OBJCXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC src/metalrocs/_core.mm)
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_options(_core PRIVATE -fobjc-arc -Wno-c23-extensions)
target_link_libraries(_core PRIVATE "-framework Metal" "-framework Foundation")

install(TARGETS _core LIBRARY DESTINATION metalrocs)
