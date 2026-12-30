# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Anton Maurer

cmake_minimum_required(VERSION 3.20)
project(osv-web-player LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OSV_BUILD_TOOLS "Build native CLI tools (osv_probe, osv_gen_sample)" ON)
option(OSV_BUILD_TESTS "Build native C++ unit & integration test suite" ON)

set(OSV_CORE_SOURCES
    cpp/src/platform.cpp
    cpp/src/protobuf.cpp
    cpp/src/djmd.cpp
    cpp/src/isobmff.cpp
    cpp/src/fmp4.cpp
    cpp/src/timeline.cpp
    cpp/src/geometry.cpp
    cpp/src/stabilizer.cpp
    cpp/src/color.cpp
    cpp/src/camera.cpp
    cpp/src/player_engine.cpp
    cpp/src/wasm_abi.cpp
)

add_library(osv_core STATIC ${OSV_CORE_SOURCES})
target_include_directories(osv_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)

if(EMSCRIPTEN)
    # Emscripten WebAssembly build path
    target_compile_options(osv_core PRIVATE -O3 -fno-exceptions -fno-rtti -msimd128)
    add_executable(osv_core_wasm cpp/src/wasm_abi.cpp)
    target_link_libraries(osv_core_wasm PRIVATE osv_core)
    set_target_properties(osv_core_wasm PROPERTIES
        OUTPUT_NAME "osv_core"
        SUFFIX ".wasm"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/dist"
    )
    target_link_options(osv_core_wasm PRIVATE
        -O3
        -sSTANDALONE_WASM=1
        -sALLOW_MEMORY_GROWTH=1
        -sINITIAL_MEMORY=16777216
        -Wl,--no-entry
        -Wl,--export-dynamic
    )
else()
    if(MSVC)
        target_compile_options(osv_core PRIVATE /W4 /O2)
    else()
        target_compile_options(osv_core PRIVATE -Wall -Wextra -Wpedantic -O2 -fno-exceptions -fno-rtti)
    endif()

    if(OSV_BUILD_TOOLS)
        add_executable(osv_probe cpp/tools/osv_probe.cpp)
        target_link_libraries(osv_probe PRIVATE osv_core)
        target_compile_options(osv_probe PRIVATE -Wall -Wextra -O2)

        add_executable(osv_gen_sample cpp/tools/osv_gen_sample.cpp)
        target_link_libraries(osv_gen_sample PRIVATE osv_core)
        target_compile_options(osv_gen_sample PRIVATE -Wall -Wextra -O2)
    endif()

    if(OSV_BUILD_TESTS)
        enable_testing()
        add_executable(osv_tests cpp/tests/test_suite.cpp)
        target_link_libraries(osv_tests PRIVATE osv_core)
        target_compile_options(osv_tests PRIVATE -Wall -Wextra -O2)
        add_test(NAME osv_unit_tests COMMAND osv_tests)
    endif()
endif()
