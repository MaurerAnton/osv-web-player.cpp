#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Compiles the freestanding C++23 core directly to dist/osv_core.wasm using
# Clang (wasm32 target + wasm-ld) or Emscripten (em++), with zero runtime bloat.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/dist"
OBJ_DIR="${ROOT_DIR}/build-wasm"
mkdir -p "${OUT_DIR}" "${OBJ_DIR}"

SOURCES=(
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

# Resolve Clang + wasm-ld toolchain automatically
CLANG_BIN="${CXX_WASM:-}"
WASM_LD="${WASM_LD:-}"

if [[ -z "${CLANG_BIN}" ]]; then
    if [[ -x "/home/user/.cache/pchat-toolchain/llvm23/usr/lib/llvm-23/bin/clang++" ]]; then
        LLVM_ROOT="/home/user/.cache/pchat-toolchain/llvm23"
        export LD_LIBRARY_PATH="${LLVM_ROOT}/usr/lib/x86_64-linux-gnu:${LLVM_ROOT}/usr/lib/llvm-23/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        CLANG_BIN="${LLVM_ROOT}/usr/lib/llvm-23/bin/clang++"
        WASM_LD="${LLVM_ROOT}/usr/lib/llvm-23/bin/wasm-ld"
    elif command -v clang++ >/dev/null 2>&1; then
        CLANG_BIN="$(command -v clang++)"
    fi
fi

if [[ -z "${WASM_LD}" ]]; then
    for cand in wasm-ld wasm-ld-23 wasm-ld-21 wasm-ld-20 wasm-ld-19 wasm-ld-18 wasm-ld-17; do
        if command -v "${cand}" >/dev/null 2>&1; then
            WASM_LD="$(command -v "${cand}")"
            break
        fi
    done
fi

if [[ -n "${CLANG_BIN}" && -n "${WASM_LD}" ]]; then
    echo "[build-wasm] Compiling C++23 -> wasm32 with ${CLANG_BIN} + ${WASM_LD}"
    CXXFLAGS=(
        --target=wasm32
        -std=c++23
        -O3
        -flto
        -ffreestanding
        -fno-exceptions
        -fno-rtti
        -fno-threadsafe-statics
        -fvisibility=hidden
        -mbulk-memory
        -mnontrapping-fptoint
        -msimd128
        -DOSV_WASM_FREESTANDING=1
        -I"${ROOT_DIR}/cpp/include"
        -Wall -Wextra -Wpedantic
    )

    OBJS=()
    for src in "${SOURCES[@]}"; do
        base="$(basename "${src}" .cpp)"
        obj="${OBJ_DIR}/${base}.o"
        "${CLANG_BIN}" "${CXXFLAGS[@]}" -c "${ROOT_DIR}/${src}" -o "${obj}"
        OBJS+=("${obj}")
    done

    # 8 MiB initial linear memory, 1 MiB stack, growable up to 1 GiB
    "${WASM_LD}" \
        --no-entry \
        --export-dynamic \
        --lto-O3 \
        --gc-sections \
        --strip-debug \
        -z stack-size=1048576 \
        --initial-memory=8388608 \
        --max-memory=1073741824 \
        "${OBJS[@]}" \
        -o "${OUT_DIR}/osv_core.wasm"

    # Copy web player assets into dist/ for single-folder deployment when present
    compgen -G "${ROOT_DIR}/web/src/*.js" >/dev/null && cp "${ROOT_DIR}/web/src/"*.js "${OUT_DIR}/"
    compgen -G "${ROOT_DIR}/web/shaders/*" >/dev/null && cp "${ROOT_DIR}/web/shaders/"* "${OUT_DIR}/"
    [[ -f "${ROOT_DIR}/web/styles.css" ]] && cp "${ROOT_DIR}/web/styles.css" "${OUT_DIR}/"

    SIZE="$(wc -c < "${OUT_DIR}/osv_core.wasm")"
    echo "[build-wasm] Built ${OUT_DIR}/osv_core.wasm (${SIZE} bytes)"
elif command -v em++ >/dev/null 2>&1; then
    echo "[build-wasm] Compiling C++23 -> wasm32 with em++"
    SRC_FULL=()
    for src in "${SOURCES[@]}"; do
        SRC_FULL+=("${ROOT_DIR}/${src}")
    done
    em++ -std=c++23 -O3 -fno-exceptions -fno-rtti -msimd128 \
        -DOSV_WASM_FREESTANDING=1 \
        -I"${ROOT_DIR}/cpp/include" \
        -sSTANDALONE_WASM=1 \
        -sALLOW_MEMORY_GROWTH=1 \
        -sINITIAL_MEMORY=8388608 \
        -Wl,--no-entry -Wl,--export-dynamic \
        "${SRC_FULL[@]}" \
        -o "${OUT_DIR}/osv_core.wasm"
    cp "${ROOT_DIR}/web/src/"*.js "${OUT_DIR}/"
    cp "${ROOT_DIR}/web/shaders/"* "${OUT_DIR}/"
    cp "${ROOT_DIR}/web/styles.css" "${OUT_DIR}/"
else
    echo "Error: Neither clang++ + wasm-ld nor em++ found in PATH." >&2
    exit 1
fi
