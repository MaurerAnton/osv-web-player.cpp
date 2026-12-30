#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Generates a genuine 10-bit HEVC Main 10 dual-fisheye DJI Osmo 360 II .OSV
# demo clip (with full djmd 1 kHz IMU + Kannala-Brandt calibration + D-Log M + camd).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GEN_BIN="${ROOT_DIR}/build-native/osv_gen_sample"
OUT_OSV="${1:-${ROOT_DIR}/web/demo/sample_osmo360ii_10bit.osv}"
SIZE="${OSV_DEMO_SIZE:-1024}"
FRAMES="${OSV_DEMO_FRAMES:-120}"
FPS="${OSV_DEMO_FPS:-30}"
DLOGM="${OSV_DEMO_DLOGM:-1}"

if [[ ! -x "${GEN_BIN}" ]]; then
    echo "Error: build native tools first (cmake -B build-native -G Ninja && cmake --build build-native)" >&2
    exit 1
fi

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "[demo-osv] 1/4 Rendering ${FRAMES} dual-fisheye 10-bit frames (${SIZE}x${SIZE} @ ${FPS} fps, D-Log M=${DLOGM})..."
"${GEN_BIN}" --render-raw "${WORK}/lens0.yuv" "${WORK}/lens1.yuv" \
    --size "${SIZE}" --frames "${FRAMES}" --fps "${FPS}" --dlogm "${DLOGM}"

echo "[demo-osv] 2/4 Encoding Track 1 (slave lens) & Track 2 (master lens) as HEVC Main 10 (hvc1)..."
ffmpeg -hide_banner -loglevel warning -y \
    -f rawvideo -pix_fmt yuv420p10le -s "${SIZE}x${SIZE}" -r "${FPS}" -i "${WORK}/lens0.yuv" \
    -c:v libx265 -profile:v main10 -pix_fmt yuv420p10le -tag:v hvc1 \
    -x265-params "keyint=${FPS}:min-keyint=${FPS}:bframes=0:crf=24:colorprim=bt709:transfer=bt709:colormatrix=bt709" \
    -preset fast "${WORK}/lens0.mp4"

ffmpeg -hide_banner -loglevel warning -y \
    -f rawvideo -pix_fmt yuv420p10le -s "${SIZE}x${SIZE}" -r "${FPS}" -i "${WORK}/lens1.yuv" \
    -c:v libx265 -profile:v main10 -pix_fmt yuv420p10le -tag:v hvc1 \
    -x265-params "keyint=${FPS}:min-keyint=${FPS}:bframes=0:crf=24:colorprim=bt709:transfer=bt709:colormatrix=bt709" \
    -preset fast "${WORK}/lens1.mp4"

echo "[demo-osv] 3/4 Synthesizing stereo 48 kHz AAC-LC ambient audio track..."
DUR="$(python3 -c "print(f'{${FRAMES}/${FPS}:.3f}')")"
ffmpeg -hide_banner -loglevel warning -y \
    -f lavfi -i "sine=frequency=220:sample_rate=48000:duration=${DUR}" \
    -f lavfi -i "sine=frequency=330:sample_rate=48000:duration=${DUR}" \
    -filter_complex "[0:a][1:a]amerge=inputs=2,volume=0.08,afade=t=in:d=0.4,afade=t=out:st=$(python3 -c "print(max(0.0, ${FRAMES}/${FPS}-0.5))"):d=0.4[a]" \
    -map "[a]" -c:a aac -b:a 128k "${WORK}/audio.mp4"

echo "[demo-osv] 4/4 Muxing authentic .OSV container (ftyp + free index + mdat + moov + djmd + camd)..."
mkdir -p "$(dirname "${OUT_OSV}")"
"${GEN_BIN}" --mux "${WORK}/lens0.mp4" "${WORK}/lens1.mp4" "${WORK}/audio.mp4" "${OUT_OSV}" \
    --fps "${FPS}" --dlogm "${DLOGM}"

echo "[demo-osv] Verifying generated .OSV with osv_probe:"
"${ROOT_DIR}/build-native/osv_probe" "${OUT_OSV}"
