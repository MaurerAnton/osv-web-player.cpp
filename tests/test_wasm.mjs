// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// End-to-end Node.js test exercising the compiled freestanding C++23 dist/osv_core.wasm
// binary directly against a real dual-track 10-bit HEVC .OSV file.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const wasmPath = path.join(rootDir, 'dist', 'osv_core.wasm');
const sampleOsvPath = path.join(rootDir, 'web', 'demo', 'sample_osmo360ii_10bit.osv');

const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;

function readCString(ptr) {
    if (!ptr) return '';
    const mem = new Uint8Array(ex.memory.buffer);
    let end = ptr;
    while (mem[end] !== 0) end++;
    return new TextDecoder().decode(mem.subarray(ptr, end));
}

// 1. Check ABI version & allocator roundtrip
assert.equal(ex.osv_abi_version(), 0x00010000, 'ABI version mismatch');
const tmpPtr = ex.osv_wasm_alloc(1024);
assert.ok(tmpPtr > 0, 'WASM allocator failed');
ex.osv_wasm_free(tmpPtr);
console.log(`[PASS] osv_core.wasm loaded (${wasmBytes.length} bytes), ABI v1.0.0`);

// 2. Test streaming Range-request initialization against real 10-bit HEVC .OSV
const osvBuf = fs.readFileSync(sampleOsvPath);
const engine = ex.osv_engine_create(osvBuf.length);
assert.ok(engine > 0, 'Failed to create C++ PlayerEngine in WASM');

const reqScratch = ex.osv_wasm_alloc(16);
let initRequests = 0;
let initBytesRead = 0;
while (ex.osv_engine_next_init_request(engine, reqScratch, reqScratch + 8)) {
    const dv = new DataView(ex.memory.buffer, reqScratch, 16);
    const offset = dv.getFloat64(0, true);
    const length = dv.getFloat64(8, true);
    const slice = osvBuf.subarray(offset, offset + length);
    const bufPtr = ex.osv_wasm_alloc(slice.length);
    new Uint8Array(ex.memory.buffer, bufPtr, slice.length).set(slice);
    const ok = ex.osv_engine_feed_init_chunk(engine, offset, bufPtr, slice.length);
    ex.osv_wasm_free(bufPtr);
    assert.equal(ok, 1, `feed_init_chunk failed: ${readCString(ex.osv_engine_error(engine))}`);
    initRequests++;
    initBytesRead += slice.length;
    assert.ok(initRequests < 16, 'Too many init range requests');
}
ex.osv_wasm_free(reqScratch);

assert.equal(ex.osv_engine_phase(engine), 4, 'Engine did not reach Ready phase');
console.log(`[PASS] Streaming Range init completed in ${initRequests} requests (${(initBytesRead / 1024).toFixed(1)} KiB / ${(osvBuf.length / 1024).toFixed(1)} KiB total)`);

// 3. Read ClipInfo & RFC 6381 codec strings from WASM memory
const infoPtr = ex.osv_wasm_alloc(80);
assert.equal(ex.osv_engine_get_clip_info(engine, infoPtr), 1);
const iv = new DataView(ex.memory.buffer, infoPtr, 80);
const info = {
    video_width: iv.getUint32(0, true),
    video_height: iv.getUint32(4, true),
    bit_depth: iv.getUint32(8, true),
    total_video_samples: iv.getUint32(12, true),
    total_audio_samples: iv.getUint32(16, true),
    total_djmd_samples: iv.getUint32(20, true),
    audio_channels: iv.getUint32(24, true),
    audio_sample_rate: iv.getUint32(28, true),
    dropped_frames: iv.getUint32(32, true),
    layout: iv.getUint32(36, true),
    schema: iv.getUint32(40, true),
    color_mode: iv.getInt32(44, true),
    extri_lens_mode: iv.getInt32(48, true),
    calibration_slot: iv.getUint32(52, true),
    has_calibration: iv.getUint32(56, true),
    has_camd: iv.getUint32(60, true),
    duration_us: iv.getFloat64(64, true),
    nominal_fps: iv.getFloat64(72, true),
};
ex.osv_wasm_free(infoPtr);

const productName = readCString(ex.osv_engine_get_string(engine, 0));
const video0Codec = readCString(ex.osv_engine_get_string(engine, 3));
const video1Codec = readCString(ex.osv_engine_get_string(engine, 4));
const audioCodec = readCString(ex.osv_engine_get_string(engine, 5));

assert.equal(info.layout, 1, 'Expected DualTrackOsv layout');
assert.equal(info.schema, 2, 'Expected Osmo360II schema');
assert.equal(info.bit_depth, 10, 'Expected 10-bit depth');
assert.equal(info.color_mode, 19, 'Expected D-Log M (19)');
assert.equal(info.has_calibration, 1, 'Expected embedded calibration');
assert.equal(info.has_camd, 1, 'Expected camd box');
assert.equal(productName, 'Osmo 360 II');
assert.ok(video0Codec.startsWith('hvc1.2.'), `Expected HEVC Main 10 codec string, got ${video0Codec}`);
assert.equal(video0Codec, video1Codec);
assert.equal(audioCodec, 'mp4a.40.2');
assert.ok(ex.osv_engine_get_codec_config_len(engine, 0) >= 23, 'Expected valid hvcC description');
console.log(`[PASS] ClipInfo verified: ${productName}, ${info.video_width}x${info.video_height} ${info.bit_depth}-bit @ ${info.nominal_fps.toFixed(1)}fps, ${video0Codec} + ${audioCodec}`);

// 4. Test GOP Range planning, HEVC IRAP verification, DJMD IMU ingestion & fMP4 remuxing
const planPtr = ex.osv_wasm_alloc(24);
assert.equal(ex.osv_engine_plan_gop_range(engine, 0, 30, planPtr), 1);
const pv = new DataView(ex.memory.buffer, planPtr, 24);
const gopOff = pv.getFloat64(0, true);
const gopLen = pv.getFloat64(8, true);
ex.osv_wasm_free(planPtr);
assert.ok(gopLen > 0 && gopOff + gopLen <= osvBuf.length);

// Copy GOP bytes into WASM memory, inspect IRAP on sample 0, ingest DJMD frames, build fMP4
const gopPtr = ex.osv_wasm_alloc(gopLen);
new Uint8Array(ex.memory.buffer, gopPtr, gopLen).set(osvBuf.subarray(gopOff, gopOff + gopLen));

const sdPtr = ex.osv_wasm_alloc(32);
assert.equal(ex.osv_engine_get_sample(engine, 0, 0, sdPtr), 1);
const sdv = new DataView(ex.memory.buffer, sdPtr, 32);
const s0Off = sdv.getFloat64(0, true);
const s0Size = sdv.getUint32(8, true);
assert.equal(ex.osv_engine_is_hevc_irap(engine, 0, gopPtr + (s0Off - gopOff), s0Size), 1, 'Frame 0 must be HEVC IRAP');

// Ingest 30 djmd samples
for (let i = 0; i < 30; i++) {
    assert.equal(ex.osv_engine_get_sample(engine, 3, i, sdPtr), 1);
    const dOff = new DataView(ex.memory.buffer, sdPtr, 32).getFloat64(0, true);
    const dSize = new DataView(ex.memory.buffer, sdPtr, 32).getUint32(8, true);
    assert.equal(ex.osv_engine_ingest_djmd(engine, i, gopPtr + (dOff - gopOff), dSize), 1);
}
ex.osv_wasm_free(sdPtr);

// Test C++ fMP4 init + media remuxer inside WASM
const lenOutPtr = ex.osv_wasm_alloc(4);
const fmp4InitPtr = ex.osv_engine_build_fmp4_init(engine, 0, lenOutPtr);
const fmp4InitLen = new DataView(ex.memory.buffer, lenOutPtr, 4).getUint32(0, true);
assert.ok(fmp4InitPtr > 0 && fmp4InitLen > 120);
const fmp4MediaPtr = ex.osv_engine_build_fmp4_media(engine, 0, 1, 0, 30, gopOff, gopPtr, gopLen, lenOutPtr);
const fmp4MediaLen = new DataView(ex.memory.buffer, lenOutPtr, 4).getUint32(0, true);
assert.ok(fmp4MediaPtr > 0 && fmp4MediaLen > 200);
ex.osv_wasm_free(lenOutPtr);
ex.osv_wasm_free(gopPtr);
console.log(`[PASS] GOP plan, HEVC IRAP check, 30x 1kHz DJMD IMU ingest, fMP4 init(${fmp4InitLen}B)+media(${fmp4MediaLen}B)`);

// 5. Verify GPU Uniform packing (400 bytes / 100 floats) & interactive camera/stabilizer
ex.osv_engine_set_stab_mode(engine, 1); // HorizonLock
ex.osv_engine_pointer_drag(engine, 120.0, -40.0, 1920.0, 1080.0);
const uPtr = ex.osv_engine_update_uniforms(engine, 0.016, 500000.0, 1920, 1080);
assert.ok(uPtr > 0);
const uniforms = new Float32Array(ex.memory.buffer, uPtr, 100);
assert.equal(uniforms[0], 1920);
assert.equal(uniforms[1], 1080);
assert.ok(uniforms[2] > 100, 'Expected valid eye-offset focal_px');
assert.equal(uniforms[5], 1, 'Expected DualTrackOsv layout in uniforms');
assert.equal(uniforms[6], 1, 'Expected D-Log M input mode in uniforms');

const camPtr = ex.osv_wasm_alloc(40);
assert.equal(ex.osv_engine_get_camera_info(engine, camPtr), 1);
const cv = new DataView(ex.memory.buffer, camPtr, 40);
const imuSamples = cv.getUint32(24, true);
assert.equal(imuSamples, 30 * 16, 'Expected 480 IMU quaternion samples from 30 frames');
ex.osv_wasm_free(camPtr);

ex.osv_engine_destroy(engine);
console.log(`[PASS] GPU Uniform block (400B) & 480 IMU quaternions verified. ALL WASM TESTS PASSED!`);
