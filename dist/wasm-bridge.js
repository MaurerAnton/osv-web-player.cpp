// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Zero-dependency JavaScript bridge to the freestanding C++23 osv_core.wasm module.

const textDecoder = new TextDecoder();

export const OsvPhase = Object.freeze({
    NEED_PROBE: 0,
    NEED_MOOV: 1,
    NEED_CAMD: 2,
    NEED_DJMD0: 3,
    READY: 4,
    ERROR: 5,
});

export const OsvLayout = Object.freeze({
    UNKNOWN: 0,
    DUAL_TRACK_OSV: 1,
    SIDE_BY_SIDE_LRF: 2,
    SINGLE_EQUIRECT: 3,
});

export const OsvPreset = Object.freeze({
    RECTILINEAR: 0,
    WIDE: 1,
    ULTRA_WIDE: 2,
    CRYSTAL_BALL: 3,
    TINY_PLANET: 4,
    EQUIRECT: 5,
    DUAL_RAW: 6,
});

export const OsvStabMode = Object.freeze({
    OFF: 0,
    HORIZON_LOCK: 1,
    FULL_LOCK: 2,
    SMOOTH_FOLLOW: 3,
    FOLLOW_TRAVEL: 4,
});

export const OsvColorOutput = Object.freeze({
    REC709_FILMIC: 0,
    REC709_STD: 1,
    HDR_EXTENDED: 2,
    PASSTHROUGH: 3,
});

let cachedModulePromise = null;

/**
 * Compile and cache the osv_core.wasm WebAssembly.Module once per page.
 * @param {string} wasmUrl
 */
export async function loadOsvWasmModule(wasmUrl) {
    if (!cachedModulePromise) {
        cachedModulePromise = (async () => {
            const resp = await fetch(wasmUrl);
            if (!resp.ok) {
                throw new Error(`Failed to fetch ${wasmUrl}: HTTP ${resp.status}`);
            }
            if (WebAssembly.compileStreaming) {
                try {
                    return await WebAssembly.compileStreaming(resp.clone());
                } catch {
                    // Fallback when server sends non-application/wasm MIME type
                }
            }
            const bytes = await resp.arrayBuffer();
            return WebAssembly.compile(bytes);
        })();
    }
    return cachedModulePromise;
}

export class OsvWasmEngine {
    /**
     * @param {WebAssembly.Instance} instance
     * @param {number} totalFileSize
     */
    constructor(instance, totalFileSize) {
        this.ex = instance.exports;
        this.memory = this.ex.memory;
        if (this.ex.osv_abi_version() !== 0x00010000) {
            throw new Error(`Unsupported osv_core.wasm ABI version: 0x${this.ex.osv_abi_version().toString(16)}`);
        }
        this.handle = this.ex.osv_engine_create(totalFileSize);
        if (!this.handle) {
            throw new Error('Failed to allocate C++ PlayerEngine inside WASM linear memory');
        }
        // Small persistent scratch buffers for struct readbacks (freed on destroy)
        this._scratch = this.ex.osv_wasm_alloc(128);
        this._foePtr = 0;
        this._foeCap = 0;
    }

    static async create(wasmUrl, totalFileSize) {
        const mod = await loadOsvWasmModule(wasmUrl);
        const inst = await WebAssembly.instantiate(mod, {});
        return new OsvWasmEngine(inst, totalFileSize);
    }

    destroy() {
        if (this._foePtr) {
            this.ex.osv_wasm_free(this._foePtr);
            this._foePtr = 0;
            this._foeCap = 0;
        }
        if (this._scratch) {
            this.ex.osv_wasm_free(this._scratch);
            this._scratch = 0;
        }
        if (this.handle) {
            this.ex.osv_engine_destroy(this.handle);
            this.handle = 0;
        }
    }

    _readCString(ptr) {
        if (!ptr) return '';
        const mem = new Uint8Array(this.memory.buffer);
        let end = ptr;
        while (end < mem.length && mem[end] !== 0) end++;
        return textDecoder.decode(mem.subarray(ptr, end));
    }

    phase() {
        return this.ex.osv_engine_phase(this.handle);
    }

    errorMessage() {
        return this._readCString(this.ex.osv_engine_error(this.handle));
    }

    nextInitRequest() {
        const ok = this.ex.osv_engine_next_init_request(this.handle, this._scratch, this._scratch + 8);
        if (!ok) return null;
        const dv = new DataView(this.memory.buffer, this._scratch, 16);
        return {
            offset: dv.getFloat64(0, true),
            length: dv.getFloat64(8, true),
        };
    }

    /**
     * @param {number} fileOffset
     * @param {Uint8Array} bytes
     */
    feedInitChunk(fileOffset, bytes) {
        const ptr = this.ex.osv_wasm_alloc(bytes.byteLength);
        if (!ptr) throw new Error('WASM OOM in feedInitChunk');
        try {
            new Uint8Array(this.memory.buffer, ptr, bytes.byteLength).set(bytes);
            return this.ex.osv_engine_feed_init_chunk(this.handle, fileOffset, ptr, bytes.byteLength) === 1;
        } finally {
            this.ex.osv_wasm_free(ptr);
        }
    }

    getClipInfo() {
        const ok = this.ex.osv_engine_get_clip_info(this.handle, this._scratch);
        if (!ok) return null;
        const dv = new DataView(this.memory.buffer, this._scratch, 80);
        return {
            videoWidth: dv.getUint32(0, true),
            videoHeight: dv.getUint32(4, true),
            bitDepth: dv.getUint32(8, true),
            totalVideoSamples: dv.getUint32(12, true),
            totalAudioSamples: dv.getUint32(16, true),
            totalDjmdSamples: dv.getUint32(20, true),
            audioChannels: dv.getUint32(24, true),
            audioSampleRate: dv.getUint32(28, true),
            droppedFrames: dv.getUint32(32, true),
            layout: dv.getUint32(36, true),
            schema: dv.getUint32(40, true),
            colorMode: dv.getInt32(44, true),
            extriLensMode: dv.getInt32(48, true),
            calibrationSlot: dv.getUint32(52, true),
            hasCalibration: dv.getUint32(56, true) !== 0,
            hasCamd: dv.getUint32(60, true) !== 0,
            durationUs: dv.getFloat64(64, true),
            nominalFps: dv.getFloat64(72, true),
            productName: this._readCString(this.ex.osv_engine_get_string(this.handle, 0)),
            firmwareVersion: this._readCString(this.ex.osv_engine_get_string(this.handle, 1)),
            protoFileName: this._readCString(this.ex.osv_engine_get_string(this.handle, 2)),
            video0Codec: this._readCString(this.ex.osv_engine_get_string(this.handle, 3)),
            video1Codec: this._readCString(this.ex.osv_engine_get_string(this.handle, 4)),
            audioCodec: this._readCString(this.ex.osv_engine_get_string(this.handle, 5)),
        };
    }

    /** @param {number} trackSlot 0=video0, 1=video1, 2=audio, 3=djmd */
    getCodecConfig(trackSlot) {
        const len = this.ex.osv_engine_get_codec_config_len(this.handle, trackSlot);
        if (!len) return null;
        const ptr = this.ex.osv_engine_get_codec_config_ptr(this.handle, trackSlot);
        return new Uint8Array(this.memory.buffer, ptr, len).slice();
    }

    sampleCount(trackSlot) {
        return this.ex.osv_engine_sample_count(this.handle, trackSlot);
    }

    getSample(trackSlot, index) {
        if (!this.ex.osv_engine_get_sample(this.handle, trackSlot, index, this._scratch)) {
            return null;
        }
        const dv = new DataView(this.memory.buffer, this._scratch, 32);
        return {
            offset: dv.getFloat64(0, true),
            size: dv.getUint32(8, true),
            isSync: dv.getUint32(12, true) !== 0,
            ptsUs: dv.getFloat64(16, true),
            durUs: dv.getFloat64(24, true),
        };
    }

    findSampleAtUs(trackSlot, ptsUs) {
        return this.ex.osv_engine_find_sample_at_us(this.handle, trackSlot, ptsUs);
    }

    findSyncBefore(trackSlot, targetIdx) {
        return this.ex.osv_engine_find_sync_before(this.handle, trackSlot, targetIdx);
    }

    isHevcIrap(trackSlot, sampleBytes) {
        const ptr = this.ex.osv_wasm_alloc(sampleBytes.byteLength);
        if (!ptr) return false;
        try {
            new Uint8Array(this.memory.buffer, ptr, sampleBytes.byteLength).set(sampleBytes);
            return this.ex.osv_engine_is_hevc_irap(this.handle, trackSlot, ptr, sampleBytes.byteLength) === 1;
        } finally {
            this.ex.osv_wasm_free(ptr);
        }
    }

    planGopRange(startVideoSample, count) {
        if (!this.ex.osv_engine_plan_gop_range(this.handle, startVideoSample, count, this._scratch)) {
            return null;
        }
        const dv = new DataView(this.memory.buffer, this._scratch, 24);
        return {
            offset: dv.getFloat64(0, true),
            length: dv.getFloat64(8, true),
            audioStart: dv.getUint32(16, true),
            audioCount: dv.getUint32(20, true),
        };
    }

    ingestDjmd(sampleIdx, bytes) {
        const ptr = this.ex.osv_wasm_alloc(bytes.byteLength);
        if (!ptr) return false;
        try {
            new Uint8Array(this.memory.buffer, ptr, bytes.byteLength).set(bytes);
            return this.ex.osv_engine_ingest_djmd(this.handle, sampleIdx, ptr, bytes.byteLength) === 1;
        } finally {
            this.ex.osv_wasm_free(ptr);
        }
    }

    buildFmp4Init(trackSlot) {
        const ptr = this.ex.osv_engine_build_fmp4_init(this.handle, trackSlot, this._scratch);
        const len = new DataView(this.memory.buffer, this._scratch, 4).getUint32(0, true);
        if (!ptr || !len) return null;
        return new Uint8Array(this.memory.buffer, ptr, len).slice();
    }

    buildFmp4Media(trackSlot, seqNum, startSample, count, srcFileOffset, srcBytes) {
        const srcPtr = this.ex.osv_wasm_alloc(srcBytes.byteLength);
        if (!srcPtr) return null;
        try {
            new Uint8Array(this.memory.buffer, srcPtr, srcBytes.byteLength).set(srcBytes);
            const outPtr = this.ex.osv_engine_build_fmp4_media(
                this.handle, trackSlot, seqNum, startSample, count,
                srcFileOffset, srcPtr, srcBytes.byteLength, this._scratch
            );
            const len = new DataView(this.memory.buffer, this._scratch, 4).getUint32(0, true);
            if (!outPtr || !len) return null;
            return new Uint8Array(this.memory.buffer, outPtr, len).slice();
        } finally {
            this.ex.osv_wasm_free(srcPtr);
        }
    }

    // Interactive camera & optics controls (delegated directly to C++ WASM)
    pointerDrag(dx, dy, vpW, vpH) { this.ex.osv_engine_pointer_drag(this.handle, dx, dy, vpW, vpH); }
    pointerUp() { this.ex.osv_engine_pointer_up(this.handle); }
    zoomDelta(deltaDeg) { this.ex.osv_engine_zoom_delta(this.handle, deltaDeg); }
    setKeyVelocity(yawS, pitchS, rollS, fovS) { this.ex.osv_engine_key_velocity(this.handle, yawS, pitchS, rollS, fovS); }
    applyPreset(presetId, immediate = false) { this.ex.osv_engine_apply_preset(this.handle, presetId, immediate ? 1 : 0); }
    setCameraAngles(yaw, pitch, roll) { this.ex.osv_engine_set_camera_angles(this.handle, yaw, pitch, roll); }
    setHfov(deg) { this.ex.osv_engine_set_hfov(this.handle, deg); }
    setEyeOffset(d) { this.ex.osv_engine_set_eye_offset(this.handle, d); }
    setProjection(mode) { this.ex.osv_engine_set_projection(this.handle, mode); }

    setStabMode(mode) { this.ex.osv_engine_set_stab_mode(this.handle, mode); }
    setCalibrationSlot(slot) { this.ex.osv_engine_set_calibration_slot(this.handle, slot); }
    setLensProtector(mode) { this.ex.osv_engine_set_lens_protector(this.handle, mode); }
    setColorInput(mode) { this.ex.osv_engine_set_color_input(this.handle, mode); }
    setColorOutput(mode) { this.ex.osv_engine_set_color_output(this.handle, mode); }
    setExposureEv(ev) { this.ex.osv_engine_set_exposure_ev(this.handle, ev); }
    setSaturation(sat) { this.ex.osv_engine_set_saturation(this.handle, sat); }
    setSeamFeather(deg) { this.ex.osv_engine_set_seam_feather(this.handle, deg); }
    setSeamBias(deg) { this.ex.osv_engine_set_seam_bias(this.handle, deg); }
    setDebugFlags(seamOverlay, gridOverlay) {
        this.ex.osv_engine_set_debug_flags(this.handle, seamOverlay ? 1 : 0, gridOverlay ? 1 : 0);
    }

    /**
     * Step C++ physics/IMU stabilizer and return zero-copy Float32Array(100) view of GPU uniforms.
     */
    updateUniforms(dtSec, videoTimeUs, vpW, vpH) {
        const ptr = this.ex.osv_engine_update_uniforms(this.handle, dtSec, videoTimeUs, vpW, vpH);
        return new Float32Array(this.memory.buffer, ptr, 100);
    }

    onSeek(targetUs) {
        if (this.ex.osv_engine_on_seek) {
            this.ex.osv_engine_on_seek(this.handle, targetUs);
        }
    }

    /**
     * Return zero-copy Float32Array(100) uniform block for IMU-derotated 360° FOE horizon capture.
     */
    getFoeUniforms(videoTimeUs, stripW = 256, stripH = 128) {
        if (!this.ex.osv_engine_get_foe_uniforms) return null;
        const ptr = this.ex.osv_engine_get_foe_uniforms(this.handle, videoTimeUs, stripW, stripH);
        return ptr ? new Float32Array(this.memory.buffer, ptr, 100) : null;
    }

    /**
     * Feed a world-aligned grayscale horizon strip (w x h) into the C++ FOE travel-heading solver.
     */
    ingestFoeStrip(ptsUs, lumaBytes, w, h) {
        if (!this.ex.osv_engine_ingest_foe_strip || !lumaBytes) return false;
        const need = lumaBytes.byteLength;
        if (need > this._foeCap) {
            if (this._foePtr) this.ex.osv_wasm_free(this._foePtr);
            this._foePtr = this.ex.osv_wasm_alloc(need);
            this._foeCap = this._foePtr ? need : 0;
        }
        if (!this._foePtr) return false;
        new Uint8Array(this.memory.buffer, this._foePtr, need).set(lumaBytes);
        return this.ex.osv_engine_ingest_foe_strip(this.handle, ptsUs, this._foePtr, w, h) === 1;
    }

    getTravelInfo() {
        if (!this.ex.osv_engine_get_travel_info) {
            return { locked: false, headingDeg: 0, confidence: 0, flowAmp: 0 };
        }
        const locked = this.ex.osv_engine_get_travel_info(
            this.handle, this._scratch, this._scratch + 4, this._scratch + 8
        ) === 1;
        const dv = new DataView(this.memory.buffer, this._scratch, 12);
        return {
            locked,
            headingDeg: dv.getFloat32(0, true),
            confidence: dv.getFloat32(4, true),
            flowAmp: dv.getFloat32(8, true),
        };
    }

    getCameraInfo() {
        if (!this.ex.osv_engine_get_camera_info(this.handle, this._scratch)) return null;
        const dv = new DataView(this.memory.buffer, this._scratch, 36);
        return {
            yawDeg: dv.getFloat32(0, true),
            pitchDeg: dv.getFloat32(4, true),
            rollDeg: dv.getFloat32(8, true),
            hfovDeg: dv.getFloat32(12, true),
            eyeOffset: dv.getFloat32(16, true),
            projection: dv.getUint32(20, true),
            imuSamples: dv.getUint32(24, true),
            iso: dv.getFloat32(28, true),
            wbKelvin: dv.getUint32(32, true),
        };
    }
}
