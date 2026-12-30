// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Dual-backend GPU renderer with WebGPU device.lost / WebGL context-lost auto-recovery:
//   1. WebGPU (preferred): zero-copy importExternalTexture(VideoFrame) +
//      rgba16float Extended HDR canvas on HDR displays.
//   2. WebGL2 (universal fallback): zero-readback texImage2D(VideoFrame) +
//      full 32-bit float Kannala-Brandt stitching & D-Log M grading.

function isLinuxDesktop() {
    if (typeof navigator === 'undefined') return false;
    const ua = navigator.userAgent || '';
    return /Linux/i.test(ua) && !/Android/i.test(ua);
}

export class OsvGpuRenderer {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {string} shaderBaseUrl
     * @param {{ onContextLost?: () => void, onContextRestored?: () => void }} [callbacks]
     */
    constructor(canvas, shaderBaseUrl, callbacks = {}) {
        this.canvas = canvas;
        this.shaderBaseUrl = shaderBaseUrl.replace(/\/$/, '');
        this.cb = callbacks;
        this.backend = 'none'; // 'webgpu' | 'webgl2'
        this.backendPreference = 'auto'; // 'auto' | 'webgl2' | 'webgpu'
        this.hdrActive = false;
        this.colorSpace = 'srgb';
        this.backendLabel = 'Initializing...';
        this._preferHdr = true;
        this._disposed = false;
        this._recovering = false;
        this._webgpuLossCount = 0;

        // WebGPU state
        this.device = null;
        this.gpuCtx = null;
        this.pipeline = null;
        this.uniformBuf = null;
        this.sampler = null;
        this._wgslShaderModule = null;
        this._wgpuFoePipeline = null;
        this._wgpuFoeTex = null;
        this._wgpuFoeUniformBuf = null;
        this._wgpuFoeReadBuf = null;
        this._wgpuFoeBusy = false;

        // WebGL2 state
        this.gl = null;
        this.glProg = null;
        this.glVao = null;
        this.glTex0 = null;
        this.glTex1 = null;
        this._glTex0W = 0;
        this._glTex0H = 0;
        this._glTex1W = 0;
        this._glTex1H = 0;
        this.uParamsLoc = null;
        this.uTex0Loc = null;
        this.uTex1Loc = null;
        this._lastUploaded0 = null;
        this._lastUploaded1 = null;
        this._lastWasDual = false;
        this._bothLensesUploaded = false;
        this._hasValidGlFrame = false;
        this._glListenersBound = false;
        // Exact PTS (us) of the video frame currently uploaded into GPU textures.
        // Phase-locking IMU stabilization to displayedPtsUs eliminates async-bitmap lag
        // and 30/60 Hz sawtooth jitter completely!
        this.displayedPtsUs = -1;
        // Lazy-allocated async 256x128 FBO + PBO horizon strip readback for Follow Travel (FOE)
        this._foeFbo = null;
        this._foeTex = null;
        this._foePbo = null;
        this._foePboSync = null;
        this._foePboPtsUs = -1;
        this._foeLastSubmittedPtsUs = -1;
        this._foeLastSubmitMs = 0;
        this._foeRgba = null;
        this._foeLuma = null;
        this._foeEpoch = 0;
        // Non-blocking double-buffered GPU sync ring: VideoFrames are NEVER closed
        // until gl.getSyncParameter(sync, gl.SYNC_STATUS) === gl.SIGNALED (eliminates
        // DMA-BUF overwrite artifacts AND 1-slot sync-stall framerate halving!).
        /** @type {Array<{ sync: WebGLSync, frames: any[], submittedMs: number }>} */
        this._retiringBatches = [];
        this._pendingUploadSync = null;
        this.avgGpuSyncMs = 0;
        this.avgBitmapMs = 0;
        this.lastVisibleLenses = { v0: true, v1: true };
        // On Linux desktop Chromium (Intel Iris Xe / Mesa iris + VA-API iHD):
        // - Direct WebGL2 texImage2D(3840x3840 P010 VideoFrame) crashes/hangs the GPU process.
        // - Synchronous OffscreenCanvas 2D drawImage(VideoFrame) corrupts Skia's glyph atlas,
        //   produces green Y=0 first frames, and blocks the main thread on CPU throttling.
        // Default Linux desktop to fully asynchronous createImageBitmap(VideoFrame, resize)
        // -> persistent gl.texSubImage2D + immediate bitmap/frame close: ZERO main-thread stall,
        // ZERO Canvas2D/Skia interference, ZERO GEM BO reallocation, and 60fps 360 camera!
        const linux = isLinuxDesktop();
        this.uploadMode = linux && typeof createImageBitmap === 'function' ? 'bitmap' : 'direct'; // 'bitmap' | 'direct'
        this._autoBlitRes = true;
        this.blitRes = 1536;
        this._bmpEpoch = 0;
        this._bmpBusy0 = false;
        this._bmpBusy1 = false;
        this._bmpReady0 = null;
        this._bmpReady1 = null;
        this._glLossCount = 0;
        // Adaptive GPU video upload cadence: 60fps camera rendering always runs at full
        // display refresh, while video upload cadence starts at rock-solid 30fps on Linux
        // desktop (user can override to 60fps anytime via Video Rate or ?vfps=60).
        this.videoFpsMode = 'auto'; // 'auto' | '60' | '30'
        this._sourceIsHighRes = true;
        this.effectiveVideoFps = linux ? 30 : 60;
        this._adaptiveLastChangeMs = 0;
        this._fastFramesStreakMs = 0;
        this._slowFramesStreakMs = 0;
        this._lastAdaptCheckMs = 0;
        this._lastUploadMs = 0;
        this.uploadedVideoFrames = 0;
    }

    setUploadMode(mode) {
        const canBmp = typeof createImageBitmap === 'function';
        if (mode === 'auto') {
            this.uploadMode = ((this._glLossCount >= 1 || isLinuxDesktop()) && canBmp) ? 'bitmap' : 'direct';
            this._autoBlitRes = true;
            this.blitRes = 1536;
        } else if ((mode === 'blit1280' || mode === 'bitmap1280') && canBmp) {
            this.uploadMode = 'bitmap';
            this._autoBlitRes = false;
            this.blitRes = 1280;
        } else if ((mode === 'blit' || mode === 'bitmap') && canBmp) {
            this.uploadMode = 'bitmap';
            this._autoBlitRes = false;
            this.blitRes = 1536;
        } else {
            this.uploadMode = 'direct';
            this._autoBlitRes = false;
        }
        this.resetAsyncBitmaps();
        // Reset persistent GL texture dimensions so next upload allocates the new size cleanly
        this._glTex0W = 0;
        this._glTex0H = 0;
        this._glTex1W = 0;
        this._glTex1H = 0;
        if (this.backend === 'webgl2') {
            this.backendLabel = this.uploadMode === 'bitmap'
                ? `WebGL2 Async ${this.blitRes}px`
                : 'WebGL2 Float32';
        }
    }

    resetAsyncBitmaps() {
        this._bmpEpoch++;
        this._bmpBusy0 = false;
        this._bmpBusy1 = false;
        if (this._bmpReady0) { try { (this._bmpReady0.bmp || this._bmpReady0).close(); } catch {} this._bmpReady0 = null; }
        if (this._bmpReady1) { try { (this._bmpReady1.bmp || this._bmpReady1).close(); } catch {} this._bmpReady1 = null; }
        this._foeLastSubmittedPtsUs = -1;
        this._foeLastSubmitMs = 0;
    }

    resetDisplayedPts() {
        this.displayedPtsUs = -1;
        this._foeLastSubmittedPtsUs = -1;
        this._foeLastSubmitMs = 0;
    }

    /**
     * Inform the renderer whether the active clip is high-res 8K OSV (>= 3000px)
     * or lightweight LRF proxy (< 3000px) so LRF runs at full native 60fps in Auto mode.
     */
    setSourceProfile(isHighRes) {
        this._sourceIsHighRes = Boolean(isHighRes);
        if (this.videoFpsMode === 'auto') {
            this.effectiveVideoFps = (this._sourceIsHighRes && (this._glLossCount > 0 || this.uploadMode === 'bitmap' || isLinuxDesktop()))
                ? 30
                : 60;
        }
    }

    setVideoFpsMode(mode) {
        if (mode === '30' || mode === '60') {
            this.videoFpsMode = mode;
            this.effectiveVideoFps = Number(mode);
        } else {
            this.videoFpsMode = 'auto';
            this.effectiveVideoFps = (this._sourceIsHighRes && (this._glLossCount > 0 || this.uploadMode === 'bitmap' || isLinuxDesktop()))
                ? 30
                : 60;
        }
        this._fastFramesStreakMs = 0;
        this._slowFramesStreakMs = 0;
        this._adaptiveLastChangeMs = performance.now();
    }

    getDebugGpuState() {
        return {
            avgSyncMs: this.uploadMode === 'bitmap' ? this.avgBitmapMs : this.avgGpuSyncMs,
            pendingSyncs: this.uploadMode === 'bitmap'
                ? ((this._bmpBusy0 ? 1 : 0) + (this._bmpBusy1 ? 1 : 0))
                : this._retiringBatches.length,
            effectiveVideoFps: this.effectiveVideoFps,
            videoFpsMode: this.videoFpsMode,
        };
    }

    _pollRetiringBatches(nowMs) {
        const gl = this.gl;
        if (!gl || gl.isContextLost()) {
            this._flushRetiringFrames();
            return;
        }
        while (this._retiringBatches.length > 0) {
            const b = this._retiringBatches[0];
            let signaled = false;
            try {
                const status = gl.getSyncParameter(b.sync, gl.SYNC_STATUS);
                signaled = status === gl.SIGNALED;
            } catch {
                signaled = true;
            }
            const ageMs = nowMs - b.submittedMs;
            if (signaled || ageMs > 1500) {
                if (signaled) {
                    const lat = Math.max(0.5, ageMs);
                    this.avgGpuSyncMs = this.avgGpuSyncMs > 0
                        ? (this.avgGpuSyncMs * 0.8 + lat * 0.2)
                        : lat;
                }
                try { gl.deleteSync(b.sync); } catch {}
                for (const f of b.frames) { try { f?.close(); } catch {} }
                this._retiringBatches.shift();
            } else {
                break; // FIFO order
            }
        }
    }

    /**
     * Dynamically pace 3840x3840 WebGL2 texture uploads so battery-constrained iGPUs
     * hold a rock-solid 30fps video cadence (with 60fps 360 camera) while fast GPUs
     * automatically ramp up to full 60fps video uploads.
     */
    updateAdaptiveVideoFps(nowMs, rafFps, playing) {
        if (this.backend === 'webgl2') {
            this._pollRetiringBatches(nowMs);
        }
        if (this.backend !== 'webgl2' || this.videoFpsMode !== 'auto' || !playing) return;
        if (!this._sourceIsHighRes) {
            this.effectiveVideoFps = 60;
            return;
        }
        if (this._glLossCount > 0 || this.uploadMode === 'bitmap') {
            this.effectiveVideoFps = 30;
            return;
        }
        const dt = this._lastAdaptCheckMs > 0 ? Math.min(200, Math.max(1, nowMs - this._lastAdaptCheckMs)) : 16;
        this._lastAdaptCheckMs = nowMs;

        if (this.effectiveVideoFps >= 60) {
            const gpuHeavy = this.avgGpuSyncMs > 20 || (rafFps > 0 && rafFps < 44);
            if (gpuHeavy && (nowMs - this._adaptiveLastChangeMs) > 600) {
                this._slowFramesStreakMs += dt;
                if (this._slowFramesStreakMs >= 450) {
                    this.effectiveVideoFps = 30;
                    this._adaptiveLastChangeMs = nowMs;
                    this._slowFramesStreakMs = 0;
                    this._fastFramesStreakMs = 0;
                }
            } else {
                this._slowFramesStreakMs = Math.max(0, this._slowFramesStreakMs - dt);
            }
        } else {
            const cooldownOk = this._adaptiveLastChangeMs === 0 || (nowMs - this._adaptiveLastChangeMs) > 8000;
            if (cooldownOk && this.avgGpuSyncMs > 0 && this.avgGpuSyncMs <= 11 && rafFps >= 54) {
                this._fastFramesStreakMs += dt;
                if (this._fastFramesStreakMs >= 1800) {
                    this.effectiveVideoFps = 60;
                    this._adaptiveLastChangeMs = nowMs;
                    this._fastFramesStreakMs = 0;
                }
            } else {
                this._fastFramesStreakMs = 0;
            }
        }
    }

    /**
     * Returns true when the GPU upload pipeline has free capacity and pacing cadence
     * allows accepting the next decoded VideoFrame without stalling or dropping frames.
     */
    canUploadNow(playing) {
        if (this.backend !== 'webgl2') return true;
        if (!this.gl || this.gl.isContextLost()) return false;
        const nowMs = performance.now();
        if (this.uploadMode === 'bitmap') {
            // Never queue a second async createImageBitmap while one is already converting!
            if (this._bmpBusy0 || this._bmpBusy1) return false;
            if (!this._hasValidGlFrame) return true;
            if (playing) {
                const minGapMs = (this.effectiveVideoFps <= 30) ? 29 : 0;
                if (minGapMs > 0 && (nowMs - this._lastUploadMs) < minGapMs) {
                    return false;
                }
            }
            return true;
        }
        this._pollRetiringBatches(nowMs);
        if (!this._hasValidGlFrame) return true;
        // Double-buffered sync ring for Direct 8K mode
        if (this._retiringBatches.length >= 2) return false;
        if (playing) {
            // 29ms threshold aligns cleanly to every 2nd 60Hz VSync (33.3ms = locked 30.0 fps)
            const minGapMs = (this.effectiveVideoFps <= 30) ? 29 : 0;
            if (minGapMs > 0 && (nowMs - this._lastUploadMs) < minGapMs) {
                return false;
            }
        }
        return true;
    }

    /**
     * Convert a hardware VideoFrame to a resized ImageBitmap OFF the main thread,
     * preserving its exact presentation timestamp (ptsUs) so IMU stabilization stays
     * phase-locked to the exact video texture displayed on screen.
     * Takes sole ownership of `frame` (always closes it).
     */
    _submitAsyncBitmap(slot, frame, ptsUs = -1) {
        if (!frame) return;
        const ts = (Number.isFinite(ptsUs) && ptsUs >= 0)
            ? ptsUs
            : (Number.isFinite(frame.timestamp) ? frame.timestamp : -1);
        const isImgBmp = typeof ImageBitmap !== 'undefined' && frame instanceof ImageBitmap;
        if (isImgBmp) {
            // Already an ImageBitmap (e.g. from 1xHW Mux): hand straight to ready slot!
            if (slot === 0) {
                if (this._bmpReady0) { try { (this._bmpReady0.bmp || this._bmpReady0).close(); } catch {} }
                this._bmpReady0 = { bmp: frame, ptsUs: ts };
            } else {
                if (this._bmpReady1) { try { (this._bmpReady1.bmp || this._bmpReady1).close(); } catch {} }
                this._bmpReady1 = { bmp: frame, ptsUs: ts };
            }
            return;
        }
        if ((slot === 0 && this._bmpBusy0) || (slot === 1 && this._bmpBusy1)) {
            try { frame.close(); } catch {}
            return;
        }
        if (slot === 0) this._bmpBusy0 = true;
        else this._bmpBusy1 = true;

        const myEpoch = this._bmpEpoch;
        const res = this.blitRes || 1536;
        const fw = frame.displayWidth || frame.codedWidth || 0;
        const fh = frame.displayHeight || frame.codedHeight || 0;
        // Preserve native 1:1 resolution & exact 2:1 aspect ratio for lightweight .LRF proxies
        // (e.g. 1920x960 or 2048x1024) without unnecessary resampling or squashing into a square!
        let bmpOpts = undefined;
        if (fw > 2600 || fh > 1600) {
            const scale = res / Math.max(fw, fh, 1);
            const rw = Math.max(2, Math.round((fw * scale) / 2) * 2);
            const rh = Math.max(2, Math.round((fh * scale) / 2) * 2);
            bmpOpts = { resizeWidth: rw, resizeHeight: rh, resizeQuality: 'low' };
        }
        const t0 = performance.now();
        const prom = bmpOpts ? createImageBitmap(frame, bmpOpts) : createImageBitmap(frame);
        prom.then((bmp) => {
            if (this._disposed || myEpoch !== this._bmpEpoch) {
                try { bmp.close(); } catch {}
                return;
            }
            const dt = Math.max(0.5, performance.now() - t0);
            this.avgBitmapMs = this.avgBitmapMs > 0 ? (this.avgBitmapMs * 0.8 + dt * 0.2) : dt;
            // Automatically step down 1536px -> 1280px if the laptop throttles (e.g. 399 MHz battery)
            if (this._autoBlitRes && this.blitRes > 1280 && this.avgBitmapMs > 34) {
                this.blitRes = 1280;
                this._glTex0W = 0;
                this._glTex1W = 0;
                if (this.backend === 'webgl2') {
                    this.backendLabel = `WebGL2 Async ${this.blitRes}px`;
                }
            }
            if (slot === 0) {
                if (this._bmpReady0) { try { (this._bmpReady0.bmp || this._bmpReady0).close(); } catch {} }
                this._bmpReady0 = { bmp, ptsUs: ts };
            } else {
                if (this._bmpReady1) { try { (this._bmpReady1.bmp || this._bmpReady1).close(); } catch {} }
                this._bmpReady1 = { bmp, ptsUs: ts };
            }
        }).catch(() => {}).finally(() => {
            try { frame.close(); } catch {}
            if (slot === 0) this._bmpBusy0 = false;
            else this._bmpBusy1 = false;
        });
    }

    /**
     * Commit any completed off-main-thread ImageBitmaps into persistent WebGL2 textures
     * BEFORE computing C++ IMU uniforms so uniforms match the exact displayed video frame PTS!
     */
    commitReadyAsyncBitmaps(isDualClip = false) {
        if (this.backend !== 'webgl2' || this.uploadMode !== 'bitmap') return false;
        const gl = this.gl;
        if (!gl || gl.isContextLost() || this._recovering) return false;

        let gotReady0 = false;
        let gotReady1 = false;
        let uploadedFresh = false;
        let newPts0 = -1;
        let newPts1 = -1;

        if (this._bmpReady0) {
            const item0 = this._bmpReady0;
            this._bmpReady0 = null;
            const bmp0 = item0.bmp || item0;
            try {
                if (this._uploadGlBitmap(gl, gl.TEXTURE0, this.glTex0, bmp0, 0)) {
                    gotReady0 = true;
                    uploadedFresh = true;
                    if (Number.isFinite(item0.ptsUs) && item0.ptsUs >= 0) newPts0 = item0.ptsUs;
                }
            } catch {}
            try { bmp0.close(); } catch {}
        }
        if (this._bmpReady1) {
            const item1 = this._bmpReady1;
            this._bmpReady1 = null;
            const bmp1 = item1.bmp || item1;
            try {
                if (this._uploadGlBitmap(gl, gl.TEXTURE1, this.glTex1, bmp1, 1)) {
                    gotReady1 = true;
                    uploadedFresh = true;
                    if (Number.isFinite(item1.ptsUs) && item1.ptsUs >= 0) newPts1 = item1.ptsUs;
                }
            } catch {}
            try { bmp1.close(); } catch {}
        }
        if (uploadedFresh) {
            this._lastUploadMs = performance.now();
            this.uploadedVideoFrames++;
            this._lastWasDual = Boolean(isDualClip);
            this._hasValidGlFrame = true;
            if (newPts0 >= 0) this.displayedPtsUs = newPts0;
            else if (newPts1 >= 0) this.displayedPtsUs = newPts1;
            if (!isDualClip || (gotReady0 && gotReady1) || (this._glTex0W > 1 && this._glTex1W > 1)) {
                this._bothLensesUploaded = true;
            }
        }
        return uploadedFresh;
    }

    /**
     * Predict the exact video frame PTS that will be visible on screen on this rAF tick
     * so C++ IMU stabilization is phase-locked with 0 ms offset and zero 30/60 Hz sawtooth.
     */
    resolveStabPtsUs(frame0, frame1, pts0, pts1, fallbackTimeUs, opts = null) {
        const isVideoEl = (f) => typeof HTMLVideoElement !== 'undefined' && f instanceof HTMLVideoElement;
        if (isVideoEl(frame0)) return fallbackTimeUs;

        if (this.backend === 'webgpu') {
            const ok0 = this._isValidFrame(frame0);
            const ok1 = frame1 ? this._isValidFrame(frame1) : false;
            if (ok0 && (!opts?.isDual || ok1)) {
                const ts = (pts0 >= 0) ? pts0 : (Number.isFinite(frame0.timestamp) ? frame0.timestamp : fallbackTimeUs);
                this.displayedPtsUs = ts;
                return ts;
            }
            return this.displayedPtsUs >= 0 ? this.displayedPtsUs : fallbackTimeUs;
        }

        if (this.backend === 'webgl2') {
            if (this.uploadMode === 'bitmap') {
                return this.displayedPtsUs >= 0 ? this.displayedPtsUs : fallbackTimeUs;
            }
            // Direct WebGL2 path: use incoming frame's PTS ONLY if this tick will actually upload it;
            // on intermediate 60 Hz ticks holding a 30 fps texture, keep displayedPtsUs fixed!
            const nowMs = performance.now();
            this._pollRetiringBatches(nowMs);
            let gpuReady = !this._hasValidGlFrame || this._retiringBatches.length < 2;
            if (gpuReady && this._hasValidGlFrame && opts?.playing) {
                const minGapMs = (this.effectiveVideoFps <= 30) ? 29 : 0;
                if (minGapMs > 0 && (nowMs - this._lastUploadMs) < minGapMs) gpuReady = false;
            }
            const ok0 = this._isValidFrame(frame0);
            const ok1 = frame1 ? this._isValidFrame(frame1) : false;
            if (gpuReady && (ok0 || ok1)) {
                const ts = ok0
                    ? ((pts0 >= 0) ? pts0 : (Number.isFinite(frame0.timestamp) ? frame0.timestamp : fallbackTimeUs))
                    : ((pts1 >= 0) ? pts1 : (Number.isFinite(frame1.timestamp) ? frame1.timestamp : fallbackTimeUs));
                return ts;
            }
            return this.displayedPtsUs >= 0 ? this.displayedPtsUs : fallbackTimeUs;
        }

        return fallbackTimeUs;
    }

    /**
     * Defer VideoFrame/ImageBitmap.close() until the matching WebGL2 fenceSync signals
     * SIGNALED, guaranteeing VA-API never overwrites a DMA-BUF while the GPU reads it.
     */
    scheduleFrameRelease(frames) {
        const list = (frames || []).filter(Boolean);
        const sync = this._pendingUploadSync;
        this._pendingUploadSync = null;
        if (!sync) {
            for (const f of list) { try { f.close(); } catch {} }
            return;
        }
        this._retiringBatches.push({
            sync,
            frames: list,
            submittedMs: performance.now(),
        });
        // Hard safety cap so retired handles can never accumulate unbounded
        while (this._retiringBatches.length > 3) {
            const old = this._retiringBatches.shift();
            if (this.gl && !this.gl.isContextLost()) {
                try { this.gl.deleteSync(old.sync); } catch {}
            }
            for (const f of old.frames) { try { f.close(); } catch {} }
        }
    }

    _flushRetiringFrames() {
        const gl = this.gl;
        if (this._pendingUploadSync) {
            if (gl && !gl.isContextLost()) {
                try { gl.deleteSync(this._pendingUploadSync); } catch {}
            }
            this._pendingUploadSync = null;
        }
        while (this._retiringBatches.length > 0) {
            const b = this._retiringBatches.pop();
            if (gl && !gl.isContextLost()) {
                try { gl.deleteSync(b.sync); } catch {}
            }
            for (const f of b.frames) { try { f?.close(); } catch {} }
        }
    }

    /**
     * WebGL2 copies VideoFrames into persistent GPU textures via texSubImage2D,
     * so the decoder can close VideoFrame handles immediately to keep VA-API/iGPU
     * surface usage minimal. WebGPU importExternalTexture requires frames to stay open.
     */
    get consumesVideoFrames() {
        return this.backend === 'webgl2';
    }

    async init(preferHdr = true, backendPreference = this.backendPreference) {
        this._preferHdr = preferHdr;
        this.backendPreference = backendPreference || 'auto';
        const displayHdr = typeof window !== 'undefined' &&
            window.matchMedia &&
            window.matchMedia('(dynamic-range: high)').matches;

        // On Linux desktop Chromium, WebGPU (Dawn/Vulkan ANV) + VA-API DMA-BUF
        // importExternalTexture currently triggers Skia tile corruption and GPU queue
        // hangs on Intel Xe. Default to battle-tested WebGL2 ANGLE/EGL on Linux unless
        // the user explicitly opts into WebGPU.
        const tryWebGpuFirst = this.backendPreference === 'webgpu' ||
            (this.backendPreference === 'auto' && !isLinuxDesktop());

        if (tryWebGpuFirst && typeof navigator !== 'undefined' && navigator.gpu && this._webgpuLossCount < 2) {
            try {
                const ok = await this._initWebGpu(preferHdr && displayHdr);
                if (ok) return;
            } catch (err) {
                console.warn('[osv-player] WebGPU init failed, falling back to WebGL2:', err);
            }
        }

        const okGl = await this._initWebGl2();
        if (!okGl) {
            if (!tryWebGpuFirst && typeof navigator !== 'undefined' && navigator.gpu) {
                const okGpu = await this._initWebGpu(preferHdr && displayHdr);
                if (okGpu) return;
            }
            throw new Error('Neither WebGPU nor WebGL2 is available in this browser');
        }
    }

    async switchBackend(mode) {
        if (this._disposed || this._recovering) return;
        this._recovering = true;
        this.backendPreference = mode || 'auto';
        this.cb.onContextLost?.();
        try {
            this._releaseGpuResources();
            if (this.canvas.parentNode) {
                const freshCanvas = this.canvas.cloneNode(false);
                this.canvas.parentNode.replaceChild(freshCanvas, this.canvas);
                this.canvas = freshCanvas;
                this._glListenersBound = false;
            }
            await this.init(this._preferHdr, this.backendPreference);
            this.cb.onContextRestored?.();
        } finally {
            this._recovering = false;
        }
    }

    async forceWebGl2Fallback() {
        if (this._disposed || this._recovering || this.backend === 'webgl2') return;
        this._webgpuLossCount = 2;
        await this.switchBackend('webgl2');
    }

    _releaseFoeResources() {
        this._foeEpoch++;
        if (this._wgpuFoeTex) { try { this._wgpuFoeTex.destroy(); } catch {} this._wgpuFoeTex = null; }
        if (this._wgpuFoeUniformBuf) { try { this._wgpuFoeUniformBuf.destroy(); } catch {} this._wgpuFoeUniformBuf = null; }
        if (this._wgpuFoeReadBuf) { try { this._wgpuFoeReadBuf.destroy(); } catch {} this._wgpuFoeReadBuf = null; }
        this._wgpuFoePipeline = null;
        this._wgpuFoeBusy = false;
        const gl = this.gl;
        if (gl && !gl.isContextLost()) {
            try {
                if (this._foePboSync) gl.deleteSync(this._foePboSync);
                if (this._foePbo) gl.deleteBuffer(this._foePbo);
                if (this._foeFbo) gl.deleteFramebuffer(this._foeFbo);
                if (this._foeTex) gl.deleteTexture(this._foeTex);
            } catch {}
        }
        this._foePboSync = null;
        this._foePbo = null;
        this._foeFbo = null;
        this._foeTex = null;
        this._foePboPtsUs = -1;
        this._foeLastSubmittedPtsUs = -1;
        this._foeLastSubmitMs = 0;
    }

    _releaseGpuResources() {
        this._releaseFoeResources();
        if (this.uniformBuf) { try { this.uniformBuf.destroy(); } catch {} this.uniformBuf = null; }
        if (this.device) { try { this.device.destroy(); } catch {} this.device = null; }
        this.gpuCtx = null;
        this.pipeline = null;
        this.sampler = null;
        this._wgslShaderModule = null;
        this.resetAsyncBitmaps();
        this._flushRetiringFrames();
        if (this.gl) {
            try {
                this.gl.deleteTexture(this.glTex0);
                this.gl.deleteTexture(this.glTex1);
                this.gl.deleteVertexArray(this.glVao);
                this.gl.deleteProgram(this.glProg);
            } catch {}
            this.gl = null;
        }
        this.avgGpuSyncMs = 0;
        this.avgBitmapMs = 0;
        this.displayedPtsUs = -1;
        this.glTex0 = null;
        this.glTex1 = null;
        this._glTex0W = 0;
        this._glTex0H = 0;
        this._glTex1W = 0;
        this._glTex1H = 0;
        this._lastUploaded0 = null;
        this._lastUploaded1 = null;
        this._lastWasDual = false;
        this._bothLensesUploaded = false;
        this._hasValidGlFrame = false;
        this.backend = 'none';
    }

    async _initWebGpu(enableHdr) {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) return false;
        const device = await adapter.requestDevice();
        const ctx = this.canvas.getContext('webgpu');
        if (!ctx) return false;

        const wgslResp = await fetch(`${this.shaderBaseUrl}/osv_stitch.wgsl`);
        if (!wgslResp.ok) throw new Error(`Failed to fetch WGSL shader (${wgslResp.status})`);
        const wgslCode = await wgslResp.text();

        let canvasFormat = navigator.gpu.getPreferredCanvasFormat();
        let hdrActive = false;
        let colorSpace = 'srgb';

        if (enableHdr) {
            try {
                ctx.configure({
                    device,
                    format: 'rgba16float',
                    colorSpace: 'display-p3',
                    toneMapping: { mode: 'extended' },
                    alphaMode: 'opaque',
                });
                canvasFormat = 'rgba16float';
                hdrActive = true;
                colorSpace = 'display-p3';
            } catch {
                // Fall back to standard SDR WebGPU surface
            }
        }

        if (!hdrActive) {
            ctx.configure({
                device,
                format: canvasFormat,
                alphaMode: 'opaque',
            });
        }

        const shaderModule = device.createShaderModule({ code: wgslCode });
        this._wgslShaderModule = shaderModule;
        const pipeline = device.createRenderPipeline({
            layout: 'auto',
            vertex: { module: shaderModule, entryPoint: 'vs_main' },
            fragment: {
                module: shaderModule,
                entryPoint: 'fs_main',
                targets: [{ format: canvasFormat }],
            },
            primitive: { topology: 'triangle-list' },
        });

        this.device = device;
        this.gpuCtx = ctx;
        this.pipeline = pipeline;
        this.uniformBuf = device.createBuffer({
            size: 400, // 25 x vec4<f32>
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.sampler = device.createSampler({
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge',
        });

        this.backend = 'webgpu';
        this.hdrActive = hdrActive;
        this.colorSpace = colorSpace;
        this.backendLabel = hdrActive ? 'WebGPU 16F HDR' : 'WebGPU 10-bit Float';

        // Automatic recovery if OS GPU driver / VA-API triggers WebGPU device.lost
        device.lost.then((info) => {
            if (this._disposed || info.reason === 'destroyed') return;
            console.warn('[osv-player] WebGPU device lost:', info.message);
            this._recoverFromDeviceLoss();
        });

        return true;
    }

    async _recoverFromDeviceLoss() {
        if (this._disposed || this._recovering) return;
        this._recovering = true;
        this._webgpuLossCount++;
        this.cb.onContextLost?.();
        try {
            if (this.uniformBuf) { try { this.uniformBuf.destroy(); } catch {} this.uniformBuf = null; }
            this.device = null;
            this.pipeline = null;
            await new Promise((r) => setTimeout(r, 250));
            if (this._disposed) return;

            // If WebGPU keeps losing device on this GPU driver, seamlessly replace canvas and switch to WebGL2
            if (this._webgpuLossCount >= 2 && this.canvas.parentNode) {
                const freshCanvas = this.canvas.cloneNode(false);
                this.canvas.parentNode.replaceChild(freshCanvas, this.canvas);
                this.canvas = freshCanvas;
                this._glListenersBound = false;
                this.backendPreference = 'webgl2';
            }
            await this.init(this._preferHdr, this.backendPreference);
            this.cb.onContextRestored?.();
        } catch (err) {
            console.error('[osv-player] GPU recovery failed:', err);
        } finally {
            this._recovering = false;
        }
    }

    async _initWebGl2() {
        // preserveDrawingBuffer: false enables zero-copy swapchain flipping on ANGLE/EGL;
        // persistent glTex0/glTex1 retain the last rendered frame across pauses, seeks & buffering.
        const opts = {
            alpha: false,
            antialias: false,
            depth: false,
            stencil: false,
            powerPreference: 'high-performance',
            preserveDrawingBuffer: false,
        };
        let gl = this.canvas.getContext('webgl2', opts);
        // A canvas previously bound to 'webgpu' cannot return a 'webgl2' context;
        // swap to a fresh canvas clone transparently if needed.
        if (!gl && this.canvas.parentNode) {
            const freshCanvas = this.canvas.cloneNode(false);
            this.canvas.parentNode.replaceChild(freshCanvas, this.canvas);
            this.canvas = freshCanvas;
            this._glListenersBound = false;
            gl = this.canvas.getContext('webgl2', opts);
        }
        if (!gl) return false;

        // Keep WebGL2 VideoFrame texImage2D strictly on Chromium's GPU-to-GPU fast path
        // (no software colorspace conversion or premultiplication).
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);

        try {
            const wideGamut = typeof window !== 'undefined' &&
                window.matchMedia &&
                window.matchMedia('(color-gamut: p3)').matches;
            if (wideGamut && 'drawingBufferColorSpace' in gl) {
                gl.drawingBufferColorSpace = 'display-p3';
                this.colorSpace = 'display-p3';
            }
        } catch {}

        const [vertSrc, fragSrc] = await Promise.all([
            fetch(`${this.shaderBaseUrl}/osv_stitch.vert.glsl`).then((r) => {
                if (!r.ok) throw new Error(`Failed to fetch vertex shader (${r.status})`);
                return r.text();
            }),
            fetch(`${this.shaderBaseUrl}/osv_stitch.frag.glsl`).then((r) => {
                if (!r.ok) throw new Error(`Failed to fetch fragment shader (${r.status})`);
                return r.text();
            }),
        ]);

        const compile = (type, src) => {
            const sh = gl.createShader(type);
            gl.shaderSource(sh, src);
            gl.compileShader(sh);
            if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
                const log = gl.getShaderInfoLog(sh);
                gl.deleteShader(sh);
                throw new Error(`GLSL compile error: ${log}`);
            }
            return sh;
        };

        const vs = compile(gl.VERTEX_SHADER, vertSrc);
        const fs = compile(gl.FRAGMENT_SHADER, fragSrc);
        const prog = gl.createProgram();
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
            throw new Error(`GLSL link error: ${gl.getProgramInfoLog(prog)}`);
        }

        const makeTex = () => {
            const tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
            return tex;
        };

        this.gl = gl;
        this.glProg = prog;
        this.glVao = gl.createVertexArray();
        this.glTex0 = makeTex();
        this.glTex1 = makeTex();
        this._glTex0W = 1;
        this._glTex0H = 1;
        this._glTex1W = 1;
        this._glTex1H = 1;
        this.uParamsLoc = gl.getUniformLocation(prog, 'u_params');
        this.uTex0Loc = gl.getUniformLocation(prog, 'u_tex0');
        this.uTex1Loc = gl.getUniformLocation(prog, 'u_tex1');

        this.backend = 'webgl2';
        this.hdrActive = false;
        this.backendLabel = this.uploadMode === 'bitmap'
            ? `WebGL2 Async ${this.blitRes}px`
            : 'WebGL2 Float32';
        this._lastUploaded0 = null;
        this._lastUploaded1 = null;
        this._lastWasDual = false;
        this._bothLensesUploaded = false;
        this._hasValidGlFrame = false;
        this._pendingUploadSync = null;

        if (!this._glListenersBound) {
            this._glListenersBound = true;
            this.canvas.addEventListener('webglcontextlost', (e) => {
                e.preventDefault();
                this._hasValidGlFrame = false;
                this._glLossCount++;
                // Automatically switch to GPU-safe async ImageBitmap upload after any context loss
                if (this._glLossCount >= 1 && typeof createImageBitmap === 'function') {
                    this.uploadMode = 'bitmap';
                    this.effectiveVideoFps = 30;
                    this.backendLabel = `WebGL2 Async ${this.blitRes}px`;
                }
                this.resetAsyncBitmaps();
                this._releaseFoeResources();
                this._flushRetiringFrames();
                this.cb.onContextLost?.();
            });
            this.canvas.addEventListener('webglcontextrestored', async () => {
                if (this._disposed) return;
                try {
                    await this._initWebGl2();
                    this.cb.onContextRestored?.();
                } catch (err) {
                    console.error('[osv-player] WebGL2 context restore failed:', err);
                }
            });
        }
        return true;
    }

    resizeToDisplaySize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
        const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
        const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }
        return { width: w, height: h };
    }

    /**
     * Determine which fisheye lens(es) are visible in the current viewport so
     * WebGL2 can skip uploading an off-screen 3840x3840 hemisphere during playback.
     */
    _computeVisibleLenses(u) {
        const projMode = u[4];   // u[1].x
        const videoLayout = u[5]; // u[1].y
        if (projMode > 0.5 || videoLayout > 1.5) return { v0: true, v1: true };

        const vpW = u[0], vpH = u[1], focalPx = u[2], eyeD = u[3];
        if (focalPx <= 1) return { v0: true, v1: true };
        // Effective stitch boundary is 90 deg + feather (~94 deg); add ~4.5 deg margin
        const thetaLimit = Math.min(u[8], Math.PI * 0.5 + u[9]) + 0.08;
        const asymp = eyeD > 1e-5 ? Math.acos(-eyeD) : (Math.PI * 0.5);

        let v0 = false;
        let v1 = false;
        const pts = [0.0, 0.5, 1.0];
        for (let iy = 0; iy < 3; iy++) {
            const py = pts[iy] * vpH;
            const ny = (0.5 * vpH - py) / focalPx;
            for (let ix = 0; ix < 3; ix++) {
                const px = pts[ix] * vpW;
                const nx = (px - 0.5 * vpW) / focalPx;
                const r = Math.hypot(nx, ny);
                let dx = 0, dy = 1, dz = 0;
                if (r > 1e-6) {
                    const k = r / (1.0 + eyeD);
                    const arg = (k * eyeD) / Math.sqrt(1.0 + k * k);
                    if (arg > 0.99999) { return { v0: true, v1: true }; }
                    const th = Math.atan(k) + Math.asin(arg);
                    if (th >= asymp - 1e-4) { return { v0: true, v1: true }; }
                    const st = Math.sin(th);
                    dx = st * (nx / r);
                    dy = Math.cos(th);
                    dz = st * (ny / r);
                }
                const bx = u[16] * dx + u[17] * dy + u[18] * dz;
                const by = u[20] * dx + u[21] * dy + u[22] * dz;
                const bz = u[24] * dx + u[25] * dy + u[26] * dz;

                if (!v0) {
                    const lx = u[28] * bx + u[29] * by + u[30] * bz;
                    const ly = u[32] * bx + u[33] * by + u[34] * bz;
                    const lz = u[36] * bx + u[37] * by + u[38] * bz;
                    if (Math.atan2(Math.hypot(lx, ly), lz) < thetaLimit) v0 = true;
                }
                if (!v1) {
                    const lx = u[40] * bx + u[41] * by + u[42] * bz;
                    const ly = u[44] * bx + u[45] * by + u[46] * bz;
                    const lz = u[48] * bx + u[49] * by + u[50] * bz;
                    if (Math.atan2(Math.hypot(lx, ly), lz) < thetaLimit) v1 = true;
                }
                if (v0 && v1) return { v0: true, v1: true };
            }
        }
        return { v0: v0 || !v1, v1: v1 || !v0 };
    }

    _isValidFrame(frame) {
        if (!frame) return false;
        if (typeof HTMLVideoElement !== 'undefined' && frame instanceof HTMLVideoElement) {
            return frame.readyState >= 2;
        }
        // Closed VideoFrames report codedWidth === 0; closed ImageBitmaps report width === 0
        const w = frame.displayWidth || frame.codedWidth || frame.width || 0;
        const h = frame.displayHeight || frame.codedHeight || frame.height || 0;
        return w > 0 && h > 0;
    }

    /**
     * Render one stitched 360 frame directly from hardware VideoFrame(s) or <video>.
     * Never clears the screen to black when a frame is temporarily unavailable.
     * Returns true if fresh frame(s) were uploaded into persistent textures (WebGL2).
     */
    render(uniformFloats, frame0, frame1, opts = null) {
        if (this._recovering) {
            if (opts?.takeOwnership) {
                try { frame0?.close?.(); } catch {}
                try { frame1?.close?.(); } catch {}
            }
            return false;
        }
        const ok0 = this._isValidFrame(frame0);
        const ok1 = frame1 ? this._isValidFrame(frame1) : false;
        if (this.backend === 'webgpu') {
            if (!ok0 || (opts?.isDual && !ok1)) return false;
            this._renderWebGpu(uniformFloats, frame0, ok1 ? frame1 : frame0);
            return false;
        }
        if (this.backend === 'webgl2') {
            return this._renderWebGl2(uniformFloats, ok0 ? frame0 : null, ok1 ? frame1 : null, opts);
        }
        if (opts?.takeOwnership) {
            try { frame0?.close?.(); } catch {}
            try { frame1?.close?.(); } catch {}
        }
        return false;
    }

    _renderWebGpu(uniformFloats, frame0, frame1) {
        const device = this.device;
        if (!device || !this.pipeline || !this.gpuCtx) return;

        let ext0, ext1;
        try {
            ext0 = device.importExternalTexture({ source: frame0 });
            ext1 = frame1 === frame0 ? ext0 : device.importExternalTexture({ source: frame1 });
        } catch {
            // Do not submit a blank clear pass — preserve previous swapchain image
            return;
        }

        try {
            device.queue.writeBuffer(this.uniformBuf, 0, uniformFloats.buffer, uniformFloats.byteOffset, 400);
            const bindGroup = device.createBindGroup({
                layout: this.pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.uniformBuf } },
                    { binding: 1, resource: this.sampler },
                    { binding: 2, resource: ext0 },
                    { binding: 3, resource: ext1 },
                ],
            });

            const encoder = device.createCommandEncoder();
            const pass = encoder.beginRenderPass({
                colorAttachments: [{
                    view: this.gpuCtx.getCurrentTexture().createView(),
                    loadOp: 'clear',
                    storeOp: 'store',
                    clearValue: { r: 0.01, g: 0.01, b: 0.015, a: 1.0 },
                }],
            });
            pass.setPipeline(this.pipeline);
            pass.setBindGroup(0, bindGroup);
            pass.draw(3, 1, 0, 0);
            pass.end();
            device.queue.submit([encoder.finish()]);
        } catch {
            // Transient surface error during resize/device loss
        }
    }

    /**
     * Upload a persistent-size ImageBitmap (via texSubImage2D, zero BO churn) or a
     * direct VideoFrame/HTMLVideoElement (via texImage2D GPU-to-GPU fast path).
     */
    _uploadGlBitmap(gl, unit, tex, bmp, slot) {
        gl.activeTexture(unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        const bw = bmp.width || 0;
        const bh = bmp.height || 0;
        if (bw <= 0 || bh <= 0) return false;
        const curW = slot === 0 ? this._glTex0W : this._glTex1W;
        const curH = slot === 0 ? this._glTex0H : this._glTex1H;
        if (curW !== bw || curH !== bh) {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
            if (slot === 0) { this._glTex0W = bw; this._glTex0H = bh; }
            else { this._glTex1W = bw; this._glTex1H = bh; }
        } else {
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
        }
        return true;
    }

    _uploadGlDirect(gl, unit, tex, frame) {
        gl.activeTexture(unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame);
    }

    _renderWebGl2(uniformFloats, frame0, frame1, opts = null) {
        const gl = this.gl;
        if (!gl || gl.isContextLost()) {
            // If caller transferred ownership in bitmap mode, close frames cleanly
            if (opts?.takeOwnership) {
                try { frame0?.close?.(); } catch {}
                try { frame1?.close?.(); } catch {}
            }
            return false;
        }
        const isVideoEl = (f) => typeof HTMLVideoElement !== 'undefined' && f instanceof HTMLVideoElement;
        let uploadedFresh = false;
        const nowMs = performance.now();

        const isDualClip = opts?.isDual !== undefined
            ? Boolean(opts.isDual)
            : (Boolean(frame1 && frame1 !== frame0) || this._lastWasDual);
        const vis = isDualClip ? this._computeVisibleLenses(uniformFloats) : { v0: true, v1: true };
        this.lastVisibleLenses = vis;

        // Path A: Async off-main-thread createImageBitmap -> persistent gl.texSubImage2D
        if (this.uploadMode === 'bitmap' && !isVideoEl(frame0)) {
            // 1) Drain any completed async ImageBitmaps if caller did not already call commitReadyAsyncBitmaps()
            if (this._bmpReady0 || this._bmpReady1) {
                uploadedFresh = this.commitReadyAsyncBitmaps(isDualClip);
            }

            // 2) Kick off off-main-thread conversion for incoming owned VideoFrames
            if (frame0 || frame1) {
                const canCull = isDualClip && this._bothLensesUploaded && Boolean(opts?.playing) &&
                    !opts?.forceBoth && !opts?.needBothEyes;
                const upVis = canCull ? vis : { v0: true, v1: true };
                if (frame0) {
                    if (upVis.v0 && !this._bmpBusy0) {
                        this._submitAsyncBitmap(0, frame0, opts?.pts0 ?? -1);
                    } else if (opts?.takeOwnership) {
                        try { frame0.close(); } catch {}
                    }
                }
                if (frame1) {
                    if (isDualClip && upVis.v1 && !this._bmpBusy1) {
                        this._submitAsyncBitmap(1, frame1, opts?.pts1 ?? -1);
                    } else if (opts?.takeOwnership) {
                        try { frame1.close(); } catch {}
                    }
                }
            }

            if (!this._hasValidGlFrame) return false;

            gl.viewport(0, 0, this.canvas.width, this.canvas.height);
            gl.useProgram(this.glProg);
            gl.bindVertexArray(this.glVao);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, this.glTex0);
            gl.uniform1i(this.uTex0Loc, 0);

            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, this.glTex1);
            gl.uniform1i(this.uTex1Loc, this._lastWasDual ? 1 : 0);

            gl.uniform4fv(this.uParamsLoc, uniformFloats);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            return uploadedFresh;
        }

        // Path B: Direct 8K gl.texImage2D(VideoFrame / HTMLVideoElement) with double-buffered sync ring
        if (this._pendingUploadSync) {
            this._retiringBatches.push({ sync: this._pendingUploadSync, frames: [], submittedMs: nowMs });
            this._pendingUploadSync = null;
        }
        this._pollRetiringBatches(nowMs);

        let gpuReadyForUpload = !this._hasValidGlFrame || this._retiringBatches.length < 2;
        if (gpuReadyForUpload && this._hasValidGlFrame && opts?.playing) {
            const minGapMs = (this.effectiveVideoFps <= 30) ? 29 : 0;
            if (minGapMs > 0 && (nowMs - this._lastUploadMs) < minGapMs) {
                gpuReadyForUpload = false;
            }
        }

        if ((frame0 || frame1) && gpuReadyForUpload) {
            try {
                const canCull = isDualClip && this._bothLensesUploaded && Boolean(opts?.playing) &&
                    !opts?.forceBoth && !opts?.needBothEyes;
                const upVis = canCull ? vis : { v0: true, v1: true };
                let didUpload0 = false;
                let didUpload1 = false;

                if (frame0 && upVis.v0 && (isVideoEl(frame0) || frame0 !== this._lastUploaded0)) {
                    this._uploadGlDirect(gl, gl.TEXTURE0, this.glTex0, frame0);
                    this._lastUploaded0 = isVideoEl(frame0) ? frame0 : null;
                    didUpload0 = true;
                }
                if (isDualClip && frame1 && upVis.v1 && (isVideoEl(frame1) || frame1 !== this._lastUploaded1)) {
                    this._uploadGlDirect(gl, gl.TEXTURE1, this.glTex1, frame1);
                    this._lastUploaded1 = isVideoEl(frame1) ? frame1 : null;
                    didUpload1 = true;
                }
                if (!isDualClip || (frame0 && frame1 && upVis.v0 && upVis.v1)) {
                    this._bothLensesUploaded = true;
                }
                uploadedFresh = Boolean(
                    (didUpload0 && !isVideoEl(frame0)) ||
                    (didUpload1 && !isVideoEl(frame1))
                );
                if (uploadedFresh) {
                    this._lastUploadMs = nowMs;
                    this.uploadedVideoFrames++;
                    const ts0 = (Number.isFinite(opts?.pts0) && opts.pts0 >= 0) ? opts.pts0 : (Number.isFinite(frame0?.timestamp) ? frame0.timestamp : -1);
                    const ts1 = (Number.isFinite(opts?.pts1) && opts.pts1 >= 0) ? opts.pts1 : (Number.isFinite(frame1?.timestamp) ? frame1.timestamp : -1);
                    if (didUpload0 && ts0 >= 0) this.displayedPtsUs = ts0;
                    else if (didUpload1 && ts1 >= 0) this.displayedPtsUs = ts1;
                }
                this._lastWasDual = isDualClip;
                this._hasValidGlFrame = true;
            } catch {
                // Keep previously uploaded GPU textures intact
                uploadedFresh = false;
            }
        }

        if (!this._hasValidGlFrame) return false;

        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.useProgram(this.glProg);
        gl.bindVertexArray(this.glVao);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.glTex0);
        gl.uniform1i(this.uTex0Loc, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.glTex1);
        gl.uniform1i(this.uTex1Loc, this._lastWasDual ? 1 : 0);

        gl.uniform4fv(this.uParamsLoc, uniformFloats);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        if (uploadedFresh && typeof gl.fenceSync === 'function') {
            this._pendingUploadSync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
            gl.flush();
        }
        return uploadedFresh;
    }

    /**
     * Zero-stall async GPU capture of a 256x32 world-aligned equirectangular horizon strip
     * (lat in [-15°, +30°]) for C++ 360° Focus-of-Expansion (Follow Travel) tracking.
     * Uses WebGL2 FBO + PIXEL_PACK_BUFFER + fenceSync (or WebGPU offscreen render target +
     * mapAsync) so the main render loop never flushes or stalls.
     */
    captureFoeStrip(foeUniforms, ptsUs, frame0, frame1, onStripReady) {
        if (this._disposed || this._recovering || !onStripReady) return;
        const FOE_W = 256;
        const FOE_H = 128;
        const BAND_H = 32;
        const nowMs = performance.now();

        if (this.backend === 'webgl2') {
            const gl = this.gl;
            if (!gl || gl.isContextLost() || !this._hasValidGlFrame) return;

            // 1) Non-blocking poll of any in-flight async PBO readback
            if (this._foePboSync) {
                let signaled = false;
                try {
                    signaled = gl.getSyncParameter(this._foePboSync, gl.SYNC_STATUS) === gl.SIGNALED;
                } catch {
                    signaled = true;
                }
                if (signaled) {
                    try { gl.deleteSync(this._foePboSync); } catch {}
                    this._foePboSync = null;
                    try {
                        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this._foePbo);
                        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this._foeRgba);
                        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
                        const rgba = this._foeRgba;
                        const luma = this._foeLuma;
                        const n = FOE_W * BAND_H;
                        for (let i = 0, j = 0; i < n; i++, j += 4) {
                            luma[i] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) >> 8;
                        }
                        onStripReady(this._foePboPtsUs, luma, FOE_W, BAND_H);
                    } catch {
                        try { gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null); } catch {}
                    }
                } else {
                    return; // Previous PBO readback still finishing on GPU
                }
            }

            // 2) Submit a new 256x128 world-aligned equirect pass at ~6 Hz (every >= 150 ms)
            if (!foeUniforms || ptsUs < 0 || ptsUs === this._foeLastSubmittedPtsUs ||
                (nowMs - this._foeLastSubmitMs) < 150) {
                return;
            }

            // Lazily allocate FBO + PBO only when Follow Travel mode is used
            if (!this._foeFbo) {
                this._foeTex = gl.createTexture();
                gl.bindTexture(gl.TEXTURE_2D, this._foeTex);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, FOE_W, FOE_H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

                this._foeFbo = gl.createFramebuffer();
                gl.bindFramebuffer(gl.FRAMEBUFFER, this._foeFbo);
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._foeTex, 0);
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);

                this._foePbo = gl.createBuffer();
                gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this._foePbo);
                gl.bufferData(gl.PIXEL_PACK_BUFFER, FOE_W * BAND_H * 4, gl.STREAM_READ);
                gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);

                this._foeRgba = new Uint8Array(FOE_W * BAND_H * 4);
                this._foeLuma = new Uint8Array(FOE_W * BAND_H);
            }

            try {
                gl.bindFramebuffer(gl.FRAMEBUFFER, this._foeFbo);
                gl.viewport(0, 0, FOE_W, FOE_H);
                gl.useProgram(this.glProg);
                gl.bindVertexArray(this.glVao);

                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D, this.glTex0);
                gl.uniform1i(this.uTex0Loc, 0);

                gl.activeTexture(gl.TEXTURE1);
                gl.bindTexture(gl.TEXTURE_2D, this.glTex1);
                gl.uniform1i(this.uTex1Loc, this._lastWasDual ? 1 : 0);

                gl.uniform4fv(this.uParamsLoc, foeUniforms);
                gl.drawArrays(gl.TRIANGLES, 0, 3);

                // Read lat in [-15°, +30°]: WebGL2 FBO y=0 is -90° (nadir), y=64 is 0° (horizon), y=53..84 is -15°..+30°
                gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this._foePbo);
                gl.readPixels(0, 53, FOE_W, BAND_H, gl.RGBA, gl.UNSIGNED_BYTE, 0);
                gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);

                if (typeof gl.fenceSync === 'function') {
                    this._foePboSync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
                    gl.flush();
                    this._foePboPtsUs = ptsUs;
                }
                this._foeLastSubmittedPtsUs = ptsUs;
                this._foeLastSubmitMs = nowMs;
            } catch {
                try {
                    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                } catch {}
            }
            return;
        }

        if (this.backend === 'webgpu') {
            const device = this.device;
            if (!device || !this._wgslShaderModule || this._wgpuFoeBusy) return;
            if (!foeUniforms || ptsUs < 0 || ptsUs === this._foeLastSubmittedPtsUs ||
                (nowMs - this._foeLastSubmitMs) < 150) {
                return;
            }
            if (!this._isValidFrame(frame0)) return;
            const f1 = this._isValidFrame(frame1) ? frame1 : frame0;

            if (!this._wgpuFoePipeline) {
                this._wgpuFoePipeline = device.createRenderPipeline({
                    layout: 'auto',
                    vertex: { module: this._wgslShaderModule, entryPoint: 'vs_main' },
                    fragment: {
                        module: this._wgslShaderModule,
                        entryPoint: 'fs_main',
                        targets: [{ format: 'rgba8unorm' }],
                    },
                    primitive: { topology: 'triangle-list' },
                });
                this._wgpuFoeTex = device.createTexture({
                    size: [FOE_W, FOE_H, 1],
                    format: 'rgba8unorm',
                    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
                });
                this._wgpuFoeUniformBuf = device.createBuffer({
                    size: 400,
                    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                });
                this._wgpuFoeReadBuf = device.createBuffer({
                    size: FOE_W * BAND_H * 4, // bytesPerRow = 1024 (256-aligned)
                    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                });
                this._foeLuma = new Uint8Array(FOE_W * BAND_H);
            }

            try {
                const ext0 = device.importExternalTexture({ source: frame0 });
                const ext1 = f1 === frame0 ? ext0 : device.importExternalTexture({ source: f1 });
                device.queue.writeBuffer(this._wgpuFoeUniformBuf, 0, foeUniforms.buffer, foeUniforms.byteOffset, 400);
                const bg = device.createBindGroup({
                    layout: this._wgpuFoePipeline.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: this._wgpuFoeUniformBuf } },
                        { binding: 1, resource: this.sampler },
                        { binding: 2, resource: ext0 },
                        { binding: 3, resource: ext1 },
                    ],
                });
                const enc = device.createCommandEncoder();
                const pass = enc.beginRenderPass({
                    colorAttachments: [{
                        view: this._wgpuFoeTex.createView(),
                        loadOp: 'clear',
                        storeOp: 'store',
                        clearValue: { r: 0, g: 0, b: 0, a: 1 },
                    }],
                });
                pass.setPipeline(this._wgpuFoePipeline);
                pass.setBindGroup(0, bg);
                pass.draw(3, 1, 0, 0);
                pass.end();
                // WebGPU row 0 is +90° (zenith), row 64 is 0° (horizon), rows 43..74 are +30°..-15°
                enc.copyTextureToBuffer(
                    { texture: this._wgpuFoeTex, origin: { x: 0, y: 43, z: 0 } },
                    { buffer: this._wgpuFoeReadBuf, bytesPerRow: FOE_W * 4, rowsPerImage: BAND_H },
                    { width: FOE_W, height: BAND_H, depthOrArrayLayers: 1 }
                );
                device.queue.submit([enc.finish()]);
                this._wgpuFoeBusy = true;
                this._foeLastSubmittedPtsUs = ptsUs;
                this._foeLastSubmitMs = nowMs;
                const myEpoch = this._foeEpoch;
                const readBuf = this._wgpuFoeReadBuf;
                const capPts = ptsUs;
                readBuf.mapAsync(GPUMapMode.READ).then(() => {
                    if (this._disposed || myEpoch !== this._foeEpoch || readBuf !== this._wgpuFoeReadBuf) {
                        try { readBuf.unmap(); } catch {}
                        return;
                    }
                    const rgba = new Uint8Array(readBuf.getMappedRange());
                    const luma = this._foeLuma;
                    const n = FOE_W * BAND_H;
                    for (let i = 0, j = 0; i < n; i++, j += 4) {
                        luma[i] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) >> 8;
                    }
                    readBuf.unmap();
                    onStripReady(capPts, luma, FOE_W, BAND_H);
                }).catch(() => {}).finally(() => {
                    this._wgpuFoeBusy = false;
                });
            } catch {
                this._wgpuFoeBusy = false;
            }
        }
    }

    dispose() {
        this._disposed = true;
        this._releaseGpuResources();
    }
}
