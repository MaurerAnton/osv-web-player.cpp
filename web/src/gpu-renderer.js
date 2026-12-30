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
        this._glUploadSync = null;
        this._glSyncAge = 0;
        this._retiringFrames = [];
        this.lastVisibleLenses = { v0: true, v1: true };
        // Auto-adaptive upload path: start with fast GPU Direct 8K (now paired with
        // 1-eye standby + GPU-fenced VideoFrame release); auto-switch to fast 1536px
        // 2D blit if WebGL ever loses context on a driver.
        this.uploadMode = 'direct'; // 'direct' | 'blit'
        this._glLossCount = 0;
        this._lastUploadMs = 0;
        this._blitCanvas0 = null;
        this._blitCtx0 = null;
        this._blitCanvas1 = null;
        this._blitCtx1 = null;
    }

    setUploadMode(mode) {
        if (mode === 'auto') {
            this.uploadMode = this._glLossCount >= 1 ? 'blit' : 'direct';
        } else {
            this.uploadMode = mode === 'blit' ? 'blit' : 'direct';
        }
        if (this.backend === 'webgl2') {
            this.backendLabel = this.uploadMode === 'blit' ? 'WebGL2 Safe Blit' : 'WebGL2 Float32';
        }
    }

    _ensureBlitCanvas(slot) {
        const res = 1536;
        if (slot === 0) {
            if (!this._blitCanvas0) {
                this._blitCanvas0 = typeof OffscreenCanvas !== 'undefined'
                    ? new OffscreenCanvas(res, res)
                    : Object.assign(document.createElement('canvas'), { width: res, height: res });
                this._blitCtx0 = this._blitCanvas0.getContext('2d', { alpha: false });
                if (this._blitCtx0) {
                    this._blitCtx0.imageSmoothingEnabled = true;
                    this._blitCtx0.imageSmoothingQuality = 'low';
                }
            }
            return { canvas: this._blitCanvas0, ctx: this._blitCtx0 };
        }
        if (!this._blitCanvas1) {
            this._blitCanvas1 = typeof OffscreenCanvas !== 'undefined'
                ? new OffscreenCanvas(res, res)
                : Object.assign(document.createElement('canvas'), { width: res, height: res });
            this._blitCtx1 = this._blitCanvas1.getContext('2d', { alpha: false });
            if (this._blitCtx1) {
                this._blitCtx1.imageSmoothingEnabled = true;
                this._blitCtx1.imageSmoothingQuality = 'low';
            }
        }
        return { canvas: this._blitCanvas1, ctx: this._blitCtx1 };
    }

    /**
     * Defer VideoFrame/ImageBitmap.close() until the WebGL2 upload fence signals,
     * avoiding VA-API DMA-BUF lifetime races during asynchronous GPU texture copies.
     */
    scheduleFrameRelease(frames) {
        if (!frames || frames.length === 0) return;
        if (!this._glUploadSync) {
            for (const f of frames) { try { f?.close(); } catch {} }
            return;
        }
        for (const f of frames) {
            if (f) this._retiringFrames.push(f);
        }
        // Safety cap so retiring frames never accumulate
        while (this._retiringFrames.length > 4) {
            const old = this._retiringFrames.shift();
            try { old?.close(); } catch {}
        }
    }

    _flushRetiringFrames() {
        while (this._retiringFrames.length) {
            const f = this._retiringFrames.pop();
            try { f?.close(); } catch {}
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

    _releaseGpuResources() {
        if (this.uniformBuf) { try { this.uniformBuf.destroy(); } catch {} this.uniformBuf = null; }
        if (this.device) { try { this.device.destroy(); } catch {} this.device = null; }
        this.gpuCtx = null;
        this.pipeline = null;
        this.sampler = null;
        this._flushRetiringFrames();
        if (this.gl) {
            try {
                if (this._glUploadSync) this.gl.deleteSync(this._glUploadSync);
                this.gl.deleteTexture(this.glTex0);
                this.gl.deleteTexture(this.glTex1);
                this.gl.deleteVertexArray(this.glVao);
                this.gl.deleteProgram(this.glProg);
            } catch {}
            this.gl = null;
        }
        this._glUploadSync = null;
        this._glSyncAge = 0;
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
        this.backendLabel = this.uploadMode === 'blit' ? 'WebGL2 Safe Blit' : 'WebGL2 Float32';
        this._lastUploaded0 = null;
        this._lastUploaded1 = null;
        this._lastWasDual = false;
        this._bothLensesUploaded = false;
        this._hasValidGlFrame = false;
        this._glUploadSync = null;

        if (!this._glListenersBound) {
            this._glListenersBound = true;
            this.canvas.addEventListener('webglcontextlost', (e) => {
                e.preventDefault();
                this._hasValidGlFrame = false;
                this._glUploadSync = null;
                this._glSyncAge = 0;
                this._glLossCount++;
                // Automatically engage GPU-safe 2048x2048 2D blit after any WebGL context loss
                // so Linux VA-API P010->ANGLE interop cannot crash the GPU process a second time!
                if (this._glLossCount >= 1) {
                    this.uploadMode = 'blit';
                    this.backendLabel = 'WebGL2 Safe Blit';
                }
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
        if (this._recovering) return false;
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
     * Always use gl.texImage2D (NOT texSubImage2D) for VideoFrame / HTMLVideoElement:
     * Chromium's GPU-to-GPU zero-readback CopyVideoFrameToGLTexture fast path only
     * runs on texImage2D; texSubImage2D triggers a slow CPU readback on P010 10-bit!
     * In 'blit' mode (auto-engaged on GPU context loss), pre-blit via 2048x2048 2D
     * canvas to bypass Chromium Linux VA-API P010->ANGLE interop crashes entirely.
     */
    _uploadGlTex(gl, unit, tex, frame, slot) {
        gl.activeTexture(unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        if (this.uploadMode === 'blit') {
            const { canvas, ctx } = this._ensureBlitCanvas(slot);
            if (ctx) {
                ctx.drawImage(frame, 0, 0, canvas.width, canvas.height);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
                return;
            }
        }
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame);
    }

    _renderWebGl2(uniformFloats, frame0, frame1, opts = null) {
        const gl = this.gl;
        if (!gl || gl.isContextLost()) return false;
        const isVideoEl = (f) => typeof HTMLVideoElement !== 'undefined' && f instanceof HTMLVideoElement;
        let uploadedFresh = false;

        // Poll upload completion fence every tick so retired VA-API VideoFrames
        // close promptly as soon as the GPU finishes reading them.
        let gpuReadyForUpload = true;
        if (this._glUploadSync) {
            const status = gl.getSyncParameter(this._glUploadSync, gl.SYNC_STATUS);
            this._glSyncAge++;
            if (status === gl.SIGNALED || this._glSyncAge >= 4) {
                gl.deleteSync(this._glUploadSync);
                this._glUploadSync = null;
                this._glSyncAge = 0;
                this._flushRetiringFrames();
            } else if (this._hasValidGlFrame) {
                gpuReadyForUpload = false;
            }
        }

        // In auto-safe 'blit' mode, pace uploads to ~30fps while keeping 360 camera smooth at 60fps
        const nowMs = performance.now();
        if (gpuReadyForUpload && this.uploadMode === 'blit' && this._hasValidGlFrame &&
            opts?.playing && (nowMs - this._lastUploadMs) < 30) {
            gpuReadyForUpload = false;
        }

        const isDualClip = opts?.isDual !== undefined
            ? Boolean(opts.isDual)
            : (Boolean(frame1 && frame1 !== frame0) || this._lastWasDual);
        const vis = isDualClip ? this._computeVisibleLenses(uniformFloats) : { v0: true, v1: true };
        this.lastVisibleLenses = vis;

        if ((frame0 || frame1) && gpuReadyForUpload) {
            try {
                const canCull = isDualClip && this._bothLensesUploaded && Boolean(opts?.playing) && !opts?.forceBoth;
                const upVis = canCull ? vis : { v0: true, v1: true };

                if (frame0 && upVis.v0 && (isVideoEl(frame0) || frame0 !== this._lastUploaded0)) {
                    this._uploadGlTex(gl, gl.TEXTURE0, this.glTex0, frame0, 0);
                    this._lastUploaded0 = isVideoEl(frame0) ? frame0 : null;
                }
                if (isDualClip && frame1 && upVis.v1 && (isVideoEl(frame1) || frame1 !== this._lastUploaded1)) {
                    this._uploadGlTex(gl, gl.TEXTURE1, this.glTex1, frame1, 1);
                    this._lastUploaded1 = isVideoEl(frame1) ? frame1 : null;
                }
                if (!isDualClip || (frame0 && frame1 && upVis.v0 && upVis.v1)) {
                    this._bothLensesUploaded = true;
                }
                uploadedFresh = Boolean((frame0 && !isVideoEl(frame0)) || (frame1 && !isVideoEl(frame1)));
                if (uploadedFresh) this._lastUploadMs = nowMs;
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
        if (uploadedFresh && !this._glUploadSync && typeof gl.fenceSync === 'function') {
            this._glUploadSync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
            this._glSyncAge = 0;
            gl.flush();
        }
        return uploadedFresh;
    }

    dispose() {
        this._disposed = true;
        this._releaseGpuResources();
    }
}
