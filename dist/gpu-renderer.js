// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Dual-backend GPU renderer with WebGPU device.lost / WebGL context-lost auto-recovery:
//   1. WebGPU (preferred): zero-copy importExternalTexture(VideoFrame) +
//      rgba16float Extended HDR canvas on HDR displays.
//   2. WebGL2 (universal fallback): zero-readback texImage2D(VideoFrame) +
//      full 32-bit float Kannala-Brandt stitching & D-Log M grading.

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
        this.uParamsLoc = null;
        this.uTex0Loc = null;
        this.uTex1Loc = null;
        this._lastUploaded0 = null;
        this._lastUploaded1 = null;
        this._hasValidGlFrame = false;
        this._glListenersBound = false;
    }

    async init(preferHdr = true) {
        this._preferHdr = preferHdr;
        const displayHdr = typeof window !== 'undefined' &&
            window.matchMedia &&
            window.matchMedia('(dynamic-range: high)').matches;

        if (typeof navigator !== 'undefined' && navigator.gpu && this._webgpuLossCount < 2) {
            try {
                const ok = await this._initWebGpu(preferHdr && displayHdr);
                if (ok) return;
            } catch (err) {
                console.warn('[osv-player] WebGPU init failed, falling back to WebGL2:', err);
            }
        }

        const okGl = await this._initWebGl2();
        if (!okGl) {
            throw new Error('Neither WebGPU nor WebGL2 is available in this browser');
        }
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
            }
            await this.init(this._preferHdr);
            this.cb.onContextRestored?.();
        } catch (err) {
            console.error('[osv-player] GPU recovery failed:', err);
        } finally {
            this._recovering = false;
        }
    }

    async _initWebGl2() {
        const opts = {
            alpha: false,
            antialias: false,
            depth: false,
            stencil: false,
            powerPreference: 'high-performance',
            preserveDrawingBuffer: true, // Always retain last rendered frame cleanly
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

        try {
            if ('drawingBufferColorSpace' in gl) {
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
        this.uParamsLoc = gl.getUniformLocation(prog, 'u_params');
        this.uTex0Loc = gl.getUniformLocation(prog, 'u_tex0');
        this.uTex1Loc = gl.getUniformLocation(prog, 'u_tex1');

        this.backend = 'webgl2';
        this.hdrActive = false;
        this.backendLabel = 'WebGL2 Float32';
        this._lastUploaded0 = null;
        this._lastUploaded1 = null;
        this._hasValidGlFrame = false;

        if (!this._glListenersBound) {
            this._glListenersBound = true;
            this.canvas.addEventListener('webglcontextlost', (e) => {
                e.preventDefault();
                this._hasValidGlFrame = false;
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
        const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
        const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
        const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }
        return { width: w, height: h };
    }

    _isValidFrame(frame) {
        if (!frame) return false;
        if (typeof HTMLVideoElement !== 'undefined' && frame instanceof HTMLVideoElement) {
            return frame.readyState >= 2;
        }
        // Closed VideoFrames report codedWidth === 0
        return (frame.codedWidth || 0) > 0 && (frame.codedHeight || 0) > 0;
    }

    /**
     * Render one stitched 360 frame directly from hardware VideoFrame(s) or <video>.
     * Never clears the screen to black when a frame is temporarily unavailable.
     */
    render(uniformFloats, frame0, frame1) {
        if (this._recovering) return;
        const ok0 = this._isValidFrame(frame0);
        const ok1 = frame1 ? this._isValidFrame(frame1) : ok0;
        if (this.backend === 'webgpu') {
            if (!ok0 || !ok1) return;
            this._renderWebGpu(uniformFloats, frame0, frame1 || frame0);
        } else if (this.backend === 'webgl2') {
            this._renderWebGl2(uniformFloats, ok0 ? frame0 : null, ok1 ? (frame1 || frame0) : null);
        }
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

    _renderWebGl2(uniformFloats, frame0, frame1) {
        const gl = this.gl;
        if (!gl || gl.isContextLost()) return;
        const isVideoEl = (f) => typeof HTMLVideoElement !== 'undefined' && f instanceof HTMLVideoElement;

        if (frame0) {
            try {
                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D, this.glTex0);
                if (isVideoEl(frame0) || frame0 !== this._lastUploaded0) {
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame0);
                    this._lastUploaded0 = frame0;
                }
                if (frame1 && frame1 !== frame0) {
                    gl.activeTexture(gl.TEXTURE1);
                    gl.bindTexture(gl.TEXTURE_2D, this.glTex1);
                    if (isVideoEl(frame1) || frame1 !== this._lastUploaded1) {
                        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame1);
                        this._lastUploaded1 = frame1;
                    }
                }
                this._hasValidGlFrame = true;
            } catch {
                // Keep previously uploaded GPU textures intact
            }
        }

        if (!this._hasValidGlFrame) return;

        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.useProgram(this.glProg);
        gl.bindVertexArray(this.glVao);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.glTex0);
        gl.uniform1i(this.uTex0Loc, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.glTex1);
        gl.uniform1i(this.uTex1Loc, frame1 && frame1 !== frame0 ? 1 : 0);

        gl.uniform4fv(this.uParamsLoc, uniformFloats);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    dispose() {
        this._disposed = true;
        if (this.uniformBuf) { try { this.uniformBuf.destroy(); } catch {} this.uniformBuf = null; }
        if (this.device) { try { this.device.destroy(); } catch {} this.device = null; }
        if (this.gl) {
            this.gl.deleteTexture(this.glTex0);
            this.gl.deleteTexture(this.glTex1);
            this.gl.deleteVertexArray(this.glVao);
            this.gl.deleteProgram(this.glProg);
            this.gl = null;
        }
    }
}
