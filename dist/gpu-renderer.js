// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Dual-backend GPU renderer:
//   1. WebGPU (preferred): zero-copy importExternalTexture(VideoFrame) +
//      rgba16float Extended HDR canvas on HDR displays.
//   2. WebGL2 (universal fallback): zero-readback texImage2D(VideoFrame) +
//      full 32-bit float Kannala-Brandt stitching & D-Log M grading.

export class OsvGpuRenderer {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {string} shaderBaseUrl
     */
    constructor(canvas, shaderBaseUrl) {
        this.canvas = canvas;
        this.shaderBaseUrl = shaderBaseUrl.replace(/\/$/, '');
        this.backend = 'none'; // 'webgpu' | 'webgl2'
        this.hdrActive = false;
        this.colorSpace = 'srgb';
        this.backendLabel = 'Initializing...';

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
    }

    async init(preferHdr = true) {
        const displayHdr = typeof window !== 'undefined' &&
            window.matchMedia &&
            window.matchMedia('(dynamic-range: high)').matches;

        if (typeof navigator !== 'undefined' && navigator.gpu) {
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
        return true;
    }

    async _initWebGl2() {
        const gl = this.canvas.getContext('webgl2', {
            alpha: false,
            antialias: false,
            depth: false,
            stencil: false,
            powerPreference: 'high-performance',
            preserveDrawingBuffer: false,
        });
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
            // 1x1 black placeholder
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
        return true;
    }

    resizeToDisplaySize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
        const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
        const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }
        return { width: w, height: h };
    }

    /**
     * Render one stitched 360 frame directly from hardware VideoFrame(s) or <video>.
     * @param {Float32Array} uniformFloats 100-float uniform block from C++ WASM
     * @param {VideoFrame|HTMLVideoElement} frame0
     * @param {VideoFrame|HTMLVideoElement|null} frame1
     */
    render(uniformFloats, frame0, frame1) {
        if (!frame0) return;
        const src1 = frame1 || frame0;

        if (this.backend === 'webgpu') {
            this._renderWebGpu(uniformFloats, frame0, src1);
        } else if (this.backend === 'webgl2') {
            this._renderWebGl2(uniformFloats, frame0, src1);
        }
    }

    _renderWebGpu(uniformFloats, frame0, frame1) {
        const device = this.device;
        device.queue.writeBuffer(this.uniformBuf, 0, uniformFloats.buffer, uniformFloats.byteOffset, 400);

        let ext0, ext1;
        try {
            ext0 = device.importExternalTexture({ source: frame0 });
            ext1 = frame1 === frame0 ? ext0 : device.importExternalTexture({ source: frame1 });
        } catch {
            // Frame may have been closed concurrently during seek
            return;
        }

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
    }

    _renderWebGl2(uniformFloats, frame0, frame1) {
        const gl = this.gl;
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.useProgram(this.glProg);
        gl.bindVertexArray(this.glVao);

        const isVideoEl = (f) => typeof HTMLVideoElement !== 'undefined' && f instanceof HTMLVideoElement;

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.glTex0);
        if (isVideoEl(frame0) || frame0 !== this._lastUploaded0) {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame0);
            this._lastUploaded0 = frame0;
        }
        gl.uniform1i(this.uTex0Loc, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.glTex1);
        if (frame1 === frame0) {
            gl.uniform1i(this.uTex1Loc, 0);
        } else {
            if (isVideoEl(frame1) || frame1 !== this._lastUploaded1) {
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame1);
                this._lastUploaded1 = frame1;
            }
            gl.uniform1i(this.uTex1Loc, 1);
        }

        gl.uniform4fv(this.uParamsLoc, uniformFloats);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    dispose() {
        if (this.uniformBuf) { this.uniformBuf.destroy(); this.uniformBuf = null; }
        if (this.device) { this.device.destroy(); this.device = null; }
        if (this.gl) {
            this.gl.deleteTexture(this.glTex0);
            this.gl.deleteTexture(this.glTex1);
            this.gl.deleteVertexArray(this.glVao);
            this.gl.deleteProgram(this.glProg);
            this.gl = null;
        }
    }
}
