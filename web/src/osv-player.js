// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Drop-in <osv-player> HTML Web Component for streaming and interactively playing
// raw DJI Osmo 360 / Osmo 360 II 8K 60fps 10-bit .OSV files on any static website.
// Supports single .OSV/.LRF files AND seamless chronological concatenation of an
// entire HuggingFace dataset (hf-dataset="drivesim/city_8k60_360") via direct
// browser CORS HTTP 206 Byte-Range streaming.

import {
    OsvColorOutput,
    OsvLayout,
    OsvPhase,
    OsvPreset,
    OsvStabMode,
    OsvWasmEngine,
} from './wasm-bridge.js';
import { FileByteSource, HttpRangeSource } from './range-source.js';
import { OsvDecoderPipeline } from './decoder-pipeline.js';
import { OsvGpuRenderer } from './gpu-renderer.js';
import { ConcatenatedTimeline, fetchHfDatasetClips } from './hf-playlist.js';

const MODULE_BUILD_REV = (() => {
    try {
        return new URL(import.meta.url).searchParams.get('v') || 'dev';
    } catch {
        return 'dev';
    }
})();
if (typeof window !== 'undefined') {
    window.__OSV_BUILD__ = MODULE_BUILD_REV;
}

const PRESET_NAME_MAP = {
    rectilinear: OsvPreset.RECTILINEAR,
    wide: OsvPreset.WIDE,
    ultrawide: OsvPreset.ULTRA_WIDE,
    crystal: OsvPreset.CRYSTAL_BALL,
    planet: OsvPreset.TINY_PLANET,
    equirect: OsvPreset.EQUIRECT,
    raw: OsvPreset.DUAL_RAW,
};

const STAB_NAME_MAP = {
    off: OsvStabMode.OFF,
    horizon: OsvStabMode.HORIZON_LOCK,
    full: OsvStabMode.FULL_LOCK,
    smooth: OsvStabMode.SMOOTH_FOLLOW,
};

function formatTime(sec, forceHours = false) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = Math.floor(sec % 60);
    const tenths = Math.floor((sec - Math.floor(sec)) * 10);
    if (h > 0 || forceHours) {
        return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${tenths}`;
}

function formatBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
    if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
    return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

function colorModeLabel(code) {
    switch (code) {
        case 19: return 'D-Log M';
        case 9: return 'HLG';
        case 2: return 'D-Log';
        case 22: return 'D-Log 2';
        case 1: return 'D-Cinelike';
        case 12: return 'Vivid';
        default: return 'Normal';
    }
}

export class OsvPlayerElement extends HTMLElement {
    static get observedAttributes() {
        return ['src', 'lrf', 'hf-dataset', 'hf-branch', 'stab', 'preset', 'hdr'];
    }

    constructor() {
        super();
        this.engine = null;
        this.source = null;
        this.decoder = null;
        this.renderer = null;
        this.clipInfo = null;

        // Multi-clip seamless playlist state
        /** @type {ConcatenatedTimeline | null} */
        this.timeline = null;
        this._datasetId = null;
        this._currentClipIdx = 0;
        this._sourceCache = new Map();
        this._prewarmSlot = null;
        this._prewarmPromise = null;
        this._switchingClip = false;

        // Persistent user viewing/color/optics settings carried seamlessly across clips
        this._userState = {
            stabKey: 'horizon',
            presetKey: 'wide',
            colorIn: -1,
            colorOut: 0,
            ev: 0,
            sat: 1,
            calSlot: 0,
            lensGuard: -1,
            feather: 4,
            bias: 0,
            dbgSeam: false,
            dbgGrid: false,
            playbackRate: 1.0,
            muted: true,
            volume: 0.85,
            loop: true,
            ramBufferMb: 256,
        };

        this._rafId = 0;
        this._rafWatchdogId = 0;
        this._lastRafMs = 0;
        this.buildRev = MODULE_BUILD_REV;
        this._fpsAcc = 0;
        this._fpsFrames = 0;
        this._measuredFps = 0;
        this._videoFpsFrames = 0;
        this._measuredVideoFps = 0;
        this._hasPosterSnapshot = false;
        this._standbyCandidate = -1;
        this._standbyCandidateSince = 0;
        this._activeSourceMode = 'osv'; // 'osv' | 'lrf' | 'local' | 'hf'
        this._dragging = false;
        this._lastPtrX = 0;
        this._lastPtrY = 0;
        this._pinchDist = 0;
        this._activePointers = new Map();
        this._keys = new Set();
        this._hudVisible = true;
        this._drawerOpen = false;
        this._uiBuilt = false;
        this._loadToken = 0;
        this._isScrubbing = false;
    }

    connectedCallback() {
        if (!this._uiBuilt) {
            this._buildDom();
            this._bindEvents();
            this._uiBuilt = true;
        }
        this._userState.stabKey = this.getAttribute('stab') || 'horizon';
        this._userState.presetKey = this.getAttribute('preset') || 'wide';
        this._userState.loop = this.getAttribute('loop') !== 'false';
        this._userState.muted = this.getAttribute('muted') !== 'false';
        if (typeof window !== 'undefined') {
            const pBuf = Number(new URLSearchParams(window.location.search).get('buf') || 0);
            if (pBuf >= 128 && pBuf <= 4096) this._userState.ramBufferMb = pBuf;
        }
        const bufSel = this.querySelector('[data-ctrl="ram-buffer"]');
        if (bufSel && [...bufSel.options].some((o) => Number(o.value) === this._userState.ramBufferMb)) {
            bufSel.value = String(this._userState.ramBufferMb);
        }

        const hfDataset = this.getAttribute('hf-dataset');
        const src = this.getAttribute('src');
        if (hfDataset) {
            const branch = this.getAttribute('hf-branch') || 'main';
            this.loadHfDataset(hfDataset, branch).catch((e) => this._showError(e));
        } else if (src) {
            this.loadUrl(src).catch((e) => this._showError(e));
        }
    }

    disconnectedCallback() {
        this._teardownAll();
        if (this.renderer) {
            this.renderer.dispose();
            this.renderer = null;
        }
    }

    attributeChangedCallback(name, oldVal, newVal) {
        if (!this._uiBuilt || oldVal === newVal) return;
        if (name === 'hf-dataset' && newVal) {
            const branch = this.getAttribute('hf-branch') || 'main';
            this.loadHfDataset(newVal, branch).catch((e) => this._showError(e));
        } else if (name === 'src' && newVal && !this.getAttribute('hf-dataset')) {
            this.loadUrl(newVal).catch((e) => this._showError(e));
        } else if (name === 'stab' && this.engine) {
            this.setStabMode(newVal || 'horizon');
        } else if (name === 'preset' && this.engine) {
            this.setPreset(newVal || 'wide');
        }
    }

    _resolveAssetUrls() {
        const moduleUrl = new URL(import.meta.url);
        const inWebSrc = moduleUrl.pathname.includes('/web/src/');
        const wasmAttr = this.getAttribute('wasm-url');
        const shaderAttr = this.getAttribute('shader-base');

        const wasmUrl = wasmAttr
            ? new URL(wasmAttr, document.baseURI).href
            : new URL(inWebSrc ? '../../dist/osv_core.wasm' : './osv_core.wasm', moduleUrl).href;

        const shaderBase = shaderAttr
            ? new URL(shaderAttr, document.baseURI).href
            : new URL(inWebSrc ? '../shaders' : '.', moduleUrl).href;

        return { wasmUrl, shaderBase };
    }

    _buildDom() {
        this.classList.add('osv-player-host');
        this.innerHTML = `
            <div class="osv-stage" tabindex="0" role="region" aria-label="360 OSV Video Player">
                <div class="osv-topbar">
                    <div class="osv-brand-group">
                        <span class="osv-badge osv-badge-primary" data-el="camera-badge">OSV 360</span>
                        <span class="osv-badge" data-el="spec-badge">Waiting for clip</span>
                        <span class="osv-badge osv-badge-stream" data-el="stream-badge" hidden></span>
                        <span class="osv-badge osv-badge-gpu" data-el="gpu-badge">GPU</span>
                    </div>
                    <div class="osv-top-actions">
                        <span class="osv-telemetry-pill" data-el="telemetry-pill">rev ${this.buildRev} · Loading...</span>
                        <button type="button" class="osv-btn" data-action="toggle-quality" hidden>Native OSV</button>
                        <button type="button" class="osv-btn" data-action="open-file" title="Open local .OSV or .LRF file">Open .OSV</button>
                        <button type="button" class="osv-btn" data-action="toggle-drawer" title="Optics, Color & Calibration">Optics &amp; Color</button>
                    </div>
                </div>

                <div class="osv-viewport">
                    <canvas class="osv-canvas"></canvas>

                    <div class="osv-drop-overlay" hidden>
                        <div class="osv-drop-card">
                            <div class="osv-drop-title">Drop DJI .OSV or .LRF file</div>
                            <div class="osv-drop-sub">Streams directly from disk via zero-copy File.slice()</div>
                        </div>
                    </div>

                    <div class="osv-status-banner" hidden>
                        <span class="osv-spinner"></span>
                        <span class="osv-status-text">Initializing C++ WASM core...</span>
                    </div>

                    <div class="osv-error-banner" hidden>
                        <div class="osv-error-title">Playback Notice</div>
                        <div class="osv-error-msg"></div>
                        <div class="osv-error-actions">
                            <button type="button" class="osv-btn osv-btn-accent" data-action="retry">Retry Stream</button>
                            <button type="button" class="osv-btn" data-action="open-file">Open Local .OSV</button>
                            <button type="button" class="osv-btn" data-action="try-lrf" hidden>Switch to .LRF Proxy</button>
                        </div>
                    </div>

                    <aside class="osv-drawer" hidden>
                    <div class="osv-drawer-header">
                        <span>Optics · 10-bit Color · Telemetry</span>
                        <button type="button" class="osv-icon-btn" data-action="close-drawer" aria-label="Close">✕</button>
                    </div>
                    <div class="osv-drawer-body">
                        <section class="osv-section">
                            <div class="osv-section-title">Virtual Camera &amp; Projection</div>
                            <label class="osv-field">
                                <span>Horizontal FOV <b data-val="hfov">118°</b></span>
                                <input type="range" min="35" max="300" step="1" value="118" data-ctrl="hfov">
                            </label>
                            <label class="osv-field">
                                <span>Projection Distortion (d) <b data-val="eye-offset">0.15</b></span>
                                <input type="range" min="0" max="1" step="0.01" value="0.15" data-ctrl="eye-offset">
                            </label>
                        </section>

                        <section class="osv-section">
                            <div class="osv-section-title">10-bit Color Science &amp; HDR</div>
                            <label class="osv-field-inline">
                                <span>Input Profile</span>
                                <select data-ctrl="color-in">
                                    <option value="-1">Auto (from djmd)</option>
                                    <option value="1">D-Log M (10-bit)</option>
                                    <option value="2">HLG (Rec.2100)</option>
                                    <option value="0">Normal (Rec.709)</option>
                                </select>
                            </label>
                            <label class="osv-field-inline">
                                <span>Output Grade</span>
                                <select data-ctrl="color-out">
                                    <option value="0">Rec.709 Filmic (DJI Look)</option>
                                    <option value="1">Rec.709 Standard</option>
                                    <option value="2">HDR Extended (16F)</option>
                                    <option value="3">Raw Passthrough</option>
                                </select>
                            </label>
                            <label class="osv-field">
                                <span>Exposure <b data-val="ev">0.0 EV</b></span>
                                <input type="range" min="-3" max="3" step="0.1" value="0" data-ctrl="ev">
                            </label>
                            <label class="osv-field">
                                <span>Saturation <b data-val="sat">1.00</b></span>
                                <input type="range" min="0" max="2" step="0.05" value="1" data-ctrl="sat">
                            </label>
                        </section>

                        <section class="osv-section">
                            <div class="osv-section-title">Kannala-Brandt Stitch &amp; Calibration</div>
                            <label class="osv-field-inline">
                                <span>Calibration Slot</span>
                                <select data-ctrl="cal-slot">
                                    <option value="0">Auto (Native Refine)</option>
                                    <option value="1">Native Refine (1/2)</option>
                                    <option value="17">Far 1.1m (17/18)</option>
                                    <option value="23">Far 1.6m (23/24)</option>
                                    <option value="11">Factory Native (11/12)</option>
                                    <option value="5">Lens Guards (5/6)</option>
                                </select>
                            </label>
                            <label class="osv-field-inline">
                                <span>Lens Protectors</span>
                                <select data-ctrl="lens-guard">
                                    <option value="-1">Auto (from extri_lens_mode)</option>
                                    <option value="0">Bare Lenses</option>
                                    <option value="1">Transparent Lens Guards</option>
                                </select>
                            </label>
                            <label class="osv-field">
                                <span>Seam Feather <b data-val="feather">4.0°</b></span>
                                <input type="range" min="0.5" max="12" step="0.5" value="4" data-ctrl="feather">
                            </label>
                            <label class="osv-field">
                                <span>Seam Bias <b data-val="bias">0.0°</b></span>
                                <input type="range" min="-4" max="4" step="0.1" value="0" data-ctrl="bias">
                            </label>
                            <div class="osv-check-row">
                                <label><input type="checkbox" data-ctrl="dbg-seam"> Highlight Seam</label>
                                <label><input type="checkbox" data-ctrl="dbg-grid"> 30° Sphere Grid</label>
                            </div>
                        </section>

                        <section class="osv-section">
                            <div class="osv-section-title">Stream &amp; C++ WASM Diagnostics</div>
                            <label class="osv-field-inline">
                                <span>GPU Backend</span>
                                <select data-ctrl="gpu-backend">
                                    <option value="auto">Auto (WebGL2 on Linux)</option>
                                    <option value="webgl2">WebGL2 (Safe)</option>
                                    <option value="webgpu">WebGPU (16F HDR)</option>
                                </select>
                            </label>
                            <label class="osv-field-inline">
                                <span>Texture Upload</span>
                                <select data-ctrl="upload-mode">
                                    <option value="auto">Auto (Async Bitmap on Linux)</option>
                                    <option value="bitmap">Async 1536px (Zero-Stall)</option>
                                    <option value="bitmap1280">Async 1280px (Battery)</option>
                                    <option value="direct">Direct 8K (3840px)</option>
                                </select>
                            </label>
                            <label class="osv-field-inline">
                                <span>Video Rate</span>
                                <select data-ctrl="video-fps">
                                    <option value="auto">Auto (60→30 Smooth)</option>
                                    <option value="60">60 fps (Full)</option>
                                    <option value="30">30 fps (Smooth 8K)</option>
                                </select>
                            </label>
                            <label class="osv-field-inline">
                                <span>RAM Read-Ahead</span>
                                <select data-ctrl="ram-buffer">
                                    <option value="256" selected>256 MiB (~8s)</option>
                                    <option value="512">512 MiB (~16s)</option>
                                    <option value="1024">1 GiB (~32s)</option>
                                    <option value="2048">2 GiB (~64s)</option>
                                </select>
                            </label>
                            <div class="osv-diag-grid" data-el="diag-grid">No clip loaded.</div>
                        </section>
                    </div>
                </aside>
                </div>

                <div class="osv-controls">
                    <div class="osv-scrubber-row">
                        <span class="osv-time" data-el="time-cur">00:00.0</span>
                        <div class="osv-scrubber-wrap">
                            <div class="osv-scrubber-buf" data-el="scrubber-buf"></div>
                            <div class="osv-scrubber-ticks" data-el="scrubber-ticks"></div>
                            <input type="range" class="osv-scrubber" min="0" max="10000" step="1" value="0" data-ctrl="seek" aria-label="Seek continuous timeline">
                        </div>
                        <span class="osv-time" data-el="time-dur">00:00.0</span>
                    </div>

                    <div class="osv-bar-row">
                        <div class="osv-bar-left">
                            <button type="button" class="osv-icon-btn osv-play-btn" data-action="toggle-play" title="Play / Pause (Space)">▶</button>
                            <button type="button" class="osv-icon-btn" data-action="step-back" title="Previous frame (,)">⏮</button>
                            <button type="button" class="osv-icon-btn" data-action="step-fwd" title="Next frame (.)">⏭</button>
                            <button type="button" class="osv-icon-btn" data-action="toggle-mute" title="Mute / Unmute (M)">🔇</button>
                            <select class="osv-compact-select" data-ctrl="rate" title="Playback speed">
                                <option value="0.25">0.25×</option>
                                <option value="0.5">0.5×</option>
                                <option value="1" selected>1×</option>
                                <option value="1.5">1.5×</option>
                                <option value="2">2×</option>
                            </select>
                        </div>

                        <div class="osv-bar-center">
                            <div class="osv-pill-group" data-el="preset-group" role="group" aria-label="360 Projection Presets">
                                <button type="button" class="osv-pill" data-preset="rectilinear">Rectilinear</button>
                                <button type="button" class="osv-pill is-active" data-preset="wide">Wide</button>
                                <button type="button" class="osv-pill" data-preset="ultrawide">Ultra</button>
                                <button type="button" class="osv-pill" data-preset="crystal">Crystal</button>
                                <button type="button" class="osv-pill" data-preset="planet">Planet</button>
                                <button type="button" class="osv-pill" data-preset="equirect">360°</button>
                                <button type="button" class="osv-pill" data-preset="raw">Dual Raw</button>
                            </div>
                        </div>

                        <div class="osv-bar-right">
                            <select class="osv-compact-select" data-ctrl="stab" title="IMU Stabilization Mode">
                                <option value="horizon" selected>Horizon Lock</option>
                                <option value="full">Full World Lock</option>
                                <option value="smooth">Smooth Follow</option>
                                <option value="off">Stab Off</option>
                            </select>
                            <button type="button" class="osv-icon-btn" data-action="reset-view" title="Reset camera view (R)">⌖</button>
                            <button type="button" class="osv-icon-btn" data-action="fullscreen" title="Fullscreen (F)">⛶</button>
                        </div>
                    </div>
                </div>

                <input type="file" accept=".osv,.OSV,.lrf,.LRF,.mp4,.MP4" class="osv-file-input" hidden>
            </div>
        `;

        this.$stage = this.querySelector('.osv-stage');
        this.$poster = this.querySelector('.osv-poster');
        this.$posterCtx = null; // Avoid touching Canvas2D alongside WebGL2 (prevents Linux Skia glyph-atlas bugs)
        this.$canvas = this.querySelector('.osv-canvas');
        this.$drop = this.querySelector('.osv-drop-overlay');
        this.$status = this.querySelector('.osv-status-banner');
        this.$statusText = this.querySelector('.osv-status-text');
        this.$error = this.querySelector('.osv-error-banner');
        this.$errorMsg = this.querySelector('.osv-error-msg');
        this.$drawer = this.querySelector('.osv-drawer');
        this.$fileInput = this.querySelector('.osv-file-input');
        this.$playBtn = this.querySelector('[data-action="toggle-play"]');
        this.$muteBtn = this.querySelector('[data-action="toggle-mute"]');
        this.$qualityBtn = this.querySelector('[data-action="toggle-quality"]');
        this.$tryLrfBtn = this.querySelector('[data-action="try-lrf"]');
        this.$seek = this.querySelector('[data-ctrl="seek"]');
        this.$scrubberBuf = this.querySelector('[data-el="scrubber-buf"]');
        this.$scrubberTicks = this.querySelector('[data-el="scrubber-ticks"]');
        this.$timeCur = this.querySelector('[data-el="time-cur"]');
        this.$timeDur = this.querySelector('[data-el="time-dur"]');
        this.$cameraBadge = this.querySelector('[data-el="camera-badge"]');
        this.$specBadge = this.querySelector('[data-el="spec-badge"]');
        this.$streamBadge = this.querySelector('[data-el="stream-badge"]');
        this.$gpuBadge = this.querySelector('[data-el="gpu-badge"]');
        this.$telemetry = this.querySelector('[data-el="telemetry-pill"]');
        this.$diagGrid = this.querySelector('[data-el="diag-grid"]');
    }

    _bindCanvasEvents(canvas) {
        canvas.addEventListener('pointerdown', (e) => {
            canvas.setPointerCapture(e.pointerId);
            this._activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
            if (this._activePointers.size === 1) {
                this._dragging = true;
                this._lastPtrX = e.clientX;
                this._lastPtrY = e.clientY;
                canvas.classList.add('is-dragging');
            } else if (this._activePointers.size === 2) {
                this._dragging = false;
                const pts = [...this._activePointers.values()];
                this._pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
            }
            this.$stage.focus({ preventScroll: true });
        });

        canvas.addEventListener('pointermove', (e) => {
            if (!this._activePointers.has(e.pointerId)) return;
            this._activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
            if (this._activePointers.size === 2 && this.engine) {
                const pts = [...this._activePointers.values()];
                const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
                if (this._pinchDist > 0) {
                    this.engine.zoomDelta((this._pinchDist - dist) * 0.25);
                }
                this._pinchDist = dist;
                return;
            }
            if (!this._dragging || !this.engine) return;
            const dx = e.clientX - this._lastPtrX;
            const dy = e.clientY - this._lastPtrY;
            this._lastPtrX = e.clientX;
            this._lastPtrY = e.clientY;
            this.engine.pointerDrag(dx, dy, canvas.clientWidth || 1280, canvas.clientHeight || 720);
        });

        const endPointer = (e) => {
            this._activePointers.delete(e.pointerId);
            if (this._activePointers.size < 2) this._pinchDist = 0;
            if (this._dragging && this._activePointers.size === 0) {
                this._dragging = false;
                canvas.classList.remove('is-dragging');
                this.engine?.pointerUp();
            }
        };
        canvas.addEventListener('pointerup', endPointer);
        canvas.addEventListener('pointercancel', endPointer);

        canvas.addEventListener('wheel', (e) => {
            if (!this.engine) return;
            e.preventDefault();
            this.engine.zoomDelta(e.deltaY * 0.06);
        }, { passive: false });

        canvas.addEventListener('dblclick', () => {
            if (this.engine) {
                this.engine.setCameraAngles(0, 0, 0);
                this.setPreset('wide');
            }
        });
    }

    _bindEvents() {
        this._bindCanvasEvents(this.$canvas);

        this.$stage.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.$drop.hidden = false;
        });
        this.$stage.addEventListener('dragleave', (e) => {
            if (!this.$stage.contains(e.relatedTarget)) this.$drop.hidden = true;
        });
        this.$stage.addEventListener('drop', (e) => {
            e.preventDefault();
            this.$drop.hidden = true;
            const file = e.dataTransfer?.files?.[0];
            if (file) this.loadFile(file).catch((err) => this._showError(err));
        });

        this.$fileInput.addEventListener('change', () => {
            const file = this.$fileInput.files?.[0];
            if (file) this.loadFile(file).catch((err) => this._showError(err));
            this.$fileInput.value = '';
        });

        this.$stage.addEventListener('click', (e) => {
            const presetBtn = e.target.closest('[data-preset]');
            if (presetBtn) {
                this.setPreset(presetBtn.dataset.preset);
                return;
            }
            const btn = e.target.closest('[data-action]');
            if (!btn) return;
            switch (btn.dataset.action) {
                case 'toggle-play': this.togglePlay(); break;
                case 'step-back': this.decoder?.stepFrame(-1); this._syncPlayButton(); break;
                case 'step-fwd': this.decoder?.stepFrame(1); this._syncPlayButton(); break;
                case 'toggle-mute':
                    this._userState.muted = !this._userState.muted;
                    this.decoder?.setMuted(this._userState.muted);
                    this._syncMuteButton();
                    break;
                case 'open-file': this.$fileInput.click(); break;
                case 'toggle-drawer':
                    this._drawerOpen = !this._drawerOpen;
                    this.$drawer.hidden = !this._drawerOpen;
                    break;
                case 'close-drawer':
                    this._drawerOpen = false;
                    this.$drawer.hidden = true;
                    break;
                case 'reset-view':
                    this.engine?.setCameraAngles(0, 0, 0);
                    this.setPreset('wide');
                    break;
                case 'fullscreen':
                    if (document.fullscreenElement) document.exitFullscreen();
                    else this.$stage.requestFullscreen?.();
                    break;
                case 'toggle-quality':
                case 'try-lrf':
                    this._toggleOsvLrfSource();
                    break;
                case 'retry':
                    this._retryPlayback();
                    break;
            }
        });

        // Continuous timeline scrubbing (works seamlessly across concatenated clips!)
        this.$seek.addEventListener('pointerdown', () => { this._isScrubbing = true; });
        const endScrub = () => { this._isScrubbing = false; };
        this.$seek.addEventListener('pointerup', endScrub);
        this.$seek.addEventListener('pointercancel', endScrub);
        const commitSeek = () => {
            this._isScrubbing = false;
            const frac = Number(this.$seek.value) / 10000;
            const totalUs = this._getTotalDurationUs();
            this.seekGlobalUs(frac * totalUs).catch((e) => this._showError(e));
        };
        this.$seek.addEventListener('change', commitSeek);
        this.$seek.addEventListener('input', () => {
            const frac = Number(this.$seek.value) / 10000;
            const totalUs = this._getTotalDurationUs();
            const forceHours = totalUs >= 3600e6;
            this.$timeCur.textContent = formatTime(frac * totalUs * 1e-6, forceHours);
        });

        const bindCtrl = (name, fn) => {
            const el = this.querySelector(`[data-ctrl="${name}"]`);
            if (!el) return;
            el.addEventListener('input', () => fn(el));
            el.addEventListener('change', () => fn(el));
        };

        bindCtrl('stab', (el) => this.setStabMode(el.value));
        bindCtrl('rate', (el) => {
            this._userState.playbackRate = Number(el.value);
            this.decoder?.setPlaybackRate(this._userState.playbackRate);
        });
        bindCtrl('hfov', (el) => {
            const v = Number(el.value);
            this.engine?.setHfov(v);
            this.querySelector('[data-val="hfov"]').textContent = `${v.toFixed(0)}°`;
        });
        bindCtrl('eye-offset', (el) => {
            const v = Number(el.value);
            this.engine?.setEyeOffset(v);
            this.querySelector('[data-val="eye-offset"]').textContent = v.toFixed(2);
        });
        bindCtrl('color-in', (el) => {
            this._userState.colorIn = Number(el.value);
            this.engine?.setColorInput(this._userState.colorIn);
        });
        bindCtrl('color-out', (el) => {
            this._userState.colorOut = Number(el.value);
            this.engine?.setColorOutput(this._userState.colorOut);
        });
        bindCtrl('ev', (el) => {
            this._userState.ev = Number(el.value);
            this.engine?.setExposureEv(this._userState.ev);
            this.querySelector('[data-val="ev"]').textContent = `${this._userState.ev >= 0 ? '+' : ''}${this._userState.ev.toFixed(1)} EV`;
        });
        bindCtrl('sat', (el) => {
            this._userState.sat = Number(el.value);
            this.engine?.setSaturation(this._userState.sat);
            this.querySelector('[data-val="sat"]').textContent = this._userState.sat.toFixed(2);
        });
        bindCtrl('cal-slot', (el) => {
            this._userState.calSlot = Number(el.value);
            this.engine?.setCalibrationSlot(this._userState.calSlot);
        });
        bindCtrl('lens-guard', (el) => {
            this._userState.lensGuard = Number(el.value);
            this.engine?.setLensProtector(this._userState.lensGuard);
        });
        bindCtrl('feather', (el) => {
            this._userState.feather = Number(el.value);
            this.engine?.setSeamFeather(this._userState.feather);
            this.querySelector('[data-val="feather"]').textContent = `${this._userState.feather.toFixed(1)}°`;
        });
        bindCtrl('bias', (el) => {
            this._userState.bias = Number(el.value);
            this.engine?.setSeamBias(this._userState.bias);
            this.querySelector('[data-val="bias"]').textContent = `${this._userState.bias >= 0 ? '+' : ''}${this._userState.bias.toFixed(1)}°`;
        });
        const updateDbg = () => {
            this._userState.dbgSeam = this.querySelector('[data-ctrl="dbg-seam"]').checked;
            this._userState.dbgGrid = this.querySelector('[data-ctrl="dbg-grid"]').checked;
            this.engine?.setDebugFlags(this._userState.dbgSeam, this._userState.dbgGrid);
        };
        bindCtrl('dbg-seam', updateDbg);
        bindCtrl('dbg-grid', updateDbg);
        bindCtrl('gpu-backend', (el) => {
            if (this.renderer) {
                this.renderer.switchBackend(el.value).catch((err) => this._showError(err));
            }
        });
        bindCtrl('upload-mode', (el) => {
            if (this.renderer) {
                this.renderer.setUploadMode(el.value);
                this.$gpuBadge.textContent = `${this.renderer.backendLabel} · ${this.decoder?.hwAccelLabel || ''}`;
            }
        });
        bindCtrl('video-fps', (el) => {
            if (this.renderer) {
                this.renderer.setVideoFpsMode(el.value);
            }
        });
        bindCtrl('ram-buffer', (el) => {
            const mb = Number(el.value) || 512;
            this._userState.ramBufferMb = mb;
            const bytes = mb * 1024 * 1024;
            if (this.source?.setMaxCacheBytes) this.source.setMaxCacheBytes(bytes);
            for (const s of this._sourceCache.values()) s.setMaxCacheBytes?.(bytes);
        });

        this.$stage.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
            const k = e.key.toLowerCase();
            if (k === ' ') { e.preventDefault(); this.togglePlay(); return; }
            if (k === 'f') { e.preventDefault(); document.fullscreenElement ? document.exitFullscreen() : this.$stage.requestFullscreen?.(); return; }
            if (k === 'm') {
                this._userState.muted = !this._userState.muted;
                this.decoder?.setMuted(this._userState.muted);
                this._syncMuteButton();
                return;
            }
            if (k === 'r') { this.engine?.setCameraAngles(0, 0, 0); this.setPreset('wide'); return; }
            if (k === 'h') { this._hudVisible = !this._hudVisible; this.$stage.classList.toggle('hud-hidden', !this._hudVisible); return; }
            if (k === ',') { this.decoder?.stepFrame(-1); this._syncPlayButton(); return; }
            if (k === '.') { this.decoder?.stepFrame(1); this._syncPlayButton(); return; }
            if (k === 'arrowleft') { this.seekGlobalUs(this._getCurrentGlobalUs() - 5e6).catch(() => {}); return; }
            if (k === 'arrowright') { this.seekGlobalUs(this._getCurrentGlobalUs() + 5e6).catch(() => {}); return; }
            const presetKeys = ['1', '2', '3', '4', '5', '6', '7'];
            const pIdx = presetKeys.indexOf(k);
            if (pIdx >= 0) {
                this.setPreset(Object.keys(PRESET_NAME_MAP)[pIdx]);
                return;
            }
            this._keys.add(k);
            this._pushKeyVelocity();
        });
        this.$stage.addEventListener('keyup', (e) => {
            this._keys.delete(e.key.toLowerCase());
            this._pushKeyVelocity();
        });
    }

    _pushKeyVelocity() {
        if (!this.engine) return;
        const yaw = (this._keys.has('d') ? 70 : 0) - (this._keys.has('a') ? 70 : 0);
        const pitch = (this._keys.has('w') ? 55 : 0) - (this._keys.has('s') ? 55 : 0);
        const roll = (this._keys.has('e') ? 55 : 0) - (this._keys.has('q') ? 55 : 0);
        const fov = (this._keys.has('-') ? 45 : 0) - (this._keys.has('=') || this._keys.has('+') ? 45 : 0);
        this.engine.setKeyVelocity(yaw, pitch, roll, fov);
    }

    // -------------------------------------------------------------------------
    // Public loading entry points
    // -------------------------------------------------------------------------

    /**
     * Load an entire HuggingFace dataset chronologically as ONE continuous video
     * streamed directly from HuggingFace CDN to the browser over CORS HTTP 206.
     */
    async loadHfDataset(datasetId, branch = 'main') {
        const token = ++this._loadToken;
        this._teardownAll();
        this.$error.hidden = true;
        this._activeSourceMode = 'hf';
        this._datasetId = datasetId;
        this._setStatus(`Discovering .OSV clips in ${datasetId}...`);

        await this._ensureRenderer();
        const { clips } = await fetchHfDatasetClips(datasetId, branch);
        if (token !== this._loadToken) return;

        this.timeline = new ConcatenatedTimeline(clips);
        this._renderScrubberTicks();

        // Respect optional ?t=<seconds> query parameter for deep-linking into the continuous stream
        let startGlobalUs = 0;
        if (typeof window !== 'undefined') {
            const params = new URLSearchParams(window.location.search);
            const tSec = Number(params.get('t') || 0);
            if (Number.isFinite(tSec) && tSec > 0) startGlobalUs = tSec * 1e6;
        }
        const resolved = this.timeline.resolveGlobalUs(startGlobalUs);
        await this._activatePlaylistClip(resolved.clipIndex, resolved.localTimeUs, this.hasAttribute('autoplay'), token);

        // Silently probe exact durations of remaining clips in background so total timeline is microsecond-exact
        this._probeRemainingClipsInBackground(token);
    }

    async loadUrl(url) {
        const token = ++this._loadToken;
        this._teardownAll();
        this.$error.hidden = true;
        this._activeSourceMode = (url === this.getAttribute('lrf')) ? 'lrf' : 'osv';
        this._datasetId = null;
        this.timeline = null;
        this.$streamBadge.hidden = true;
        this.$scrubberTicks.innerHTML = '';

        await this._ensureRenderer();
        const src = new HttpRangeSource(url, { maxCacheBytes: this._userState.ramBufferMb * 1024 * 1024 });
        const slot = await this._buildClipSlot(src, url, 0, null, token);
        if (!slot || token !== this._loadToken) return;
        this._installActiveSlot(slot, 0, this.hasAttribute('autoplay'));
    }

    async loadFile(file) {
        const token = ++this._loadToken;
        this._teardownAll();
        this.$error.hidden = true;
        this._activeSourceMode = 'local';
        this._datasetId = null;
        this.timeline = null;
        this.$streamBadge.hidden = true;
        this.$scrubberTicks.innerHTML = '';

        await this._ensureRenderer();
        const src = new FileByteSource(file);
        const slot = await this._buildClipSlot(src, file.name, 0, null, token);
        if (!slot || token !== this._loadToken) return;
        this._installActiveSlot(slot, 0, true);
    }

    async _ensureRenderer() {
        if (this.renderer) return;
        const { shaderBase } = this._resolveAssetUrls();
        this.renderer = new OsvGpuRenderer(this.$canvas, shaderBase, {
            onContextLost: () => {
                // Hide cleared WebGL canvas only if CPU-RAM poster holds a valid snapshot
                if (this.$canvas && this._hasPosterSnapshot) this.$canvas.style.opacity = '0';
                this.decoder?.onGpuContextLost?.();
                this._setStatus('Recovering GPU context...');
            },
            onContextRestored: () => {
                if (this.renderer.canvas !== this.$canvas) {
                    this.$canvas = this.renderer.canvas;
                    this._activePointers.clear();
                    this._dragging = false;
                    this._bindCanvasEvents(this.$canvas);
                }
                if (this.$canvas) this.$canvas.style.opacity = '1';
                this.$gpuBadge.textContent = `${this.renderer.backendLabel} · ${this.decoder?.hwAccelLabel || ''}`;
                this.decoder?.onGpuContextRestored?.();
            },
        });
        const preferHdr = (this.getAttribute('hdr') || 'auto') !== 'sdr';
        let gpuPref = this.getAttribute('gpu') || 'auto';
        if (typeof window !== 'undefined') {
            const sp = new URLSearchParams(window.location.search);
            const pGpu = sp.get('gpu');
            if (pGpu === 'webgl2' || pGpu === 'webgpu' || pGpu === 'auto') gpuPref = pGpu;
            const pUp = sp.get('upload');
            if (pUp === 'bitmap' || pUp === 'bitmap1280' || pUp === 'blit' || pUp === 'blit1280' || pUp === 'direct' || pUp === 'auto') {
                this.renderer.setUploadMode(pUp);
                const upSel = this.querySelector('[data-ctrl="upload-mode"]');
                if (upSel) upSel.value = pUp === 'blit' ? 'bitmap' : (pUp === 'blit1280' ? 'bitmap1280' : pUp);
            }
            const pVfps = sp.get('vfps');
            if (pVfps === '30' || pVfps === '60' || pVfps === 'auto') {
                this.renderer.setVideoFpsMode(pVfps);
                const vfpsSel = this.querySelector('[data-ctrl="video-fps"]');
                if (vfpsSel) vfpsSel.value = pVfps;
            }
        }
        const gpuSel = this.querySelector('[data-ctrl="gpu-backend"]');
        if (gpuSel) gpuSel.value = gpuPref;
        await this.renderer.init(preferHdr, gpuPref);
        if (this.renderer.canvas !== this.$canvas) {
            this.$canvas = this.renderer.canvas;
            this._bindCanvasEvents(this.$canvas);
        }
        this.$gpuBadge.textContent = this.renderer.backendLabel;

        const hdrAttr = this.getAttribute('hdr') || 'auto';
        if (hdrAttr === 'hdr' || (hdrAttr === 'auto' && this.renderer.hdrActive)) {
            this._userState.colorOut = OsvColorOutput.HDR_EXTENDED;
            this.querySelector('[data-ctrl="color-out"]').value = '2';
        } else if (hdrAttr === 'passthrough') {
            this._userState.colorOut = OsvColorOutput.PASSTHROUGH;
            this.querySelector('[data-ctrl="color-out"]').value = '3';
        }
    }

    _getOrCreateClipSource(clip) {
        let src = this._sourceCache.get(clip.url);
        if (!src) {
            src = new HttpRangeSource(clip.url, {
                knownSize: clip.size,
                maxCacheBytes: this._userState.ramBufferMb * 1024 * 1024,
            });
            this._sourceCache.set(clip.url, src);
        }
        return src;
    }

    async _initEngineForSource(source, token) {
        const { wasmUrl } = this._resolveAssetUrls();
        const totalSize = await source.open();
        if (token !== this._loadToken) return null;

        const engine = await OsvWasmEngine.create(wasmUrl, totalSize);
        if (token !== this._loadToken) {
            engine.destroy();
            return null;
        }

        let guard = 0;
        while (engine.phase() !== OsvPhase.READY && engine.phase() !== OsvPhase.ERROR && guard++ < 24) {
            const req = engine.nextInitRequest();
            if (!req) break;
            const bytes = await source.read(req.offset, req.length);
            if (token !== this._loadToken) {
                engine.destroy();
                return null;
            }
            if (!engine.feedInitChunk(req.offset, bytes)) {
                const msg = engine.errorMessage() || 'Failed to parse OSV container';
                engine.destroy();
                throw new Error(msg);
            }
        }
        if (engine.phase() !== OsvPhase.READY) {
            const msg = engine.errorMessage() || 'OSV container failed to initialize';
            engine.destroy();
            throw new Error(msg);
        }
        return engine;
    }

    _applyUserStateToEngine(engine, prevCamSnapshot = null) {
        const st = this._userState;
        engine.setStabMode(STAB_NAME_MAP[st.stabKey] ?? OsvStabMode.HORIZON_LOCK);
        if (prevCamSnapshot) {
            engine.setProjection(prevCamSnapshot.projection);
            engine.setEyeOffset(prevCamSnapshot.eyeOffset);
            engine.setHfov(prevCamSnapshot.hfovDeg);
            engine.setCameraAngles(prevCamSnapshot.yawDeg, prevCamSnapshot.pitchDeg, prevCamSnapshot.rollDeg);
        } else {
            engine.applyPreset(PRESET_NAME_MAP[st.presetKey] ?? OsvPreset.WIDE, true);
        }
        engine.setColorInput(st.colorIn);
        engine.setColorOutput(st.colorOut);
        engine.setExposureEv(st.ev);
        engine.setSaturation(st.sat);
        engine.setCalibrationSlot(st.calSlot);
        engine.setLensProtector(st.lensGuard);
        engine.setSeamFeather(st.feather);
        engine.setSeamBias(st.bias);
        engine.setDebugFlags(st.dbgSeam, st.dbgGrid);
    }

    async _buildClipSlot(source, label, initialSeekUs, prevCamSnapshot, token, isPlaylistClip = false, clipIndex = 0) {
        if (!isPlaylistClip || !this.engine) {
            this._setStatus(`Opening ${label} via CORS 206...`);
        }

        const engine = await this._initEngineForSource(source, token);
        if (!engine || token !== this._loadToken) return null;

        const clipInfo = engine.getClipInfo();
        this._applyUserStateToEngine(engine, prevCamSnapshot);

        if (!isPlaylistClip || !this.engine) {
            this._setStatus(`Starting ${clipInfo.video0Codec || 'HEVC Main 10'} hardware decode...`);
        }

        const decoder = new OsvDecoderPipeline(engine, source, clipInfo, {
            onError: (err) => this._showError(err),
            onStatus: (msg) => (msg ? this._setStatus(msg) : this._hideStatus()),
            onTierChanged: (label) => {
                if (this.renderer) {
                    this.$gpuBadge.textContent = `${this.renderer.backendLabel} · ${label}`;
                }
                // Single-decoder mux outputs ImageBitmaps, which require WebGL2 texSubImage2D
                if (decoder.singleMux && this.renderer?.backend === 'webgpu') {
                    this.renderer.forceWebGl2Fallback().catch(() => {});
                }
            },
            onEnded: isPlaylistClip ? () => this._handleClipEnded() : null,
        });
        decoder.loop = isPlaylistClip ? false : this._userState.loop;
        decoder.setMuted(this._userState.muted);
        decoder.setVolume(this._userState.volume);
        decoder.setPlaybackRate(this._userState.playbackRate);

        await decoder.init(initialSeekUs, false);
        if (token !== this._loadToken) {
            decoder.dispose();
            engine.destroy();
            return null;
        }

        return { clipIndex, engine, source, decoder, clipInfo, ready: true };
    }

    _installActiveSlot(slot, clipIndex, autoPlay) {
        // Dispose outgoing active slot cleanly without interrupting renderer
        if (this.decoder) this.decoder.dispose();
        if (this.engine) this.engine.destroy();

        this.engine = slot.engine;
        this.source = slot.source;
        this.decoder = slot.decoder;
        this.clipInfo = slot.clipInfo;
        this._currentClipIdx = clipIndex;

        if (this.timeline) {
            this.timeline.setExactDuration(clipIndex, slot.clipInfo.durationUs);
            this._renderScrubberTicks();
        }

        const info = slot.clipInfo;
        const camTitle = info.productName || 'DJI 360';
        const resLabel = info.layout === OsvLayout.DUAL_TRACK_OSV
            ? `${info.videoWidth * 2}×${info.videoHeight}`
            : `${info.videoWidth}×${info.videoHeight}`;
        this.$cameraBadge.textContent = camTitle;
        this.$specBadge.textContent = `${resLabel} · ${info.nominalFps.toFixed(0)}fps · ${info.bitDepth}-bit · ${colorModeLabel(info.colorMode)}`;
        this.$gpuBadge.textContent = `${this.renderer.backendLabel} · ${this.decoder.hwAccelLabel}`;

        const totalUs = this._getTotalDurationUs();
        this.$timeDur.textContent = formatTime(totalUs * 1e-6, totalUs >= 3600e6);

        if (this.timeline) {
            const clip = this.timeline.clips[clipIndex];
            this.$streamBadge.hidden = false;
            this.$streamBadge.textContent = `${clip.label} · ${clipIndex + 1}/${this.timeline.clips.length} · Direct CORS 206`;
        } else {
            this.$streamBadge.hidden = true;
        }

        const hasLrf = Boolean(this.getAttribute('lrf'));
        this.$qualityBtn.hidden = !hasLrf || this._activeSourceMode === 'local' || this._activeSourceMode === 'hf';
        this.$qualityBtn.textContent = this._activeSourceMode === 'lrf' ? 'LRF Proxy' : 'Native OSV';
        this.$tryLrfBtn.hidden = !hasLrf || this._activeSourceMode === 'lrf';

        this._syncMuteButton();
        this._hideStatus();

        if (autoPlay) {
            this.decoder.play();
        }
        this._syncPlayButton();

        if (!this._rafId) {
            this._startRenderLoop();
        }
    }

    async _activatePlaylistClip(clipIndex, localTimeUs, shouldPlay, token = this._loadToken) {
        if (!this.timeline || clipIndex < 0 || clipIndex >= this.timeline.clips.length) return;
        this._switchingClip = true;
        this._disposePrewarmSlot();

        const prevCam = this.engine ? this.engine.getCameraInfo() : null;
        const clip = this.timeline.clips[clipIndex];
        const source = this._getOrCreateClipSource(clip);

        try {
            const slot = await this._buildClipSlot(source, clip.baseName, localTimeUs, prevCam, token, true, clipIndex);
            if (!slot || token !== this._loadToken) return;
            this._installActiveSlot(slot, clipIndex, shouldPlay);
        } finally {
            this._switchingClip = false;
        }
    }

    _disposePrewarmSlot() {
        if (this._prewarmSlot) {
            this._prewarmSlot.decoder?.dispose();
            this._prewarmSlot.engine?.destroy();
            this._prewarmSlot = null;
        }
        this._prewarmPromise = null;
    }

    _nextPlaylistIndex() {
        if (!this.timeline || this.timeline.clips.length === 0) return -1;
        const next = this._currentClipIdx + 1;
        if (next < this.timeline.clips.length) return next;
        return this._userState.loop ? 0 : -1;
    }

    _maybePrewarmNextClip() {
        if (!this.timeline || this.timeline.clips.length <= 1 || this._switchingClip) return;
        if (this._prewarmSlot || this._prewarmPromise || !this.decoder || !this.decoder.playing) return;

        const remainingUs = this.decoder.durationUs - this.decoder.getCurrentTimeUs();
        // Start pre-warming the next clip 8 seconds before the boundary so Frame 0 is already in VRAM
        if (remainingUs > 8e6) return;

        const nextIdx = this._nextPlaylistIndex();
        if (nextIdx < 0) return;

        const token = this._loadToken;
        const clip = this.timeline.clips[nextIdx];
        const src = this._getOrCreateClipSource(clip);
        const camSnap = this.engine ? this.engine.getCameraInfo() : null;

        this._prewarmPromise = this._buildClipSlot(src, clip.baseName, 0, camSnap, token, true, nextIdx)
            .then((slot) => {
                if (slot && token === this._loadToken) {
                    this._prewarmSlot = slot;
                }
            })
            .catch(() => {
                // Will retry on boundary transition if network hiccuped
            })
            .finally(() => {
                this._prewarmPromise = null;
            });
    }

    async _handleClipEnded() {
        if (!this.timeline || this._switchingClip) return;
        const nextIdx = this._nextPlaylistIndex();
        if (nextIdx < 0) {
            this.pause();
            return;
        }

        // Single-clip dataset with loop enabled: just rewind seamlessly
        if (nextIdx === this._currentClipIdx) {
            await this.decoder.seek(0, true);
            return;
        }

        const token = this._loadToken;
        // Wait briefly if pre-warming is almost done
        if (this._prewarmPromise) {
            await this._prewarmPromise;
        }
        if (token !== this._loadToken) return;

        if (this._prewarmSlot && this._prewarmSlot.clipIndex === nextIdx && this._prewarmSlot.ready) {
            const slot = this._prewarmSlot;
            this._prewarmSlot = null;
            // Sync exact latest yaw/pitch/FOV right at the cut frame for 100% continuity
            const latestCam = this.engine ? this.engine.getCameraInfo() : null;
            this._applyUserStateToEngine(slot.engine, latestCam);
            this._installActiveSlot(slot, nextIdx, true);
            return;
        }

        // Fallback if user seeked near the end before prewarm completed
        await this._activatePlaylistClip(nextIdx, 0, true, token);
    }

    async _probeRemainingClipsInBackground(token) {
        if (!this.timeline) return;
        for (let i = 0; i < this.timeline.clips.length; i++) {
            if (token !== this._loadToken) return;
            const clip = this.timeline.clips[i];
            if (clip.durationExact) continue;
            try {
                const src = this._getOrCreateClipSource(clip);
                const eng = await this._initEngineForSource(src, token);
                if (!eng || token !== this._loadToken) return;
                const info = eng.getClipInfo();
                eng.destroy();
                if (info && info.durationUs > 0) {
                    this.timeline.setExactDuration(i, info.durationUs);
                    this._renderScrubberTicks();
                    const totalUs = this._getTotalDurationUs();
                    this.$timeDur.textContent = formatTime(totalUs * 1e-6, totalUs >= 3600e6);
                }
            } catch {
                // Keep proportional bitrate estimate if a background probe fails transiently
            }
        }
    }

    _renderScrubberTicks() {
        if (!this.timeline) {
            this.$scrubberTicks.innerHTML = '';
            return;
        }
        const bounds = this.timeline.boundaryFractions();
        this.$scrubberTicks.innerHTML = bounds
            .map((b) => `<span class="osv-tick" style="left:${(b.fraction * 100).toFixed(3)}%" title="Part ${b.index + 1}: ${b.label}"></span>`)
            .join('');
    }

    _getTotalDurationUs() {
        if (this.timeline) return this.timeline.totalDurationUs;
        return this.decoder ? this.decoder.durationUs : 1;
    }

    _getCurrentGlobalUs() {
        const localUs = this.decoder ? this.decoder.getCurrentTimeUs() : 0;
        if (this.timeline) {
            return this.timeline.toGlobalUs(this._currentClipIdx, localUs);
        }
        return localUs;
    }

    async seekGlobalUs(globalUs) {
        if (!this.decoder) return;
        this.renderer?.resetAsyncBitmaps?.();
        const wasPlaying = this.decoder.playing;
        if (!this.timeline) {
            await this.decoder.seek(globalUs, wasPlaying);
            return;
        }
        const { clipIndex, localTimeUs } = this.timeline.resolveGlobalUs(globalUs);
        if (clipIndex === this._currentClipIdx) {
            await this.decoder.seek(localTimeUs, wasPlaying);
        } else {
            await this._activatePlaylistClip(clipIndex, localTimeUs, wasPlaying, this._loadToken);
        }
    }

    async _retryPlayback() {
        this.$error.hidden = true;
        if (this.decoder) {
            this.decoder._recoveryCount = 0;
            this.decoder._lastDecoderError = '';
            if (this.decoder._configTiers?.length > 0) {
                this.decoder._applyConfigTier(0);
            }
            this._setStatus('Resuming stream...');
            try {
                await this.decoder.seek(this.decoder.currentTimeUs, true);
                this._hideStatus();
                this._syncPlayButton();
                return;
            } catch {
                // Fall through to full source reload
            }
        }
        const hfDataset = this.getAttribute('hf-dataset');
        const src = this.getAttribute('src');
        if (hfDataset) {
            this.loadHfDataset(hfDataset, this.getAttribute('hf-branch') || 'main').catch((e) => this._showError(e));
        } else if (src) {
            this.loadUrl(src).catch((e) => this._showError(e));
        }
    }

    async _toggleOsvLrfSource() {
        const osvUrl = this.getAttribute('src');
        const lrfUrl = this.getAttribute('lrf');
        if (!lrfUrl) return;
        if (this._activeSourceMode === 'lrf' && osvUrl) {
            await this.loadUrl(osvUrl).catch((e) => this._showError(e));
        } else {
            await this.loadUrl(lrfUrl).catch((e) => this._showError(e));
        }
    }

    _teardownAll() {
        if (this._rafId) {
            cancelAnimationFrame(this._rafId);
            this._rafId = 0;
        }
        if (this._rafWatchdogId) {
            clearInterval(this._rafWatchdogId);
            this._rafWatchdogId = 0;
        }
        this._disposePrewarmSlot();
        if (this.decoder) {
            this.decoder.dispose();
            this.decoder = null;
        }
        if (this.engine) {
            this.engine.destroy();
            this.engine = null;
        }
        this.source = null;
        this.clipInfo = null;
        for (const s of this._sourceCache.values()) s.clearCache();
        this._sourceCache.clear();
    }

    play() {
        this.decoder?.play();
        this._syncPlayButton();
    }

    pause() {
        this.decoder?.pause();
        this._syncPlayButton();
        if (this.$posterCtx && this.$canvas && this.$canvas.width > 0) {
            try {
                this.$posterCtx.drawImage(this.$canvas, 0, 0, this.$poster.width, this.$poster.height);
                this._hasPosterSnapshot = true;
            } catch {}
        }
    }

    togglePlay() {
        if (!this.decoder) return;
        if (this.decoder.playing) this.pause();
        else this.play();
    }

    seek(seconds) {
        this.seekGlobalUs(seconds * 1e6).catch((e) => this._showError(e));
    }

    setPreset(name, immediate = false) {
        const key = String(name || 'wide').toLowerCase();
        this._userState.presetKey = key;
        const id = PRESET_NAME_MAP[key] ?? OsvPreset.WIDE;
        this.engine?.applyPreset(id, immediate);
        this.querySelectorAll('[data-preset]').forEach((b) => {
            b.classList.toggle('is-active', b.dataset.preset === key);
        });
    }

    setStabMode(name) {
        const key = String(name || 'horizon').toLowerCase();
        this._userState.stabKey = key;
        const id = STAB_NAME_MAP[key] ?? OsvStabMode.HORIZON_LOCK;
        this.engine?.setStabMode(id);
        const sel = this.querySelector('[data-ctrl="stab"]');
        if (sel) sel.value = key;
    }

    _syncPlayButton() {
        this.$playBtn.textContent = this.decoder?.playing ? '⏸' : '▶';
    }

    _syncMuteButton() {
        this.$muteBtn.textContent = this._userState.muted ? '🔇' : '🔊';
    }

    _setStatus(msg) {
        this.$statusText.textContent = msg;
        this.$status.hidden = false;
    }

    _hideStatus() {
        this.$status.hidden = true;
    }

    _showError(err) {
        this._hideStatus();
        this._syncPlayButton();
        this.$errorMsg.textContent = err?.message || String(err);
        this.$error.hidden = false;
    }

    _startRenderLoop() {
        this._lastRafMs = performance.now();
        this._fpsWindowStartMs = this._lastRafMs;
        this._fpsFrames = 0;
        this._videoFpsFrames = 0;
        this._hasPosterSnapshot = false;
        this._lastInteractiveMs = 0;
        let hudTick = 14; // Update HUD immediately on the very first rAF tick!
        let posterTick = 0;

        // Main-thread watchdog: if WebGPU hangs Chromium's Viz compositor so rAF stops
        // firing while the tab is visible, automatically fall back to WebGL2.
        if (!this._rafWatchdogId && typeof setInterval !== 'undefined') {
            this._rafWatchdogId = setInterval(() => {
                if (typeof document !== 'undefined' && document.hidden) {
                    this._lastRafMs = performance.now();
                    return;
                }
                if (this.decoder?.playing && this.renderer?.backend === 'webgpu' &&
                    (performance.now() - this._lastRafMs) > 3000) {
                    console.warn('[osv-player] rAF stalled under WebGPU, switching to WebGL2...');
                    this._lastRafMs = performance.now();
                    this.renderer.forceWebGl2Fallback().catch(() => {});
                }
            }, 1000);
        }

        const tick = (nowMs) => {
            this._rafId = requestAnimationFrame(tick);
            if (!this.engine || !this.decoder || !this.renderer) return;

            const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - this._lastRafMs) * 0.001));
            this._lastRafMs = nowMs;

            try {
                const { width, height } = this.renderer.resizeToDisplaySize();
                this.renderer.updateAdaptiveVideoFps(nowMs, this._measuredFps, this.decoder.playing);
                const canUpload = this.renderer.canUploadNow(this.decoder.playing);
                const pair = this.decoder.acquireFramePair(canUpload);

                // Pre-warm the next chronological clip before reaching the boundary
                this._maybePrewarmNextClip();

                const uniforms = this.engine.updateUniforms(dtSec, pair.timeUs, width, height);
                const forceBoth = this._dragging || this._keys.size > 0;
                const useAsyncBitmap = this.renderer.backend === 'webgl2' &&
                    this.renderer.uploadMode === 'bitmap' &&
                    this.decoder.mode === 'webcodecs';

                let uploaded = false;
                if (useAsyncBitmap) {
                    // Transfer sole ownership of ready frames into the renderer's off-main-thread
                    // createImageBitmap pipeline when the converter is idle; renderer always closes them.
                    let in0 = null;
                    let in1 = null;
                    if (canUpload && (pair.frame0 || pair.frame1)) {
                        const taken = this.decoder.takeActiveFramesBySlot();
                        in0 = taken.frame0;
                        in1 = taken.frame1;
                    }
                    uploaded = this.renderer.render(uniforms, in0, in1, {
                        playing: this.decoder.playing,
                        forceBoth,
                        isDual: this.decoder.isDual,
                        takeOwnership: true,
                    });
                    if (uploaded) {
                        this._videoFpsFrames++;
                    }
                } else {
                    uploaded = this.renderer.render(uniforms, pair.frame0, pair.frame1, {
                        playing: this.decoder.playing,
                        forceBoth,
                        isDual: this.decoder.isDual,
                    });
                    if (uploaded) {
                        this._videoFpsFrames++;
                        if (this.renderer.consumesVideoFrames) {
                            const taken = this.decoder.takeActiveFrames();
                            this.renderer.scheduleFrameRelease(taken);
                        }
                    }
                }

                // Drive full 0fps off-screen eye standby on WebGL2: engage IMMEDIATELY on
                // startup (zero 2-eye VA-API spike on Frame 0!) and apply a short 350ms
                // hysteresis only right after interactive drag/key rotation stops.
                if (forceBoth) {
                    this._lastInteractiveMs = nowMs;
                }
                if (this.renderer.backend === 'webgl2' && this.decoder.playing && !forceBoth) {
                    const vis = this.renderer.lastVisibleLenses;
                    const wantStandby = (vis && vis.v0 && !vis.v1) ? 1 : ((vis && !vis.v0 && vis.v1) ? 0 : -1);
                    if (wantStandby < 0) {
                        this._standbyCandidate = -1;
                        this._standbyCandidateSince = 0;
                        this.decoder.setStandbyEye(-1);
                    } else if (this._lastInteractiveMs === 0 || (nowMs - this._lastInteractiveMs) >= 350) {
                        this._standbyCandidate = wantStandby;
                        this.decoder.setStandbyEye(wantStandby);
                    }
                } else {
                    this._standbyCandidate = -1;
                    this._standbyCandidateSince = 0;
                    this.decoder.setStandbyEye(-1);
                }

                // Capture a tiny 640x360 backup snapshot on the 2D poster canvas ONCE on first frame,
                // and only rarely (~every 4s) on non-upload rAF ticks so it NEVER stalls texImage2D!
                if (this.$posterCtx && this.$canvas && this.$canvas.width > 0) {
                    const needFirst = !this._hasPosterSnapshot && uploaded;
                    const needRefresh = !uploaded && ++posterTick >= 240;
                    if (needFirst || needRefresh) {
                        posterTick = 0;
                        this._hasPosterSnapshot = true;
                        try {
                            this.$posterCtx.drawImage(this.$canvas, 0, 0, this.$poster.width, this.$poster.height);
                        } catch {}
                    }
                }

                this._fpsFrames++;
                const fpsElapsed = nowMs - this._fpsWindowStartMs;
                if (fpsElapsed >= 500) {
                    this._measuredFps = (this._fpsFrames * 1000) / fpsElapsed;
                    this._measuredVideoFps = (this._videoFpsFrames * 1000) / fpsElapsed;
                    this._fpsWindowStartMs = nowMs;
                    this._fpsFrames = 0;
                    this._videoFpsFrames = 0;
                }

                if (++hudTick >= 15) {
                    hudTick = 0;
                    this._updateHud(pair.timeUs);
                }
            } catch (err) {
                console.warn('[osv-player] Render tick warning:', err);
            }
        };
        this._rafId = requestAnimationFrame(tick);
    }

    _updateHud(localTimeUs) {
        if (!this.engine || !this.decoder || !this.clipInfo) return;
        const totalUs = this._getTotalDurationUs();
        const globalUs = this.timeline
            ? this.timeline.toGlobalUs(this._currentClipIdx, localTimeUs)
            : localTimeUs;
        const forceHours = totalUs >= 3600e6;

        if (!this._isScrubbing) {
            this.$timeCur.textContent = formatTime(globalUs * 1e-6, forceHours);
            this.$timeDur.textContent = formatTime(totalUs * 1e-6, forceHours);
            const frac = Math.max(0, Math.min(1, globalUs / totalUs));
            this.$seek.value = String(Math.round(frac * 10000));
        }

        const cam = this.engine.getCameraInfo();
        if (cam) {
            const dbg = this.decoder.getDebugState();
            if (this.$scrubberBuf && totalUs > 0) {
                const startPct = Math.max(0, Math.min(100, (globalUs / totalUs) * 100));
                const endPct = Math.max(startPct, Math.min(100, ((globalUs + dbg.bufAheadSec * 1e6) / totalUs) * 100));
                this.$scrubberBuf.style.left = `${startPct.toFixed(3)}%`;
                const widthPct = endPct - startPct;
                this.$scrubberBuf.style.width = dbg.bufAheadSec > 0.1
                    ? `max(6px, ${widthPct.toFixed(3)}%)`
                    : '0%';
            }
            const stateTag = dbg.recovering
                ? ' · Recovering...'
                : (dbg.buffering ? ' · Buffering...' : '');
            const gpuTag = this.renderer?.backend === 'webgl2'
                ? (this.renderer.uploadMode === 'bitmap' ? `GL2-${this.renderer.blitRes}` : 'GL2')
                : 'WGPU';
            const modeTag = dbg.singleMux ? ' · 1×HW' : (dbg.standbyEye >= 0 ? ' · 1-eye' : '');
            const netTag = dbg.fetching
                ? (dbg.netMbps >= 1 ? ` · ${dbg.netMbps.toFixed(0)}M↓` : '↓')
                : '';
            const fpsTag = (this.decoder.playing && this._measuredVideoFps > 0 &&
                Math.abs(this._measuredFps - this._measuredVideoFps) >= 6)
                ? `${this._measuredVideoFps.toFixed(0)}v/${this._measuredFps.toFixed(0)}r fps`
                : `${this._measuredFps.toFixed(0)} fps`;
            this.$telemetry.textContent =
                `rev ${this.buildRev} · ${gpuTag}${modeTag} · ${fpsTag} · Q ${dbg.q0}/${dbg.q1} · Buf +${dbg.bufAheadSec.toFixed(1)}s${netTag} · YAW ${cam.yawDeg.toFixed(0)}° · FOV ${cam.hfovDeg.toFixed(0)}°${stateTag}`;
            if (this._drawerOpen) {
                const info = this.clipInfo;
                const gpuDbg = this.renderer?.getDebugGpuState?.() || { avgSyncMs: 0, pendingSyncs: 0, effectiveVideoFps: 60 };
                const totalReqs = this.timeline
                    ? [...this._sourceCache.values()].reduce((a, s) => a + s.totalRequests, 0)
                    : this.source.totalRequests;
                const totalFetched = this.timeline
                    ? [...this._sourceCache.values()].reduce((a, s) => a + s.totalBytesFetched, 0)
                    : this.source.totalBytesFetched;
                const prewarmStr = this._prewarmSlot
                    ? `Ready (Part ${this._prewarmSlot.clipIndex + 1})`
                    : (this._prewarmPromise ? 'Loading...' : 'Standby');
                this.$diagGrid.innerHTML = `
                    <div><span>Build Commit</span><b>${this.buildRev}</b></div>
                    <div><span>Renderer</span><b>${this.renderer?.backendLabel || '-'}</b></div>
                    <div><span>Video / Render</span><b>${this._measuredVideoFps.toFixed(0)} / ${this._measuredFps.toFixed(0)} fps (target ${gpuDbg.effectiveVideoFps})</b></div>
                    <div><span>${this.renderer?.uploadMode === 'bitmap' ? 'Async Bitmap' : 'GPU Sync'}</span><b>${gpuDbg.avgSyncMs.toFixed(1)} ms (${gpuDbg.pendingSyncs} in-flight)</b></div>
                    <div><span>Codec</span><b>${info.video0Codec || '-'}</b></div>
                    <div><span>Queues</span><b>out ${dbg.q0}/${dbg.q1} · hw ${dbg.d0}/${dbg.d1}</b></div>
                    ${dbg.lastErr ? `<div><span>Last Error</span><b>${dbg.lastErr}</b></div>` : ''}
                    <div><span>Audio</span><b>${info.audioCodec || 'None'} (${info.audioSampleRate || 0} Hz)</b></div>
                    <div><span>Calibration</span><b>${info.hasCalibration ? `Embedded Slot ${info.calibrationSlot}` : 'Nominal'}</b></div>
                    <div><span>IMU Quats</span><b>${cam.imuSamples}</b></div>
                    <div><span>CORS 206 I/O</span><b>${totalReqs} req · ${formatBytes(totalFetched)}${dbg.netMbps >= 1 ? ` · ${dbg.netMbps.toFixed(0)} Mbps` : ''}</b></div>
                    <div><span>RAM Cache</span><b>${formatBytes(this.source?.cachedBytes || 0)} / ${formatBytes(this.source?.maxCacheBytes || 0)}</b></div>
                    ${this.timeline ? `<div><span>Concat Stream</span><b>${this.timeline.clips.length} clips · ${formatBytes(this.timeline.totalSizeBytes)}</b></div>` : ''}
                    ${this.timeline ? `<div><span>Next Clip Buffer</span><b>${prewarmStr}</b></div>` : ''}
                    <div><span>Dropped</span><b>${info.droppedFrames} file / ${this.decoder.droppedFrames} gpu</b></div>
                `;
            }
        }
    }
}

if (!customElements.get('osv-player')) {
    customElements.define('osv-player', OsvPlayerElement);
}
