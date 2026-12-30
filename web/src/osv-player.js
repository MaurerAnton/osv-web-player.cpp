// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Drop-in <osv-player> HTML Web Component for streaming and interactively playing
// raw DJI Osmo 360 / Osmo 360 II 8K 60fps 10-bit .OSV files on any static website.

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

function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const tenths = Math.floor((sec - Math.floor(sec)) * 10);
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
        return ['src', 'lrf', 'stab', 'preset', 'hdr'];
    }

    constructor() {
        super();
        this.engine = null;
        this.source = null;
        this.decoder = null;
        this.renderer = null;
        this.clipInfo = null;
        this._rafId = 0;
        this._lastRafMs = 0;
        this._fpsAcc = 0;
        this._fpsFrames = 0;
        this._measuredFps = 0;
        this._activeSourceMode = 'osv'; // 'osv' | 'lrf' | 'local'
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
    }

    connectedCallback() {
        if (!this._uiBuilt) {
            this._buildDom();
            this._bindEvents();
            this._uiBuilt = true;
        }
        const src = this.getAttribute('src');
        if (src) {
            this.loadUrl(src).catch((e) => this._showError(e));
        }
    }

    disconnectedCallback() {
        this._teardownPlayback();
        if (this.renderer) {
            this.renderer.dispose();
            this.renderer = null;
        }
    }

    attributeChangedCallback(name, oldVal, newVal) {
        if (!this._uiBuilt || oldVal === newVal) return;
        if (name === 'src' && newVal) {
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
                        <button type="button" class="osv-btn osv-btn-accent" data-action="open-file">Open Local .OSV</button>
                        <button type="button" class="osv-btn" data-action="try-lrf" hidden>Switch to .LRF Proxy</button>
                    </div>
                </div>

                <div class="osv-topbar">
                    <div class="osv-brand-group">
                        <span class="osv-badge osv-badge-primary" data-el="camera-badge">OSV 360</span>
                        <span class="osv-badge" data-el="spec-badge">Waiting for clip</span>
                        <span class="osv-badge osv-badge-gpu" data-el="gpu-badge">GPU</span>
                    </div>
                    <div class="osv-top-actions">
                        <span class="osv-telemetry-pill" data-el="telemetry-pill">YAW 0° · PITCH 0° · FOV 112°</span>
                        <button type="button" class="osv-btn" data-action="toggle-quality" hidden>8K OSV</button>
                        <button type="button" class="osv-btn" data-action="open-file" title="Open local .OSV or .LRF file">Open .OSV</button>
                        <button type="button" class="osv-btn" data-action="toggle-drawer" title="Optics, Color & Calibration">Optics &amp; Color</button>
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
                                    <option value="3">D-Log M Raw Passthrough</option>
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
                            <div class="osv-diag-grid" data-el="diag-grid">No clip loaded.</div>
                        </section>
                    </div>
                </aside>

                <div class="osv-controls">
                    <div class="osv-scrubber-row">
                        <span class="osv-time" data-el="time-cur">00:00.0</span>
                        <input type="range" class="osv-scrubber" min="0" max="1000" step="1" value="0" data-ctrl="seek" aria-label="Seek timeline">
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
        this.$timeCur = this.querySelector('[data-el="time-cur"]');
        this.$timeDur = this.querySelector('[data-el="time-dur"]');
        this.$cameraBadge = this.querySelector('[data-el="camera-badge"]');
        this.$specBadge = this.querySelector('[data-el="spec-badge"]');
        this.$gpuBadge = this.querySelector('[data-el="gpu-badge"]');
        this.$telemetry = this.querySelector('[data-el="telemetry-pill"]');
        this.$diagGrid = this.querySelector('[data-el="diag-grid"]');
    }

    _bindEvents() {
        // Pointer drag + multi-touch pinch zoom -> forwarded straight to C++ WASM VirtualCamera
        this.$canvas.addEventListener('pointerdown', (e) => {
            this.$canvas.setPointerCapture(e.pointerId);
            this._activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
            if (this._activePointers.size === 1) {
                this._dragging = true;
                this._lastPtrX = e.clientX;
                this._lastPtrY = e.clientY;
                this.$canvas.classList.add('is-dragging');
            } else if (this._activePointers.size === 2) {
                this._dragging = false;
                const pts = [...this._activePointers.values()];
                this._pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
            }
            this.$stage.focus({ preventScroll: true });
        });

        this.$canvas.addEventListener('pointermove', (e) => {
            if (!this._activePointers.has(e.pointerId)) return;
            this._activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
            if (this._activePointers.size === 2 && this.engine) {
                const pts = [...this._activePointers.values()];
                const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
                if (this._pinchDist > 0) {
                    const delta = (this._pinchDist - dist) * 0.25;
                    this.engine.zoomDelta(delta);
                }
                this._pinchDist = dist;
                return;
            }
            if (!this._dragging || !this.engine) return;
            const dx = e.clientX - this._lastPtrX;
            const dy = e.clientY - this._lastPtrY;
            this._lastPtrX = e.clientX;
            this._lastPtrY = e.clientY;
            this.engine.pointerDrag(dx, dy, this.$canvas.clientWidth || 1280, this.$canvas.clientHeight || 720);
        });

        const endPointer = (e) => {
            this._activePointers.delete(e.pointerId);
            if (this._activePointers.size < 2) this._pinchDist = 0;
            if (this._dragging && this._activePointers.size === 0) {
                this._dragging = false;
                this.$canvas.classList.remove('is-dragging');
                this.engine?.pointerUp();
            }
        };
        this.$canvas.addEventListener('pointerup', endPointer);
        this.$canvas.addEventListener('pointercancel', endPointer);

        this.$canvas.addEventListener('wheel', (e) => {
            if (!this.engine) return;
            e.preventDefault();
            this.engine.zoomDelta(e.deltaY * 0.06);
        }, { passive: false });

        this.$canvas.addEventListener('dblclick', () => {
            if (this.engine) {
                this.engine.setCameraAngles(0, 0, 0);
                this.setPreset('wide');
            }
        });

        // Drag & drop local .OSV / .LRF files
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

        // Delegated action buttons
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
                    if (this.decoder) {
                        this.decoder.setMuted(!this.decoder.muted);
                        this._syncMuteButton();
                    }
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
            }
        });

        // Controls & sliders
        this.$seek.addEventListener('input', () => {
            if (!this.decoder) return;
            const frac = Number(this.$seek.value) / 1000;
            this.decoder.seek(frac * this.decoder.durationUs);
        });

        const bindCtrl = (name, fn) => {
            const el = this.querySelector(`[data-ctrl="${name}"]`);
            if (!el) return;
            el.addEventListener('input', () => fn(el));
            el.addEventListener('change', () => fn(el));
        };

        bindCtrl('stab', (el) => this.setStabMode(el.value));
        bindCtrl('rate', (el) => this.decoder?.setPlaybackRate(Number(el.value)));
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
        bindCtrl('color-in', (el) => this.engine?.setColorInput(Number(el.value)));
        bindCtrl('color-out', (el) => this.engine?.setColorOutput(Number(el.value)));
        bindCtrl('ev', (el) => {
            const v = Number(el.value);
            this.engine?.setExposureEv(v);
            this.querySelector('[data-val="ev"]').textContent = `${v >= 0 ? '+' : ''}${v.toFixed(1)} EV`;
        });
        bindCtrl('sat', (el) => {
            const v = Number(el.value);
            this.engine?.setSaturation(v);
            this.querySelector('[data-val="sat"]').textContent = v.toFixed(2);
        });
        bindCtrl('cal-slot', (el) => this.engine?.setCalibrationSlot(Number(el.value)));
        bindCtrl('lens-guard', (el) => this.engine?.setLensProtector(Number(el.value)));
        bindCtrl('feather', (el) => {
            const v = Number(el.value);
            this.engine?.setSeamFeather(v);
            this.querySelector('[data-val="feather"]').textContent = `${v.toFixed(1)}°`;
        });
        bindCtrl('bias', (el) => {
            const v = Number(el.value);
            this.engine?.setSeamBias(v);
            this.querySelector('[data-val="bias"]').textContent = `${v >= 0 ? '+' : ''}${v.toFixed(1)}°`;
        });
        const updateDbg = () => {
            const seam = this.querySelector('[data-ctrl="dbg-seam"]').checked;
            const grid = this.querySelector('[data-ctrl="dbg-grid"]').checked;
            this.engine?.setDebugFlags(seam, grid);
        };
        bindCtrl('dbg-seam', updateDbg);
        bindCtrl('dbg-grid', updateDbg);

        // Keyboard navigation (Space, WASD, Arrows, Q/E roll, +/- zoom, F fullscreen, R reset, H HUD)
        this.$stage.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
            const k = e.key.toLowerCase();
            if (k === ' ') { e.preventDefault(); this.togglePlay(); return; }
            if (k === 'f') { e.preventDefault(); document.fullscreenElement ? document.exitFullscreen() : this.$stage.requestFullscreen?.(); return; }
            if (k === 'm') { if (this.decoder) { this.decoder.setMuted(!this.decoder.muted); this._syncMuteButton(); } return; }
            if (k === 'r') { this.engine?.setCameraAngles(0, 0, 0); this.setPreset('wide'); return; }
            if (k === 'h') { this._hudVisible = !this._hudVisible; this.$stage.classList.toggle('hud-hidden', !this._hudVisible); return; }
            if (k === ',') { this.decoder?.stepFrame(-1); this._syncPlayButton(); return; }
            if (k === '.') { this.decoder?.stepFrame(1); this._syncPlayButton(); return; }
            if (k === 'arrowleft') { this.decoder?.seek(this.decoder.getCurrentTimeUs() - 2e6); return; }
            if (k === 'arrowright') { this.decoder?.seek(this.decoder.getCurrentTimeUs() + 2e6); return; }
            const presetKeys = ['1', '2', '3', '4', '5', '6', '7'];
            const pIdx = presetKeys.indexOf(k);
            if (pIdx >= 0) {
                const names = Object.keys(PRESET_NAME_MAP);
                this.setPreset(names[pIdx]);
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

    async loadUrl(url) {
        this._activeSourceMode = (url === this.getAttribute('lrf')) ? 'lrf' : 'osv';
        const src = new HttpRangeSource(url);
        await this._loadSource(src, url);
    }

    async loadFile(file) {
        this._activeSourceMode = 'local';
        const src = new FileByteSource(file);
        await this._loadSource(src, file.name);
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

    async _loadSource(source, label) {
        const token = ++this._loadToken;
        this._teardownPlayback();
        this.$error.hidden = true;
        this._setStatus(`Probing ${label}...`);

        const { wasmUrl, shaderBase } = this._resolveAssetUrls();

        // 1. Initialize WebGPU / WebGL2 GPU renderer once
        if (!this.renderer) {
            this.renderer = new OsvGpuRenderer(this.$canvas, shaderBase);
            const preferHdr = (this.getAttribute('hdr') || 'auto') !== 'sdr';
            await this.renderer.init(preferHdr);
            this.$gpuBadge.textContent = this.renderer.backendLabel;
        }

        // 2. Open byte source (HTTP Range probe or local File.slice)
        const totalSize = await source.open();
        if (token !== this._loadToken) return;
        this.source = source;

        // 3. Instantiate freestanding C++23 WASM PlayerEngine
        this._setStatus('Parsing .OSV container & calibration in C++ WASM...');
        const engine = await OsvWasmEngine.create(wasmUrl, totalSize);
        if (token !== this._loadToken) {
            engine.destroy();
            return;
        }
        this.engine = engine;

        // 4. Drive C++ streaming ISOBMFF + camd + djmd initialization via Range requests
        let guard = 0;
        while (engine.phase() !== OsvPhase.READY && engine.phase() !== OsvPhase.ERROR && guard++ < 24) {
            const req = engine.nextInitRequest();
            if (!req) break;
            const bytes = await source.read(req.offset, req.length);
            if (token !== this._loadToken) return;
            if (!engine.feedInitChunk(req.offset, bytes)) {
                throw new Error(engine.errorMessage() || 'Failed to parse OSV container');
            }
        }
        if (engine.phase() !== OsvPhase.READY) {
            throw new Error(engine.errorMessage() || 'OSV container failed to initialize');
        }

        const info = engine.getClipInfo();
        this.clipInfo = info;

        // 5. Apply initial attributes (preset, stabilization, HDR output)
        const initStab = this.getAttribute('stab') || 'horizon';
        const initPreset = this.getAttribute('preset') || 'wide';
        const hdrAttr = this.getAttribute('hdr') || 'auto';
        this.setStabMode(initStab);
        this.setPreset(initPreset, true);
        if (hdrAttr === 'hdr' || (hdrAttr === 'auto' && this.renderer.hdrActive)) {
            engine.setColorOutput(OsvColorOutput.HDR_EXTENDED);
            this.querySelector('[data-ctrl="color-out"]').value = '2';
        } else if (hdrAttr === 'passthrough') {
            engine.setColorOutput(OsvColorOutput.PASSTHROUGH);
            this.querySelector('[data-ctrl="color-out"]').value = '3';
        }

        // Update top badges & quality switcher
        const camTitle = info.productName || 'DJI 360';
        const resLabel = info.layout === OsvLayout.DUAL_TRACK_OSV
            ? `${info.videoWidth * 2}×${info.videoHeight} (${info.videoWidth}² ×2)`
            : `${info.videoWidth}×${info.videoHeight}`;
        this.$cameraBadge.textContent = camTitle;
        this.$specBadge.textContent = `${resLabel} · ${info.nominalFps.toFixed(0)}fps · ${info.bitDepth}-bit · ${colorModeLabel(info.colorMode)}`;
        this.$timeDur.textContent = formatTime(info.durationUs * 1e-6);

        const hasLrf = Boolean(this.getAttribute('lrf'));
        this.$qualityBtn.hidden = !hasLrf || this._activeSourceMode === 'local';
        this.$qualityBtn.textContent = this._activeSourceMode === 'lrf' ? 'LRF Proxy' : 'Native OSV';
        this.$tryLrfBtn.hidden = !hasLrf || this._activeSourceMode === 'lrf';

        // 6. Initialize dual hardware WebCodecs / MSE decoder pipeline
        this._setStatus(`Configuring ${info.video0Codec || 'HEVC'} hardware decoder...`);
        const decoder = new OsvDecoderPipeline(engine, source, info, {
            onError: (err) => this._showError(err),
        });
        decoder.loop = this.getAttribute('loop') !== 'false';
        decoder.setMuted(this.getAttribute('muted') !== 'false');
        await decoder.init();
        if (token !== this._loadToken) {
            decoder.dispose();
            return;
        }
        this.decoder = decoder;
        this.$gpuBadge.textContent = `${this.renderer.backendLabel} · ${decoder.hwAccelLabel}`;
        this._syncMuteButton();
        this._hideStatus();

        if (this.hasAttribute('autoplay')) {
            this.play();
        }
        this._syncPlayButton();
        this._startRenderLoop();
    }

    _teardownPlayback() {
        if (this._rafId) {
            cancelAnimationFrame(this._rafId);
            this._rafId = 0;
        }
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
    }

    play() {
        this.decoder?.play();
        this._syncPlayButton();
    }

    pause() {
        this.decoder?.pause();
        this._syncPlayButton();
    }

    togglePlay() {
        if (!this.decoder) return;
        if (this.decoder.playing) this.pause();
        else this.play();
    }

    seek(seconds) {
        this.decoder?.seek(seconds * 1e6);
    }

    setPreset(name, immediate = false) {
        const key = String(name || 'wide').toLowerCase();
        const id = PRESET_NAME_MAP[key] ?? OsvPreset.WIDE;
        this.engine?.applyPreset(id, immediate);
        this.querySelectorAll('[data-preset]').forEach((b) => {
            b.classList.toggle('is-active', b.dataset.preset === key);
        });
    }

    setStabMode(name) {
        const key = String(name || 'horizon').toLowerCase();
        const id = STAB_NAME_MAP[key] ?? OsvStabMode.HORIZON_LOCK;
        this.engine?.setStabMode(id);
        const sel = this.querySelector('[data-ctrl="stab"]');
        if (sel) sel.value = key;
    }

    _syncPlayButton() {
        this.$playBtn.textContent = this.decoder?.playing ? '⏸' : '▶';
    }

    _syncMuteButton() {
        this.$muteBtn.textContent = this.decoder?.muted ? '🔇' : '🔊';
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
        this.$errorMsg.textContent = err?.message || String(err);
        this.$error.hidden = false;
    }

    _startRenderLoop() {
        this._lastRafMs = performance.now();
        let hudTick = 0;

        const tick = (nowMs) => {
            this._rafId = requestAnimationFrame(tick);
            if (!this.engine || !this.decoder || !this.renderer) return;

            const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - this._lastRafMs) * 0.001));
            this._lastRafMs = nowMs;

            const { width, height } = this.renderer.resizeToDisplaySize();
            const pair = this.decoder.acquireFramePair();

            // Single C++ WASM call advances camera physics + 1kHz IMU stabilizer + packs 400B uniforms
            const uniforms = this.engine.updateUniforms(dtSec, pair.timeUs, width, height);

            if (pair.frame0) {
                this.renderer.render(uniforms, pair.frame0, pair.frame1);
            }

            // Update FPS & lightweight HUD readouts ~10x/sec
            this._fpsAcc += dtSec;
            this._fpsFrames++;
            if (this._fpsAcc >= 0.5) {
                this._measuredFps = this._fpsFrames / this._fpsAcc;
                this._fpsAcc = 0;
                this._fpsFrames = 0;
            }

            if (++hudTick >= 5) {
                hudTick = 0;
                this._updateHud(pair.timeUs);
            }
        };
        this._rafId = requestAnimationFrame(tick);
    }

    _updateHud(timeUs) {
        if (!this.engine || !this.decoder || !this.clipInfo) return;
        const sec = timeUs * 1e-6;
        this.$timeCur.textContent = formatTime(sec);
        const frac = Math.max(0, Math.min(1, timeUs / this.decoder.durationUs));
        if (document.activeElement !== this.$seek) {
            this.$seek.value = String(Math.round(frac * 1000));
        }

        const cam = this.engine.getCameraInfo();
        if (cam) {
            this.$telemetry.textContent =
                `YAW ${cam.yawDeg.toFixed(0)}° · PITCH ${cam.pitchDeg.toFixed(0)}° · FOV ${cam.hfovDeg.toFixed(0)}° · ${this._measuredFps.toFixed(0)} fps`;
            if (this._drawerOpen) {
                const info = this.clipInfo;
                this.$diagGrid.innerHTML = `
                    <div><span>Codec</span><b>${info.video0Codec || '-'}</b></div>
                    <div><span>Audio</span><b>${info.audioCodec || 'None'} (${info.audioSampleRate || 0} Hz)</b></div>
                    <div><span>Calibration</span><b>${info.hasCalibration ? `Embedded Slot ${info.calibrationSlot}` : 'Nominal'}</b></div>
                    <div><span>IMU Quats</span><b>${cam.imuSamples}</b></div>
                    <div><span>Range I/O</span><b>${this.source.totalRequests} req · ${formatBytes(this.source.totalBytesFetched)}</b></div>
                    <div><span>Dropped</span><b>${info.droppedFrames} file / ${this.decoder.droppedFrames} gpu</b></div>
                `;
            }
        }
    }
}

if (!customElements.get('osv-player')) {
    customElements.define('osv-player', OsvPlayerElement);
}
