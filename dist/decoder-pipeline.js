// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// VRAM-bounded dual-stream 10-bit HEVC WebCodecs decoder pipeline + AAC audio
// clock sync + CPU-RAM GOP chunk buffer + background prefetch + automatic
// decoder stall/GPU-reset self-healing + MSE fMP4 fallback.

import { OsvLayout } from './wasm-bridge.js';

function buildCodecCandidates(codec) {
    if (!codec) return [];
    const list = [codec];
    if (codec.startsWith('hvc1.') || codec.startsWith('hev1.')) {
        if (codec.endsWith('.0')) {
            list.push(codec.slice(0, -2));
            list.push(codec.slice(0, -2) + '.B0');
            list.push(codec.slice(0, -2) + '.90');
        } else {
            list.push(codec + '.0');
            list.push(codec + '.B0');
        }
        if (codec.includes('.H')) {
            list.push(codec.replace('.H', '.L'));
            list.push(codec.replace('.H', '.L').replace(/\.0$/, '.B0'));
        }
    }
    return [...new Set(list)];
}

export class OsvDecoderPipeline {
    /**
     * @param {import('./wasm-bridge.js').OsvWasmEngine} engine
     * @param {import('./range-source.js').HttpRangeSource | import('./range-source.js').FileByteSource} source
     * @param {object} clipInfo
     * @param {object} callbacks
     */
    constructor(engine, source, clipInfo, callbacks = {}) {
        this.engine = engine;
        this.source = source;
        this.clipInfo = clipInfo;
        this.cb = callbacks;

        this.isDual = clipInfo.layout === OsvLayout.DUAL_TRACK_OSV;
        this.hasAudio = clipInfo.totalAudioSamples > 0 && Boolean(clipInfo.audioCodec);
        this.hasDjmd = clipInfo.totalDjmdSamples > 0;

        this.mode = 'webcodecs'; // 'webcodecs' | 'mse'
        this.hwAccelLabel = 'WebCodecs HW';

        // Playback clock state
        this.playing = false;
        this.loop = true;
        this.playbackRate = 1.0;
        this.currentTimeUs = 0;
        this.durationUs = Math.max(clipInfo.durationUs, 1);
        this._clockPerfOrigin = 0;
        this._clockMediaOriginUs = 0;
        this._lastClockTickMs = 0;
        this._endedFired = false;
        this.engine.onSeek?.(clampedUs);

        // WebCodecs decoders & strictly VRAM-bounded frame queues
        // CRITICAL for Intel Xe / VA-API & integrated GPUs:
        // Each 3840x3840 10-bit P010 VideoFrame consumes ~44 MiB of DMA-BUF / VRAM!
        // Keep <= 3 frames in-flight in each decoder and <= 3 queued frames per lens
        // (~8-10 surfaces total) while keeping GOP network buffers in cheap CPU RAM.
        const isHighRes = clipInfo.videoWidth >= 3000;
        this.maxInFlight = isHighRes ? 2 : 6;
        this.maxQueueDepth = isHighRes ? 2 : 8;
        this.hardQueueCap = isHighRes ? 4 : 14;

        const fps = clipInfo.nominalFps || 30;
        this.networkBatchFrames = isHighRes
            ? Math.max(15, Math.min(30, Math.round(fps * 0.5)))
            : Math.max(15, Math.min(60, Math.round(fps)));

        this.dec0 = null;
        this.dec1 = null;
        this.audioDec = null;
        /** @type {VideoFrame[]} */
        this.queue0 = [];
        /** @type {VideoFrame[]} */
        this.queue1 = [];
        /** @type {VideoFrame | null} */
        this.activeFrame0 = null;
        /** @type {VideoFrame | null} */
        this.activeFrame1 = null;
        this.activePtsUs = -1;
        this._hasDeliveredFrame = false;

        // CPU-RAM active GOP chunk cache (decouples HTTP 206 fetches from VRAM decode pacing)
        /** @type {{ startIdx: number, endIdx: number, offset: number, buf: Uint8Array, audioStart: number, audioCount: number } | null} */
        this._activeChunk = null;
        this._fetchingChunk = false;
        this._fetchSeq = 0;
        this.nextSampleIdx = 0;
        this.nextAudioIdx = 0;

        this._seekEpoch = 0;
        this._abort = null;
        this._disposed = false;
        this._skipBeforeUs = 0;
        this._loopSeeking = false;
        this._needsKey0 = true;
        this._needsKey1 = true;
        this._lastFedIdx0 = -1;
        this._lastFedIdx1 = -1;
        this._flushed = false;

        // Self-healing watchdog & progressive fallback state
        this._lastProgressPerfMs = performance.now();
        this._recovering = false;
        this._recoveryCount = 0;
        this._bufferingSinceMs = 0;
        this._pendingSeekTarget = false;
        this._inInit = false;
        this._configTiers = [];
        this._tierIdx = 0;
        this._lastDecoderError = '';
        this._gpuContextLost = false;
        this._standbyEye = -1; // -1 = both eyes 60fps; 0 or 1 = off-screen eye keyframe-only (2fps)
        this.isBuffering = false;

        // Single-decoder time-multiplexed 360 fallback (engages automatically when
        // the GPU/VA-API driver only permits ONE 4K 10-bit HEVC session at a time)
        this.singleMux = false;
        this.muxRes = 1280; // Exact 1/3 of 3840x3840 (~6.25 MiB/eye ImageBitmap, zero VA-API surfaces held)
        this._muxBusy = false;
        this._muxTargetTrack = 0;
        this._muxOutList = null;
        this._muxPendingBitmaps = 0;
        this._muxEpoch = 0;
        this._tsMap = new WeakMap();

        // Web Audio scheduler
        this.audioCtx = null;
        this.gainNode = null;
        this.muted = true;
        this.volume = 0.85;
        this._nextAudioPlayTime = 0;
        this._activeAudioNodes = new Set();

        // MSE fallback elements
        this.mseVideo0 = null;
        this.mseVideo1 = null;
        this.mseUrls = [];
        this.mseAudio = null;

        // Stats
        this.decodedFrames = 0;
        this.droppedFrames = 0;

        // Continuously chain RAM prefetch completions independent of rAF framerate
        this._onPrefetchDone = () => {
            if (!this._disposed && !this._gpuContextLost && !this._inInit) {
                this._pumpNetworkPrefetch();
            }
        };
        if (this.source && 'onPrefetchDone' in this.source) {
            this.source.onPrefetchDone = this._onPrefetchDone;
        }
    }

    isFirstFrameReady() {
        if (this.mode === 'mse') {
            return Boolean(this.mseVideo0 && this.mseVideo0.readyState >= 2);
        }
        return this._hasDeliveredFrame || Boolean(this.activeFrame0 && (!this.isDual || this.activeFrame1));
    }

    /**
     * Release currently active VideoFrames immediately.
     */
    releaseActiveFrames() {
        if (this.activeFrame0) { try { this.activeFrame0.close(); } catch {} this.activeFrame0 = null; }
        if (this.activeFrame1) { try { this.activeFrame1.close(); } catch {} this.activeFrame1 = null; }
    }

    /**
     * Detach active VideoFrames without closing yet so the GPU renderer can close
     * them right after its upload fence signals (zero VA-API lifetime race).
     */
    takeActiveFrames() {
        const out = [];
        if (this.activeFrame0) { out.push(this.activeFrame0); this.activeFrame0 = null; }
        if (this.activeFrame1) { out.push(this.activeFrame1); this.activeFrame1 = null; }
        return out;
    }

    /**
     * Detach active VideoFrames preserving lens slot identity (0 vs 1) and exact presentation
     * timestamps for phase-locked async off-main-thread createImageBitmap ownership transfer.
     */
    takeActiveFramesBySlot() {
        const frame0 = this.activeFrame0;
        const frame1 = this.isDual ? this.activeFrame1 : null;
        const pts0 = frame0 ? this._frameTs(frame0) : -1;
        const pts1 = frame1 ? this._frameTs(frame1) : -1;
        this.activeFrame0 = null;
        this.activeFrame1 = null;
        return { frame0, frame1, pts0, pts1 };
    }

    /**
     * Put a completely off-screen fisheye hemisphere into 0fps standby (skipping even
     * keyframes while off-screen), eliminating dual VA-API 0.5s IDR spikes completely.
     * Waking back up cleanly latches onto the next IDR (<= 0.5s) with zero artifacts.
     * @param {-1 | 0 | 1} eye
     */
    setStandbyEye(eye) {
        if (!this.isDual || this.singleMux || this.mode !== 'webcodecs') {
            this._standbyEye = -1;
            return;
        }
        const next = (eye === 0 || eye === 1) ? eye : -1;
        if (next === this._standbyEye) return;
        this._standbyEye = next;
        if (next === 0) {
            while (this.queue0.length) this.queue0.shift().close();
            this._needsKey0 = true;
            this._lastFedIdx0 = -1;
        } else if (next === 1) {
            while (this.queue1.length) this.queue1.shift().close();
            this._needsKey1 = true;
            this._lastFedIdx1 = -1;
        }
    }

    _frameTs(f) {
        if (!f) return 0;
        const mapped = this._tsMap.get(f);
        return mapped !== undefined ? mapped : (f.timestamp || 0);
    }

    getBufferedAheadSec() {
        const total = this.clipInfo.totalVideoSamples;
        if (this.mode === 'mse' || !total || typeof this.source.isRangeCached !== 'function') {
            return 0;
        }
        const fps = this.clipInfo.nominalFps || 30;
        let cursor = this.nextSampleIdx;
        if (this._activeChunk && this._activeChunk.endIdx > cursor) {
            cursor = this._activeChunk.endIdx;
        }
        const maxLook = 160; // Up to ~80s lookahead for 1-2 GiB RAM buffers
        for (let i = 0; i < maxLook && cursor < total; i++) {
            const batch = Math.min(this.networkBatchFrames, total - cursor);
            const plan = this.engine.planGopRange(cursor, batch);
            if (!plan || plan.length <= 0 || !this.source.isRangeCached(plan.offset, plan.length)) {
                break;
            }
            cursor += batch;
        }
        const bufferedUs = (cursor / fps) * 1e6;
        return Math.max(0, (bufferedUs - this.currentTimeUs) * 1e-6);
    }

    /**
     * Continuously fill up to ~78% of the HTTP Range RAM cache ahead of playback
     * (leaving ~22% behind the playhead for instant rewind) with up to 3 concurrent
     * HTTP 206 streams — zero GPU VRAM / VA-API impact.
     */
    _pumpNetworkPrefetch() {
        if (this._disposed || typeof this.source.prefetch !== 'function') return;
        const total = this.clipInfo.totalVideoSamples;
        if (this.nextSampleIdx >= total) return;
        // Keep startup smooth on power-limited laptops: 1 prefetch stream while the first
        // few frames kick off, then 2 concurrent streams to steadily fill 512 MiB RAM cache
        // (~180-220 Mbps) without starving the decoder with a 3-stream TLS CPU spike!
        const maxConcurrent = this.decodedFrames < 6 ? 1 : 2;
        if ((this.source.inFlightCount || 0) >= maxConcurrent) return;

        let cursor = this.nextSampleIdx;
        if (this._activeChunk && this._activeChunk.endIdx > cursor) {
            cursor = this._activeChunk.endIdx;
        }
        const maxCache = this.source.maxCacheBytes || (512 * 1024 * 1024);
        const budgetBytes = Math.floor(maxCache * 0.72);
        let plannedBytes = 0;
        const maxChunks = 160;

        for (let look = 0; look < maxChunks && cursor < total; look++) {
            const nb = Math.min(this.networkBatchFrames, total - cursor);
            const np = this.engine.planGopRange(cursor, nb);
            if (!np || np.length <= 0 || np.length > 48 * 1024 * 1024) break;
            if (plannedBytes + np.length > budgetBytes) break;
            plannedBytes += np.length;

            if (typeof this.source.isRangeCached !== 'function' || !this.source.isRangeCached(np.offset, np.length)) {
                if ((this.source.inFlightCount || 0) >= maxConcurrent) break;
                this.source.prefetch(np.offset, np.length);
            }
            cursor += nb;
        }
    }

    getDebugState() {
        return {
            q0: this.queue0.length,
            q1: this.isDual ? this.queue1.length : 0,
            d0: this.dec0?.decodeQueueSize ?? -1,
            d1: (!this.singleMux && this.isDual) ? (this.dec1?.decodeQueueSize ?? -1) : 0,
            fetching: this._fetchingChunk || this._muxBusy || (this.source.inFlightCount || 0) > 0,
            buffering: this.isBuffering,
            recovering: this._recovering || this._gpuContextLost,
            singleMux: this.singleMux,
            standbyEye: this._standbyEye,
            bufAheadSec: this.getBufferedAheadSec(),
            netMbps: typeof this.source.getThroughputMbps === 'function' ? this.source.getThroughputMbps() : 0,
            lastErr: this._lastDecoderError,
            nextIdx: this.nextSampleIdx,
            total: this.clipInfo.totalVideoSamples,
        };
    }

    /**
     * Staggered hardware probe: initialize dec0 first on Frame 0, then dec1.
     * Avoids libva concurrent-context race conditions and detects single-session
     * VA-API limits so we can transparently engage single-decoder 360 mux mode.
     */
    async _probeDualOrSingleDecoder(initialSeekUs) {
        // Test whether dec0 works alone first
        this._seekEpoch++;
        const epoch = this._seekEpoch;
        if (this._abort) this._abort.abort();
        this.source.cancelPrefetches?.();
        this._abort = new AbortController();
        this._standbyEye = -1;
        this._clearQueues();
        this._activeChunk = null;
        this._fetchingChunk = false;

        const clampedUs = Math.max(0, Math.min(initialSeekUs, Math.max(0, this.durationUs - 1000)));
        const targetIdx = this.engine.findSampleAtUs(0, clampedUs);
        let syncIdx = this.engine.findSyncBefore(0, targetIdx);
        if (this.isDual) {
            syncIdx = Math.min(syncIdx, this.engine.findSyncBefore(1, targetIdx));
        }
        this.nextSampleIdx = syncIdx;
        this._skipBeforeUs = Math.max(0, clampedUs - 40000);

        await this._ensureChunkLoaded(epoch);
        if (this._disposed || epoch !== this._seekEpoch || !this._activeChunk) {
            return { dec0Ok: false, dec1Ok: false };
        }
        const chunk = this._activeChunk;
        const sliceFor = (sample) => {
            if (!sample || sample.size === 0) return null;
            if (sample.offset < chunk.offset || (sample.offset + sample.size) > (chunk.offset + chunk.buf.byteLength)) return null;
            const rel = sample.offset - chunk.offset;
            return chunk.buf.subarray(rel, rel + sample.size);
        };

        // 1) Open dec0 alone and verify it actually decodes Frame 0
        this._closeDecoders();
        let dec0GotFrame = false;
        let dec0Err = '';
        this.dec0 = new VideoDecoder({
            output: (frame) => {
                dec0GotFrame = true;
                frame.close();
            },
            error: (err) => {
                dec0Err = `dec0: ${err?.name || 'Error'}: ${err?.message || err}`;
                this._lastDecoderError = dec0Err;
            },
        });
        try {
            this.dec0.configure(this._cfg0);
            const s0 = this.engine.getSample(0, syncIdx);
            const b0 = sliceFor(s0);
            if (s0 && b0) {
                this.dec0.decode(new EncodedVideoChunk({
                    type: 'key',
                    timestamp: Math.round(s0.ptsUs),
                    duration: Math.round(s0.durUs),
                    data: b0,
                }));
                await this.dec0.flush();
            }
        } catch (err) {
            dec0Err = dec0Err || `dec0: ${err?.message || err}`;
            this._lastDecoderError = dec0Err;
        }
        const dec0Ok = dec0GotFrame && !dec0Err && this.dec0?.state === 'configured';
        if (!dec0Ok || !this.isDual) {
            this._closeDecoders();
            return { dec0Ok, dec1Ok: !this.isDual };
        }

        // 2) With dec0 ALREADY live and settled (staggered!), test opening dec1 concurrently
        let dec1GotFrame = false;
        let dec1Err = '';
        this.dec1 = new VideoDecoder({
            output: (frame) => {
                dec1GotFrame = true;
                frame.close();
            },
            error: (err) => {
                dec1Err = `dec1: ${err?.name || 'Error'}: ${err?.message || err}`;
                this._lastDecoderError = dec1Err;
            },
        });
        try {
            this.dec1.configure(this._cfg1);
            const s1 = this.engine.getSample(1, syncIdx);
            const b1 = sliceFor(s1);
            if (s1 && b1) {
                this.dec1.decode(new EncodedVideoChunk({
                    type: 'key',
                    timestamp: Math.round(s1.ptsUs),
                    duration: Math.round(s1.durUs),
                    data: b1,
                }));
                await this.dec1.flush();
            }
        } catch (err) {
            dec1Err = dec1Err || `dec1: ${err?.message || err}`;
            this._lastDecoderError = dec1Err;
        }
        const dec1Ok = dec1GotFrame && !dec1Err && this.dec1?.state === 'configured';
        this._closeDecoders();
        await new Promise((r) => setTimeout(r, 80));
        return { dec0Ok, dec1Ok };
    }

    async init(initialSeekUs = 0, autoPlay = false) {
        const canWebCodecs = typeof VideoDecoder !== 'undefined' && typeof EncodedVideoChunk !== 'undefined';
        if (canWebCodecs) {
            const ok = await this._tryInitWebCodecs();
            if (ok) {
                this.mode = 'webcodecs';
                this._inInit = true;
                try {
                    let singleCapableTier = -1;
                    for (let t = 0; t < this._configTiers.length; t++) {
                        this._applyConfigTier(t);
                        this._lastDecoderError = '';
                        const probe = await this._probeDualOrSingleDecoder(initialSeekUs);
                        if (this._disposed) return;

                        if (probe.dec0Ok && this.isDual && singleCapableTier < 0) {
                            // Remember that this tier CAN run single-decoder 360 mux mode!
                            singleCapableTier = t;
                        }
                        if (probe.dec0Ok && probe.dec1Ok) {
                            // Full dual-stream 8K60 hardware mode works!
                            this.singleMux = false;
                            await this.seek(initialSeekUs, false);
                            if (this._disposed) return;
                            const decOk = this.dec0 && this.dec0.state === 'configured' &&
                                (!this.isDual || (this.dec1 && this.dec1.state === 'configured'));
                            if (decOk && this.isFirstFrameReady()) {
                                if (autoPlay) this.play();
                                return;
                            }
                        }
                        this._closeDecoders();
                        if (t + 1 < this._configTiers.length) {
                            await new Promise((r) => setTimeout(r, 150));
                        }
                    }

                    // Dual concurrent 4K 10-bit decoders unavailable (e.g. VA-API single-session
                    // limit or busy GPU process) — seamlessly engage 1xHW Multiplexed 360 mode!
                    if (singleCapableTier >= 0 && typeof createImageBitmap === 'function') {
                        this._applyConfigTier(singleCapableTier);
                        this._enableSingleMuxMode();
                        await this.seek(initialSeekUs, false);
                        if (this._disposed) return;
                        if (this.isFirstFrameReady()) {
                            if (autoPlay) this.play();
                            return;
                        }
                    }
                } finally {
                    this._inInit = false;
                }
            }
        }

        if (typeof MediaSource !== 'undefined') {
            const ok = await this._tryInitMseFallback();
            if (ok) {
                this.mode = 'mse';
                this.hwAccelLabel = 'MSE fMP4 Fallback';
                if (initialSeekUs > 0) await this.seek(initialSeekUs, autoPlay);
                else if (autoPlay) this.play();
                return;
            }
        }

        const detail = this._lastDecoderError ? ` [${this._lastDecoderError}]` : '';
        throw new Error(
            `Browser could not decode ${this.clipInfo.video0Codec || 'HEVC Main 10'} (${this.clipInfo.videoWidth}x${this.clipInfo.videoHeight} ${this.clipInfo.bitDepth}-bit)${detail}. ` +
            'Use Chrome/Edge/Safari with hardware HEVC Main 10 support.'
        );
    }

    _enableSingleMuxMode() {
        this.singleMux = true;
        const bits = this.clipInfo.bitDepth || 10;
        this.hwAccelLabel = `1×HW Mux 360° (${bits}-bit)`;
        this.cb.onTierChanged?.(this.hwAccelLabel);
    }

    async _tryInitWebCodecs() {
        const desc0 = this.engine.getCodecConfig(0);
        const desc1 = this.isDual ? this.engine.getCodecConfig(1) : null;
        const candidates = buildCodecCandidates(this.clipInfo.video0Codec);
        this._desc0 = desc0 && desc0.byteLength > 0 ? desc0 : null;
        this._desc1 = desc1 && desc1.byteLength > 0 ? desc1 : null;

        const tiers = [];
        const seen = new Set();
        const probeAccel = async (accel) => {
            for (const cand of candidates) {
                const key = `${accel}|${cand}`;
                if (seen.has(key)) continue;
                const cfg = {
                    codec: cand,
                    codedWidth: this.clipInfo.videoWidth,
                    codedHeight: this.clipInfo.videoHeight,
                    hardwareAcceleration: accel,
                    optimizeForLatency: false,
                };
                if (this._desc0) cfg.description = this._desc0;
                try {
                    const sup = await VideoDecoder.isConfigSupported(cfg);
                    if (sup.supported) {
                        seen.add(key);
                        tiers.push({ codec: cand, accel, optimizeForLatency: false });
                        break; // First matching codec per acceleration tier
                    }
                } catch {
                    // Try next candidate
                }
            }
        };

        await probeAccel('prefer-hardware');
        await probeAccel('no-preference');
        // Do NOT add 'prefer-software' for HEVC: Chromium Linux reports isConfigSupported
        // inconsistently and then throws OperationError: Unsupported configuration on configure()!
        const isHevc = (this.clipInfo.video0Codec || '').startsWith('hvc') ||
            (this.clipInfo.video0Codec || '').startsWith('hev');
        if (!isHevc) {
            await probeAccel('prefer-software');
        }

        if (tiers.length === 0) return false;
        this._configTiers = tiers;
        this._applyConfigTier(0);
        return true;
    }

    _applyConfigTier(index) {
        const idx = Math.max(0, Math.min(index, this._configTiers.length - 1));
        this._tierIdx = idx;
        const tier = this._configTiers[idx];
        const bits = this.clipInfo.bitDepth || 10;
        if (tier.accel === 'prefer-hardware') {
            this.hwAccelLabel = `WebCodecs HW (${bits}-bit)`;
        } else if (tier.accel === 'prefer-software') {
            this.hwAccelLabel = `WebCodecs SW (${bits}-bit)`;
        } else {
            this.hwAccelLabel = `WebCodecs Auto (${bits}-bit)`;
        }

        this._cfg0 = {
            codec: tier.codec,
            codedWidth: this.clipInfo.videoWidth,
            codedHeight: this.clipInfo.videoHeight,
            hardwareAcceleration: tier.accel,
            optimizeForLatency: tier.optimizeForLatency,
        };
        if (this._desc0) this._cfg0.description = this._desc0;

        if (this.isDual) {
            this._cfg1 = {
                codec: tier.codec,
                codedWidth: this.clipInfo.videoWidth,
                codedHeight: this.clipInfo.videoHeight,
                hardwareAcceleration: tier.accel,
                optimizeForLatency: tier.optimizeForLatency,
            };
            if (this._desc1) this._cfg1.description = this._desc1;
        }
    }

    _createDecoders() {
        this._closeDecoders();
        this._needsKey0 = true;
        this._needsKey1 = true;
        this._lastFedIdx0 = -1;
        this._lastFedIdx1 = -1;
        this._flushed = false;
        this._lastProgressPerfMs = performance.now();

        const epoch = this._seekEpoch;
        const makeErrorHandler = (which) => (err) => {
            if (this._disposed || epoch !== this._seekEpoch) return;
            const detail = `${which}: ${err?.name || 'Error'}: ${err?.message || err}`;
            this._lastDecoderError = detail;
            console.warn('[osv-player] VideoDecoder error:', detail);
            if (this._inInit) return; // init() handles progressive tier fallback synchronously
            this._triggerRecovery(detail);
        };

        if (this.singleMux) {
            this._muxPendingBitmaps = 0;
            this._muxOutList = null;
            this.dec0 = new VideoDecoder({
                output: (frame) => {
                    if (this._disposed || epoch !== this._seekEpoch || !this._muxOutList) {
                        frame.close();
                        return;
                    }
                    this._lastProgressPerfMs = performance.now();
                    this._recoveryCount = 0;
                    const ts = frame.timestamp;
                    if (ts + 2000 < this._skipBeforeUs) {
                        frame.close();
                        return;
                    }
                    const targetList = this._muxOutList;
                    const outRes = this.muxRes;
                    this._muxPendingBitmaps++;
                    createImageBitmap(frame, {
                        resizeWidth: outRes,
                        resizeHeight: outRes,
                        resizeQuality: 'low',
                    }).then((bmp) => {
                        if (this._disposed || epoch !== this._seekEpoch) {
                            bmp.close();
                            return;
                        }
                        this._tsMap.set(bmp, ts);
                        targetList.push(bmp);
                        this.decodedFrames++;
                    }).catch(() => {}).finally(() => {
                        try { frame.close(); } catch {}
                        this._muxPendingBitmaps--;
                    });
                },
                error: makeErrorHandler('dec0-mux'),
            });
            this.dec0.configure(this._cfg0);
        } else {
            this.dec0 = new VideoDecoder({
                output: (frame) => {
                    if (this._disposed || epoch !== this._seekEpoch) {
                        frame.close();
                        return;
                    }
                    this._lastProgressPerfMs = performance.now();
                    this._recoveryCount = 0;
                    if (frame.timestamp + 2000 < this._skipBeforeUs) {
                        frame.close();
                        return;
                    }
                    this.decodedFrames++;
                    this.queue0.push(frame);
                    const cap0 = (this.isDual && this._standbyEye === 1) ? Math.max(this.hardQueueCap, 8) : this.hardQueueCap;
                    this._trimQueue(this.queue0, cap0);
                },
                error: makeErrorHandler('dec0'),
            });
            this.dec0.configure(this._cfg0);

            if (this.isDual) {
                this.dec1 = new VideoDecoder({
                    output: (frame) => {
                        if (this._disposed || epoch !== this._seekEpoch) {
                            frame.close();
                            return;
                        }
                        this._lastProgressPerfMs = performance.now();
                        if (frame.timestamp + 2000 < this._skipBeforeUs) {
                            frame.close();
                            return;
                        }
                        this.queue1.push(frame);
                        const cap1 = (this.isDual && this._standbyEye === 0) ? Math.max(this.hardQueueCap, 8) : this.hardQueueCap;
                        this._trimQueue(this.queue1, cap1);
                    },
                    error: makeErrorHandler('dec1'),
                });
                this.dec1.configure(this._cfg1);
            }
        }

        if (this.hasAudio && typeof AudioDecoder !== 'undefined') {
            const asc = this.engine.getCodecConfig(2);
            const aCfg = {
                codec: this.clipInfo.audioCodec,
                numberOfChannels: this.clipInfo.audioChannels || 2,
                sampleRate: this.clipInfo.audioSampleRate || 48000,
            };
            if (asc && asc.byteLength > 0) aCfg.description = asc;
            this.audioDec = new AudioDecoder({
                output: (audioData) => {
                    if (this._disposed || epoch !== this._seekEpoch) {
                        audioData.close();
                        return;
                    }
                    this._scheduleAudioData(audioData);
                },
                error: () => {},
            });
            try {
                this.audioDec.configure(aCfg);
            } catch {
                this.audioDec = null;
            }
        }
    }

    /**
     * Recover cleanly from a VA-API/GPU reset or stuck decoder while keeping
     * the last rendered VideoFrame visible on screen (never going black).
     */
    async _triggerRecovery(reason) {
        if (this._disposed || this._recovering || this._inInit || this._gpuContextLost || this.mode !== 'webcodecs') return;
        this._recoveryCount++;
        const detail = this._lastDecoderError || reason;
        if (this._recoveryCount > 5) {
            this.pause();
            this.cb.onError?.(new Error(`${detail} (recovery limit reached)`));
            return;
        }
        this._recovering = true;
        const startEpoch = this._seekEpoch;
        // If a tier reported Unsupported configuration, immediately wrap back to tier 0 (hardware)
        if (/Unsupported configuration|NotSupportedError/i.test(detail)) {
            this._applyConfigTier(0);
            if (!this.singleMux) this.cb.onTierChanged?.(this.hwAccelLabel);
        } else if (!this.singleMux && this.isDual && detail.startsWith('dec1') &&
            typeof createImageBitmap === 'function') {
            // If dec1 fails while dual mode is active, drop to 1xHW Mux 360 mode immediately!
            this._enableSingleMuxMode();
        } else if (this._recoveryCount >= 2 && this._tierIdx + 1 < this._configTiers.length) {
            // Step down acceleration tier (prefer-hardware -> no-preference)
            this._applyConfigTier(this._tierIdx + 1);
            if (!this.singleMux) this.cb.onTierChanged?.(this.hwAccelLabel);
        }
        this.cb.onStatus?.(`Recovering video decoder (${this.hwAccelLabel})...`);
        try {
            const resumeUs = this.currentTimeUs;
            const wasPlaying = this.playing;
            this._closeDecoders();
            // Cooldown so the OS GPU/VA-API driver releases DMA-BUF surfaces
            await new Promise((r) => setTimeout(r, 300 * this._recoveryCount));
            if (this._disposed || startEpoch !== this._seekEpoch) return;
            await this.seek(resumeUs, wasPlaying);
            this.cb.onStatus?.(null);
        } catch (err) {
            if (!this._disposed) this.cb.onError?.(err);
        } finally {
            this._recovering = false;
        }
    }

    /**
     * Called immediately when WebGL/WebGPU loses context (e.g. GPU process respawn)
     * so we pause decoder recovery races and wait cleanly for onGpuContextRestored().
     */
    onGpuContextLost() {
        if (this._disposed || this.mode !== 'webcodecs') return;
        this._gpuContextLost = true;
        this._seekEpoch++;
        if (this._abort) this._abort.abort();
        this.source.cancelPrefetches?.();
        this._clearQueues();
        this.releaseActiveFrames();
        this._closeDecoders();
    }

    /**
     * Called by the renderer if WebGPU device.lost / WebGL contextlost restored GPU context
     * (e.g., after Chromium automatically respawned its GPU process).
     */
    async onGpuContextRestored() {
        if (this._disposed || this.mode !== 'webcodecs') return;
        this._gpuContextLost = false;
        this._recovering = false;
        // Close stale VideoFrames tied to the old GPU process and reset cleanly to Tier 0 HW!
        this.releaseActiveFrames();
        this._closeDecoders();
        this.source.cancelPrefetches?.();
        this._hasDeliveredFrame = false;
        this.activePtsUs = -1;
        this._recoveryCount = 0;
        this._lastDecoderError = '';
        this.singleMux = false;
        this._standbyEye = -1;
        if (this._configTiers.length > 0) {
            this._applyConfigTier(0);
            this.cb.onTierChanged?.(this.hwAccelLabel);
        }
        // Brief pause so newly spawned GPU/VA-API process finishes initializing
        await new Promise((r) => setTimeout(r, 300));
        if (this._disposed || this._gpuContextLost) return;
        await this.seek(this.currentTimeUs, this.playing);
        this.cb.onStatus?.(null);
    }

    _trimQueue(q, limit) {
        while (q.length > limit) {
            const old = q.shift();
            old.close();
            this.droppedFrames++;
        }
    }

    _clearQueues() {
        while (this.queue0.length) this.queue0.shift().close();
        while (this.queue1.length) this.queue1.shift().close();
    }

    _closeDecoders() {
        try { if (this.dec0 && this.dec0.state !== 'closed') this.dec0.close(); } catch {}
        try { if (this.dec1 && this.dec1.state !== 'closed') this.dec1.close(); } catch {}
        try { if (this.audioDec && this.audioDec.state !== 'closed') this.audioDec.close(); } catch {}
        this.dec0 = null;
        this.dec1 = null;
        this.audioDec = null;
    }

    _ensureAudioContext() {
        if (!this.audioCtx && typeof AudioContext !== 'undefined') {
            this.audioCtx = new AudioContext({ sampleRate: this.clipInfo.audioSampleRate || 48000 });
            this.gainNode = this.audioCtx.createGain();
            this.gainNode.gain.value = this.muted ? 0 : this.volume;
            this.gainNode.connect(this.audioCtx.destination);
        }
        if (this.audioCtx && this.audioCtx.state === 'suspended' && this.playing && !this.muted) {
            this.audioCtx.resume().catch(() => {});
        }
    }

    _stopScheduledAudio() {
        for (const node of this._activeAudioNodes) {
            try { node.stop(); } catch {}
        }
        this._activeAudioNodes.clear();
        if (this.audioCtx) {
            this._nextAudioPlayTime = this.audioCtx.currentTime;
        }
    }

    _scheduleAudioData(audioData) {
        try {
            if (!this.playing || this.muted) {
                audioData.close();
                return;
            }
            this._ensureAudioContext();
            if (!this.audioCtx || this.audioCtx.state !== 'running') {
                audioData.close();
                return;
            }

            const numCh = audioData.numberOfChannels;
            const numFrames = audioData.numberOfFrames;
            const sr = audioData.sampleRate;
            const buf = this.audioCtx.createBuffer(numCh, numFrames, sr);
            const planar = audioData.format && audioData.format.endsWith('-planar');
            if (planar) {
                for (let ch = 0; ch < numCh; ch++) {
                    const dst = buf.getChannelData(ch);
                    audioData.copyTo(dst, { planeIndex: ch, format: 'f32-planar' });
                }
            } else {
                const interleaved = new Float32Array(numFrames * numCh);
                audioData.copyTo(interleaved, { planeIndex: 0, format: 'f32' });
                for (let ch = 0; ch < numCh; ch++) {
                    const dst = buf.getChannelData(ch);
                    for (let i = 0; i < numFrames; i++) {
                        dst[i] = interleaved[i * numCh + ch];
                    }
                }
            }

            const src = this.audioCtx.createBufferSource();
            src.buffer = buf;
            src.playbackRate.value = this.playbackRate;
            src.connect(this.gainNode);

            const now = this.audioCtx.currentTime;
            if (this._nextAudioPlayTime < now - 0.05 || this._nextAudioPlayTime > now + 0.6) {
                this._nextAudioPlayTime = now + 0.02;
            }
            src.start(this._nextAudioPlayTime);
            this._nextAudioPlayTime += buf.duration / this.playbackRate;
            this._activeAudioNodes.add(src);
            src.onended = () => this._activeAudioNodes.delete(src);
        } catch {
            // Non-fatal audio scheduling guard
        } finally {
            audioData.close();
        }
    }

    setMuted(muted) {
        this.muted = Boolean(muted);
        if (this.gainNode) {
            this.gainNode.gain.value = this.muted ? 0 : this.volume;
        }
        if (this.mseVideo0) this.mseVideo0.muted = true;
        if (this.mseAudio) this.mseAudio.muted = this.muted;
        if (!this.muted && this.playing) this._ensureAudioContext();
    }

    setVolume(v) {
        this.volume = Math.max(0, Math.min(1, v));
        if (this.gainNode && !this.muted) {
            this.gainNode.gain.value = this.volume;
        }
        if (this.mseAudio) this.mseAudio.volume = this.volume;
    }

    setPlaybackRate(rate) {
        const nowUs = this.getCurrentTimeUs();
        this.playbackRate = Math.max(0.25, Math.min(2.0, rate));
        this._clockMediaOriginUs = nowUs;
        this._clockPerfOrigin = performance.now();
        if (this.mseVideo0) this.mseVideo0.playbackRate = this.playbackRate;
        if (this.mseVideo1) this.mseVideo1.playbackRate = this.playbackRate;
        if (this.mseAudio) this.mseAudio.playbackRate = this.playbackRate;
    }

    play() {
        if (this.playing) return;
        this.playing = true;
        this._endedFired = false;
        this.engine.onSeek?.(clampedUs);
        const nowMs = performance.now();
        this._lastProgressPerfMs = nowMs;
        this._clockMediaOriginUs = this.currentTimeUs;
        this._clockPerfOrigin = nowMs;
        this._lastClockTickMs = nowMs;
        if (this.mode === 'mse') {
            this.mseVideo0?.play().catch(() => {});
            this.mseVideo1?.play().catch(() => {});
            if (this.mseAudio) {
                this.mseAudio.muted = this.muted;
                this.mseAudio.play().catch(() => {});
            }
        } else {
            if (!this.muted) this._ensureAudioContext();
            this._pumpPacedDecode();
        }
    }

    pause() {
        if (!this.playing) return;
        this.currentTimeUs = this.getCurrentTimeUs();
        this.playing = false;
        this.isBuffering = false;
        this._stopScheduledAudio();
        if (this.mode === 'mse') {
            this.mseVideo0?.pause();
            this.mseVideo1?.pause();
            this.mseAudio?.pause();
        }
    }

    getCurrentTimeUs() {
        if (this.mode === 'mse' && this.mseVideo0) {
            const t = Math.min(this.durationUs, this.mseVideo0.currentTime * 1e6);
            if (!this.loop && this.mseVideo0.ended && !this._endedFired) {
                this._endedFired = true;
                this.cb.onEnded?.();
            }
            return t;
        }
        if (!this.playing) return this.currentTimeUs;

        const nowMs = performance.now();
        // If the tab was backgrounded or paused by the OS for > 1.5s, re-anchor the
        // clock cleanly; for transient slow frames (250ms..1500ms) advance smoothly
        // capped at +150ms so playback NEVER freezes dead on heavy GPU frames!
        if (this._lastClockTickMs > 0) {
            const tickGapMs = nowMs - this._lastClockTickMs;
            if (tickGapMs > 1500) {
                this._clockMediaOriginUs = this.currentTimeUs;
                this._clockPerfOrigin = nowMs;
                this._lastProgressPerfMs = nowMs;
                this._lastClockTickMs = nowMs;
                return this.currentTimeUs;
            }
            if (tickGapMs > 150) {
                this._clockMediaOriginUs = this.currentTimeUs + 150 * this.playbackRate * 1000;
                this._clockPerfOrigin = nowMs;
            }
        }
        this._lastClockTickMs = nowMs;

        const need0 = this._standbyEye !== 0 && !this._needsKey0;
        const need1 = this.isDual && this._standbyEye !== 1 && !this._needsKey1;
        const hasNextFrame = (!need0 && !need1)
            ? (this.queue0.length > 0 || (this.isDual && this.queue1.length > 0))
            : ((!need0 || this.queue0.length > 0) && (!need1 || this.queue1.length > 0));
        if (!hasNextFrame && this.nextSampleIdx < this.clipInfo.totalVideoSamples) {
            // Hold media clock cleanly while waiting for network/decoder frames
            this._clockMediaOriginUs = this.currentTimeUs;
            this._clockPerfOrigin = nowMs;
            if (!this._bufferingSinceMs) this._bufferingSinceMs = nowMs;
            if (nowMs - this._bufferingSinceMs > 350) {
                this.isBuffering = true;
            }
            return this.currentTimeUs;
        }

        this._bufferingSinceMs = 0;
        this.isBuffering = false;

        const elapsedMs = (nowMs - this._clockPerfOrigin) * this.playbackRate;
        let t = this._clockMediaOriginUs + elapsedMs * 1000;
        if (t >= this.durationUs) {
            if (this.cb.onEnded) {
                if (!this._endedFired) {
                    this._endedFired = true;
                    this.cb.onEnded();
                }
                return this.durationUs;
            }
            if (this.loop) {
                if (!this._loopSeeking) {
                    this._loopSeeking = true;
                    this._clockMediaOriginUs = 0;
                    this._clockPerfOrigin = performance.now();
                    this.seek(0, true).finally(() => { this._loopSeeking = false; });
                }
                return 0;
            }
            t = this.durationUs;
            this.pause();
        }
        this.currentTimeUs = t;
        return t;
    }

    async seek(targetUs, keepPlaying = this.playing) {
        const clampedUs = Math.max(0, Math.min(targetUs, Math.max(0, this.durationUs - 1000)));
        const nowMs = performance.now();
        this.currentTimeUs = clampedUs;
        this._clockMediaOriginUs = clampedUs;
        this._clockPerfOrigin = nowMs;
        this._lastClockTickMs = nowMs;
        this._endedFired = false;
        this.engine.onSeek?.(clampedUs);

        if (this.mode === 'mse') {
            const sec = clampedUs * 1e-6;
            if (this.mseVideo0) this.mseVideo0.currentTime = sec;
            if (this.mseVideo1) this.mseVideo1.currentTime = sec;
            if (this.mseAudio) this.mseAudio.currentTime = sec;
            return;
        }

        // Keep activeFrame0/1 alive on screen until the new sought frame arrives (never black!)
        this._seekEpoch++;
        const epoch = this._seekEpoch;
        if (this._abort) this._abort.abort();
        this.source.cancelPrefetches?.();
        this._abort = new AbortController();
        this._standbyEye = -1;
        this._stopScheduledAudio();
        this._clearQueues();
        this._activeChunk = null;
        this._fetchingChunk = false;

        const targetIdx = this.engine.findSampleAtUs(0, clampedUs);
        let syncIdx = this.engine.findSyncBefore(0, targetIdx);
        if (this.isDual) {
            const sync1 = this.engine.findSyncBefore(1, targetIdx);
            syncIdx = Math.min(syncIdx, sync1);
        }

        this.nextSampleIdx = syncIdx;
        this.nextAudioIdx = this.hasAudio ? this.engine.findSampleAtUs(2, clampedUs) : 0;
        this._skipBeforeUs = Math.max(0, clampedUs - 40000);
        this._pendingSeekTarget = true;
        this._muxBusy = false;
        this._createDecoders();
        this.playing = keepPlaying;

        if (this.singleMux) {
            const deadline = performance.now() + 15000;
            while (!this._disposed && epoch === this._seekEpoch && performance.now() < deadline) {
                if (!this.dec0 || this.dec0.state === 'closed') break;
                await this._decodeNextSingleMuxGop(epoch);
                if (this._disposed || epoch !== this._seekEpoch) return;
                if (this.queue0.length > 0 && (!this.isDual || this.queue1.length > 0)) {
                    this._advanceDecodedFrames(this.currentTimeUs);
                    this._pendingSeekTarget = false;
                    break;
                }
                if (this.nextSampleIdx >= this.clipInfo.totalVideoSamples) {
                    this._pendingSeekTarget = false;
                    break;
                }
            }
            return;
        }

        // Decode cleanly from syncIdx up to targetIdx with strict VRAM back-pressure
        const deadline = performance.now() + 15000;
        while (!this._disposed && epoch === this._seekEpoch && performance.now() < deadline) {
            if (!this.dec0 || this.dec0.state === 'closed' ||
                (this.isDual && (!this.dec1 || this.dec1.state === 'closed'))) {
                break;
            }
            await this._ensureChunkLoaded(epoch);
            if (this._disposed || epoch !== this._seekEpoch) return;
            this._feedPacedFrames(epoch, true);

            const ready0 = this.queue0.length > 0;
            const ready1 = !this.isDual || this.queue1.length > 0;
            if (ready0 && ready1) {
                this._advanceDecodedFrames(this.currentTimeUs);
                this._pendingSeekTarget = false;
                break;
            }
            if (this.nextSampleIdx >= this.clipInfo.totalVideoSamples &&
                (this.dec0?.decodeQueueSize || 0) === 0) {
                this._pendingSeekTarget = false;
                break;
            }
            await new Promise((r) => setTimeout(r, 10));
        }
    }

    _findNextDualSync(startIdx) {
        const total = this.clipInfo.totalVideoSamples;
        let endIdx = startIdx + 1;
        const maxEnd = Math.min(total, startIdx + 60);
        while (endIdx < maxEnd) {
            const s0 = this.engine.getSample(0, endIdx);
            const s1 = this.isDual ? this.engine.getSample(1, endIdx) : s0;
            if (s0?.isSync && s1?.isSync) break;
            endIdx++;
        }
        return Math.min(endIdx, total);
    }

    /**
     * Decode one full IDR-aligned GOP of Track 0 and Track 1 sequentially through a
     * SINGLE hardware VideoDecoder, converting each frame to an ImageBitmap and
     * immediately releasing the VA-API VideoFrame surface.
     */
    async _decodeNextSingleMuxGop(epoch) {
        const total = this.clipInfo.totalVideoSamples;
        if (this._disposed || epoch !== this._seekEpoch || this._muxBusy || this.nextSampleIdx >= total) return;
        if (!this.dec0 || this.dec0.state !== 'configured') return;

        this._muxBusy = true;
        const myEpoch = epoch;
        const signal = this._abort?.signal;
        const produced0 = [];
        const produced1 = [];
        const closeList = (arr) => {
            while (arr.length) { try { arr.pop().close(); } catch {} }
        };

        try {
            const startIdx = this.nextSampleIdx;
            const endIdx = this._findNextDualSync(startIdx);
            const count = endIdx - startIdx;
            if (count <= 0) return;

            const plan = this.engine.planGopRange(startIdx, count);
            if (!plan || plan.length <= 0) return;

            const buf = await this.source.read(plan.offset, plan.length, signal);
            if (this._disposed || myEpoch !== this._seekEpoch) return;

            // Background-prefetch the next 2 GOPs into CPU LRU cache
            if (typeof this.source.prefetch === 'function') {
                let cursor = endIdx;
                for (let look = 0; look < 2 && cursor < total; look++) {
                    const nxtEnd = this._findNextDualSync(cursor);
                    const np = this.engine.planGopRange(cursor, nxtEnd - cursor);
                    if (np && np.length > 0 && np.length <= 48 * 1024 * 1024) {
                        this.source.prefetch(np.offset, np.length);
                    }
                    cursor = nxtEnd;
                }
            }

            const sliceFor = (sample) => {
                if (!sample || sample.size === 0) return null;
                if (sample.offset < plan.offset || (sample.offset + sample.size) > (plan.offset + buf.byteLength)) {
                    return null;
                }
                const rel = sample.offset - plan.offset;
                return buf.subarray(rel, rel + sample.size);
            };

            // Ingest 1 kHz DJMD IMU telemetry for all frames in this GOP
            if (this.hasDjmd) {
                for (let idx = startIdx; idx < endIdx && idx < this.clipInfo.totalDjmdSamples; idx++) {
                    const ds = this.engine.getSample(3, idx);
                    const db = sliceFor(ds);
                    if (db) this.engine.ingestDjmd(idx, db);
                }
            }

            const runTrack = async (trackSlot, outArr) => {
                this._muxOutList = outArr;
                let needKey = true;
                for (let idx = startIdx; idx < endIdx; idx++) {
                    if (this._disposed || myEpoch !== this._seekEpoch) return false;
                    if (!this.dec0 || this.dec0.state !== 'configured') return false;

                    // Keep at most 2 VA-API surfaces live while createImageBitmap runs async
                    while ((this.dec0.decodeQueueSize + this._muxPendingBitmaps) >= 3) {
                        await new Promise((r) => setTimeout(r, 4));
                        if (this._disposed || myEpoch !== this._seekEpoch || !this.dec0 || this.dec0.state !== 'configured') {
                            return false;
                        }
                    }

                    const s = this.engine.getSample(trackSlot, idx);
                    const b = sliceFor(s);
                    if (!s || !b) continue;
                    let isKey = s.isSync;
                    const codecStr = trackSlot === 0 ? this.clipInfo.video0Codec : this.clipInfo.video1Codec;
                    if (isKey && codecStr.startsWith('hvc')) {
                        isKey = this.engine.isHevcIrap(trackSlot, b);
                    }
                    if (needKey && !isKey) continue;
                    this.dec0.decode(new EncodedVideoChunk({
                        type: isKey ? 'key' : 'delta',
                        timestamp: Math.round(s.ptsUs),
                        duration: Math.round(s.durUs),
                        data: b,
                    }));
                    needKey = false;
                }
                if (this._disposed || myEpoch !== this._seekEpoch || !this.dec0 || this.dec0.state !== 'configured') {
                    return false;
                }
                await this.dec0.flush();
                const bmpDeadline = performance.now() + 5000;
                while (this._muxPendingBitmaps > 0 && performance.now() < bmpDeadline) {
                    await new Promise((r) => setTimeout(r, 4));
                    if (this._disposed || myEpoch !== this._seekEpoch) return false;
                }
                this._muxOutList = null;
                return true;
            };

            const ok0 = await runTrack(0, produced0);
            if (!ok0 || this._disposed || myEpoch !== this._seekEpoch) {
                closeList(produced0);
                return;
            }
            if (this.isDual) {
                const ok1 = await runTrack(1, produced1);
                if (!ok1 || this._disposed || myEpoch !== this._seekEpoch) {
                    closeList(produced0);
                    closeList(produced1);
                    return;
                }
            }

            // Feed aligned AAC audio packets for this GOP
            if (this.hasAudio && this.audioDec && this.audioDec.state === 'configured' && plan.audioCount > 0) {
                const audioEnd = plan.audioStart + plan.audioCount;
                for (let ai = Math.max(this.nextAudioIdx, plan.audioStart); ai < audioEnd; ai++) {
                    const sa = this.engine.getSample(2, ai);
                    const ba = sliceFor(sa);
                    if (ba) {
                        try {
                            this.audioDec.decode(new EncodedAudioChunk({
                                type: 'key',
                                timestamp: Math.round(sa.ptsUs),
                                duration: Math.round(sa.durUs),
                                data: ba,
                            }));
                        } catch {}
                    }
                    this.nextAudioIdx = ai + 1;
                }
            }

            // Commit decoded paired ImageBitmaps in strict timestamp order
            produced0.sort((a, b) => this._frameTs(a) - this._frameTs(b));
            produced1.sort((a, b) => this._frameTs(a) - this._frameTs(b));
            for (const b0 of produced0) this.queue0.push(b0);
            for (const b1 of produced1) this.queue1.push(b1);
            produced0.length = 0;
            produced1.length = 0;
            this.nextSampleIdx = endIdx;
            this._lastProgressPerfMs = performance.now();
        } catch (err) {
            closeList(produced0);
            closeList(produced1);
            if (err?.name !== 'AbortError' && !this._disposed && myEpoch === this._seekEpoch) {
                this._lastDecoderError = `dec0-mux: ${err?.message || err}`;
                if (!this._inInit) {
                    this._triggerRecovery(this._lastDecoderError);
                }
            }
        } finally {
            this._muxOutList = null;
            this._muxBusy = false;
        }
    }

    async stepFrame(deltaFrames) {
        this.pause();
        const frameDurUs = 1e6 / (this.clipInfo.nominalFps || 30);
        const nextUs = Math.max(0, Math.min(this.durationUs - frameDurUs, this.currentTimeUs + deltaFrames * frameDurUs));
        await this.seek(nextUs, false);
    }

    /**
     * Fetch the next GOP range into cheap CPU RAM (decoupled from hardware VideoDecoder queue).
     */
    async _ensureChunkLoaded(epoch) {
        const total = this.clipInfo.totalVideoSamples;
        if (this.nextSampleIdx >= total) return;
        if (this._activeChunk &&
            this.nextSampleIdx >= this._activeChunk.startIdx &&
            this.nextSampleIdx < this._activeChunk.endIdx) {
            return;
        }
        if (this._fetchingChunk) return;

        this._fetchingChunk = true;
        const myFetchSeq = ++this._fetchSeq;
        const signal = this._abort?.signal;
        try {
            const startIdx = this.nextSampleIdx;
            const batch = Math.min(this.networkBatchFrames, total - startIdx);
            const plan = this.engine.planGopRange(startIdx, batch);
            if (!plan || plan.length <= 0) return;

            const buf = await this.source.read(plan.offset, plan.length, signal);
            if (this._disposed || epoch !== this._seekEpoch) return;

            // Eagerly ingest all DJMD 1 kHz IMU telemetry in this GOP chunk immediately on arrival
            // so the C++ stabilizer always has +0.5..1.0s of future IMU lookahead for zero-phase
            // bidirectional Gaussian yaw smoothing!
            let djmdIngested = false;
            if (this.hasDjmd) {
                const maxDj = Math.min(startIdx + batch, this.clipInfo.totalDjmdSamples);
                for (let idx = startIdx; idx < maxDj; idx++) {
                    const ds = this.engine.getSample(3, idx);
                    if (ds && ds.size > 0 &&
                        ds.offset >= plan.offset &&
                        (ds.offset + ds.size) <= (plan.offset + buf.byteLength)) {
                        const rel = ds.offset - plan.offset;
                        this.engine.ingestDjmd(idx, buf.subarray(rel, rel + ds.size));
                    }
                }
                djmdIngested = true;
            }

            this._activeChunk = {
                startIdx,
                endIdx: startIdx + batch,
                offset: plan.offset,
                buf,
                audioStart: plan.audioStart,
                audioCount: plan.audioCount,
                djmdIngested,
            };
            // Reset decoder stall timer whenever fresh bytes arrive so slow network
            // downloads never trigger false hardware-decoder recoveries.
            this._lastProgressPerfMs = performance.now();

            // Kick off continuous RAM read-ahead immediately once active chunk lands
            if (!this._inInit) {
                this._pumpNetworkPrefetch();
            }
        } catch (err) {
            if (err?.name !== 'AbortError' && !this._disposed && epoch === this._seekEpoch) {
                this.pause();
                this.cb.onError?.(err);
            }
        } finally {
            if (this._fetchSeq === myFetchSeq) {
                this._fetchingChunk = false;
            }
        }
    }

    /**
     * Drip-feed encoded samples from the CPU-RAM chunk into dec0 & dec1 while strictly
     * capping GPU/VA-API in-flight surfaces to `this.maxInFlight` (prevents iGPU OOM!).
     */
    _feedPacedFrames(epoch, isSeeking = false) {
        if (this._disposed || epoch !== this._seekEpoch) return;
        const chunk = this._activeChunk;
        if (!chunk) return;
        if (!this.dec0 || this.dec0.state !== 'configured') return;
        if (this.isDual && (!this.dec1 || this.dec1.state !== 'configured')) return;

        const sliceFor = (sample) => {
            if (!sample || sample.size === 0) return null;
            if (sample.offset < chunk.offset || (sample.offset + sample.size) > (chunk.offset + chunk.buf.byteLength)) {
                return null;
            }
            const rel = sample.offset - chunk.offset;
            return chunk.buf.subarray(rel, rel + sample.size);
        };

        const singleActiveEye = !isSeeking && this.isDual && this._standbyEye >= 0;
        const inflightCap = isSeeking
            ? this.maxInFlight + 1
            : (singleActiveEye ? Math.max(this.maxInFlight, 3) : this.maxInFlight);
        const queueCap = isSeeking
            ? this.maxQueueDepth + 1
            : (singleActiveEye ? Math.max(this.maxQueueDepth, 3) : this.maxQueueDepth);
        const hardCap = singleActiveEye ? Math.max(this.hardQueueCap, 6) : this.hardQueueCap;

        let fedThisTick = 0;
        const maxPerTick = isSeeking ? 6 : Math.max(4, Math.ceil(this.playbackRate * 3));

        while (this.nextSampleIdx < chunk.endIdx && fedThisTick < maxPerTick) {
            const q0Pending = (this._standbyEye === 0 && !isSeeking) ? 0 : this.dec0.decodeQueueSize;
            const q1Pending = (this.isDual && !(this._standbyEye === 1 && !isSeeking)) ? this.dec1.decodeQueueSize : 0;
            if (q0Pending >= inflightCap || q1Pending >= inflightCap) break;
            if (!isSeeking && (
                this.queue0.length >= hardCap ||
                (this.isDual && this.queue1.length >= hardCap) ||
                ((this._standbyEye === 0 || this.queue0.length >= queueCap) &&
                 (!this.isDual || this._standbyEye === 1 || this.queue1.length >= queueCap))
            )) {
                break;
            }

            // Only rewind to sync sample if BOTH eyes (or single track) require a key frame;
            // an eye waking up from off-screen standby cleanly catches the next IDR without rewind!
            if (isSeeking && (this._needsKey0 || (this.isDual && this._needsKey1))) {
                let sIdx = this.engine.findSyncBefore(0, this.nextSampleIdx);
                if (this.isDual) sIdx = Math.min(sIdx, this.engine.findSyncBefore(1, this.nextSampleIdx));
                if (sIdx < this.nextSampleIdx) {
                    this.nextSampleIdx = sIdx;
                    if (sIdx < chunk.startIdx) {
                        this._activeChunk = null;
                        return;
                    }
                }
            }

            const idx = this.nextSampleIdx;

            if (this.hasDjmd && !chunk.djmdIngested && idx < this.clipInfo.totalDjmdSamples) {
                const ds = this.engine.getSample(3, idx);
                const db = sliceFor(ds);
                if (db) this.engine.ingestDjmd(idx, db);
            }

            const s0 = this.engine.getSample(0, idx);
            const b0 = sliceFor(s0);
            if (!isSeeking && this._standbyEye === 0) {
                // Off-screen lens 0 in full 0fps standby: zero VA-API load & zero IDR spikes
                this._needsKey0 = true;
                this._lastFedIdx0 = -1;
            } else if (s0 && b0) {
                let isKey = s0.isSync;
                if (isKey && this.clipInfo.video0Codec.startsWith('hvc')) {
                    isKey = this.engine.isHevcIrap(0, b0);
                }
                // Strict reference continuity guard: NEVER feed a delta frame unless its
                // exact predecessor (idx - 1) was decoded, preventing HEVC datamosh artifacts!
                const canFeed0 = isKey || (!this._needsKey0 && this._lastFedIdx0 === idx - 1);
                if (canFeed0) {
                    try {
                        this.dec0.decode(new EncodedVideoChunk({
                            type: isKey ? 'key' : 'delta',
                            timestamp: Math.round(s0.ptsUs),
                            duration: Math.round(s0.durUs),
                            data: b0,
                        }));
                        this._needsKey0 = false;
                        this._lastFedIdx0 = idx;
                    } catch (err) {
                        this._triggerRecovery(`dec0.decode failed: ${err?.message || err}`);
                        return;
                    }
                } else {
                    this._needsKey0 = true;
                }
            } else {
                this._needsKey0 = true;
                this._lastFedIdx0 = -1;
            }

            if (this.isDual) {
                const s1 = this.engine.getSample(1, idx);
                const b1 = sliceFor(s1);
                if (!isSeeking && this._standbyEye === 1) {
                    // Off-screen lens 1 in full 0fps standby: zero VA-API load & zero IDR spikes
                    this._needsKey1 = true;
                    this._lastFedIdx1 = -1;
                } else if (s1 && b1) {
                    let isKey = s1.isSync;
                    if (isKey && this.clipInfo.video1Codec.startsWith('hvc')) {
                        isKey = this.engine.isHevcIrap(1, b1);
                    }
                    const canFeed1 = isKey || (!this._needsKey1 && this._lastFedIdx1 === idx - 1);
                    if (canFeed1) {
                        try {
                            this.dec1.decode(new EncodedVideoChunk({
                                type: isKey ? 'key' : 'delta',
                                timestamp: Math.round(s1.ptsUs),
                                duration: Math.round(s1.durUs),
                                data: b1,
                            }));
                            this._needsKey1 = false;
                            this._lastFedIdx1 = idx;
                        } catch (err) {
                            this._triggerRecovery(`dec1.decode failed: ${err?.message || err}`);
                            return;
                        }
                    } else {
                        this._needsKey1 = true;
                    }
                } else {
                    this._needsKey1 = true;
                    this._lastFedIdx1 = -1;
                }
            }

            // Advance audio index in lockstep; skip AAC decoding completely while muted
            if (this.hasAudio && chunk.audioCount > 0 && s0) {
                const audioEnd = chunk.audioStart + chunk.audioCount;
                const targetPtsUs = s0.ptsUs + s0.durUs;
                const canDecodeAudio = !this.muted && this.audioDec && this.audioDec.state === 'configured';
                while (this.nextAudioIdx < audioEnd) {
                    if (this.nextAudioIdx < chunk.audioStart) this.nextAudioIdx = chunk.audioStart;
                    const sa = this.engine.getSample(2, this.nextAudioIdx);
                    if (!sa || sa.ptsUs > targetPtsUs) break;
                    if (canDecodeAudio) {
                        const ba = sliceFor(sa);
                        if (ba) {
                            try {
                                this.audioDec.decode(new EncodedAudioChunk({
                                    type: 'key',
                                    timestamp: Math.round(sa.ptsUs),
                                    duration: Math.round(sa.durUs),
                                    data: ba,
                                }));
                            } catch {
                                // Ignore transient audio decode errors so video never stalls
                            }
                        }
                    }
                    this.nextAudioIdx++;
                }
            }

            this.nextSampleIdx++;
            fedThisTick++;
        }

        // Release CPU buffer once fully fed and kick off next chunk fetch immediately
        if (this.nextSampleIdx >= chunk.endIdx) {
            this._activeChunk = null;
            if (!isSeeking && this.playing && this.nextSampleIdx < this.clipInfo.totalVideoSamples && !this._fetchingChunk) {
                this._ensureChunkLoaded(epoch);
            }
        }

        // Only flush once at true end-of-stream
        if (this.nextSampleIdx >= this.clipInfo.totalVideoSamples && !this._flushed) {
            this._flushed = true;
            this._needsKey0 = true;
            this._needsKey1 = true;
            this.dec0?.flush().catch(() => {});
            this.dec1?.flush().catch(() => {});
        }
    }

    _pumpPacedDecode() {
        if (this._disposed || this.mode !== 'webcodecs' || this._recovering) return;

        if (this.singleMux) {
            if (!this.dec0 || this.dec0.state === 'closed') {
                this._triggerRecovery('Single hardware VideoDecoder closed');
                return;
            }
            const total = this.clipInfo.totalVideoSamples;
            if (this.nextSampleIdx >= total) return;
            // Keep 1 GOP (up to 30 frames) buffered ahead in ImageBitmap RAM
            if (!this._muxBusy && this.queue0.length < 30) {
                this._decodeNextSingleMuxGop(this._seekEpoch);
            }
            return;
        }

        // Detect closed or wedged decoders & auto-heal
        const decClosed = !this.dec0 || this.dec0.state === 'closed' ||
            (this.isDual && (!this.dec1 || this.dec1.state === 'closed'));
        if (decClosed) {
            this._triggerRecovery('Hardware VideoDecoder closed unexpectedly');
            return;
        }

        const total = this.clipInfo.totalVideoSamples;
        if (this.nextSampleIdx >= total) return;

        // Keep continuous background RAM read-ahead full even when decode queues are full
        if (this.playing) {
            this._pumpNetworkPrefetch();
        }

        const queueTarget = (this.isDual && this._standbyEye >= 0) ? Math.max(this.maxQueueDepth, 3) : this.maxQueueDepth;
        const needMoreFrames = (this._standbyEye !== 0 && this.queue0.length < queueTarget) ||
            (this.isDual && this._standbyEye !== 1 && this.queue1.length < queueTarget);
        if (!needMoreFrames) return;

        const epoch = this._seekEpoch;
        if (this._activeChunk && this.nextSampleIdx < this._activeChunk.endIdx) {
            this._feedPacedFrames(epoch, false);
        } else if (!this._fetchingChunk) {
            this._ensureChunkLoaded(epoch).then(() => {
                if (!this._disposed && epoch === this._seekEpoch) {
                    this._feedPacedFrames(epoch, false);
                }
            });
        }

        // Watchdog: if actively playing, chunk is loaded (not fetching over network),
        // an active eye is starved, yet ZERO frames emitted for > 4 s, recover cleanly!
        const starved = (this._standbyEye !== 0 && !this._needsKey0 && this.queue0.length === 0) ||
            (this.isDual && this._standbyEye !== 1 && !this._needsKey1 && this.queue1.length === 0);
        if (this.playing && !this._fetchingChunk && starved && this.nextSampleIdx < total) {
            if (performance.now() - this._lastProgressPerfMs > 4000) {
                this._triggerRecovery('Hardware VideoDecoder stalled');
            }
        }
    }

    acquireFramePair(canAcceptFrame = true) {
        const timeUs = this.getCurrentTimeUs();

        if (this.mode === 'mse') {
            return {
                frame0: this.mseVideo0 && this.mseVideo0.readyState >= 2 ? this.mseVideo0 : null,
                frame1: this.isDual
                    ? (this.mseVideo1 && this.mseVideo1.readyState >= 2 ? this.mseVideo1 : null)
                    : null,
                pts0: -1,
                pts1: -1,
                framePtsUs: timeUs,
                timeUs,
                changed: true,
            };
        }

        let changed = false;
        if (canAcceptFrame || !this._hasDeliveredFrame || this._pendingSeekTarget) {
            changed = this._advanceDecodedFrames(timeUs);
            if (changed) {
                this._pendingSeekTarget = false;
                this._recoveryCount = 0;
            }
        } else {
            // GPU upload cadence is waiting for next VSync slot (e.g. locked 30fps on 60fps stream):
            // quietly drop stale head frames from decoded queues so the hardware decoder never backs up
            // while keeping the closest upcoming frame ready for zero-jitter upload!
            const staleCutoffUs = timeUs - 18000;
            while (this.queue0.length > 2 && this._frameTs(this.queue0[0]) < staleCutoffUs) {
                this.queue0.shift().close();
            }
            while (this.queue1.length > 2 && this._frameTs(this.queue1[0]) < staleCutoffUs) {
                this.queue1.shift().close();
            }
        }

        // Keep strict VRAM-bounded pipeline smoothly fed on every rAF
        if (this.playing || this._pendingSeekTarget || !this._hasDeliveredFrame) {
            this._pumpPacedDecode();
        } else if (!this._inInit) {
            this._pumpNetworkPrefetch();
        }

        const pts0 = this.activeFrame0 ? this._frameTs(this.activeFrame0) : -1;
        const pts1 = (this.isDual && this.activeFrame1) ? this._frameTs(this.activeFrame1) : -1;
        const framePtsUs = pts0 >= 0 ? pts0 : (pts1 >= 0 ? pts1 : (this.activePtsUs >= 0 ? this.activePtsUs : timeUs));

        return {
            frame0: this.activeFrame0,
            frame1: this.isDual ? this.activeFrame1 : null,
            pts0,
            pts1,
            framePtsUs,
            timeUs,
            changed,
        };
    }

    _advanceDecodedFrames(timeUs) {
        let changed = false;
        const toleranceUs = 8000;

        // When one eye is in off-screen keyframe-only standby (or catching up to next IDR),
        // advance each eye independently so the visible hemisphere stays silky 60fps.
        const asyncEyes = this.isDual && (this._standbyEye >= 0 || this._needsKey0 || this._needsKey1);
        if (asyncEyes) {
            while (this.queue0.length > 0) {
                const ts0 = this._frameTs(this.queue0[0]);
                if (!this._pendingSeekTarget && this.activePtsUs >= 0 && ts0 > timeUs + toleranceUs) break;
                const f0 = this.queue0.shift();
                if (this.activeFrame0) this.activeFrame0.close();
                this.activeFrame0 = f0;
                if (this._standbyEye !== 0) this.activePtsUs = ts0;
                this._hasDeliveredFrame = true;
                changed = true;
            }
            while (this.queue1.length > 0) {
                const ts1 = this._frameTs(this.queue1[0]);
                if (!this._pendingSeekTarget && this.activePtsUs >= 0 && ts1 > timeUs + toleranceUs) break;
                const f1 = this.queue1.shift();
                if (this.activeFrame1) this.activeFrame1.close();
                this.activeFrame1 = f1;
                if (this._standbyEye !== 1) this.activePtsUs = ts1;
                this._hasDeliveredFrame = true;
                changed = true;
            }
            return changed;
        }

        while (this.queue0.length > 0) {
            const cand0 = this.queue0[0];
            const ts0 = this._frameTs(cand0);
            if (!this._pendingSeekTarget && this.activePtsUs >= 0 && ts0 > timeUs + toleranceUs) {
                break;
            }
            if (this.isDual) {
                if (this.queue1.length === 0) break;
                while (this.queue1.length > 1 && this._frameTs(this.queue1[0]) + 10000 < ts0) {
                    this.queue1.shift().close();
                }
                if (this._frameTs(this.queue1[0]) > ts0 + 10000) {
                    this.queue0.shift().close();
                    continue;
                }
                const f0 = this.queue0.shift();
                const f1 = this.queue1.shift();
                if (this.activeFrame0) this.activeFrame0.close();
                if (this.activeFrame1) this.activeFrame1.close();
                this.activeFrame0 = f0;
                this.activeFrame1 = f1;
                this.activePtsUs = ts0;
                this._hasDeliveredFrame = true;
                changed = true;
            } else {
                const f0 = this.queue0.shift();
                if (this.activeFrame0) this.activeFrame0.close();
                this.activeFrame0 = f0;
                this.activePtsUs = ts0;
                this._hasDeliveredFrame = true;
                changed = true;
            }
        }
        return changed;
    }

    async _tryInitMseFallback() {
        const candidates = buildCodecCandidates(this.clipInfo.video0Codec);
        const supportedCodec = candidates.find((c) => MediaSource.isTypeSupported(`video/mp4; codecs="${c}"`));
        if (!supportedCodec) return false;

        const createMseVideo = async (trackSlot) => {
            const video = document.createElement('video');
            video.muted = true;
            video.playsInline = true;
            video.loop = this.loop && !this.cb.onEnded;
            video.preload = 'auto';

            const ms = new MediaSource();
            const url = URL.createObjectURL(ms);
            this.mseUrls.push(url);
            video.src = url;

            await new Promise((resolve, reject) => {
                ms.addEventListener('sourceopen', resolve, { once: true });
                ms.addEventListener('error', reject, { once: true });
            });

            const sb = ms.addSourceBuffer(`video/mp4; codecs="${supportedCodec}"`);
            const append = (bytes) => new Promise((res, rej) => {
                sb.addEventListener('updateend', res, { once: true });
                sb.addEventListener('error', rej, { once: true });
                sb.appendBuffer(bytes);
            });

            const initBytes = this.engine.buildFmp4Init(trackSlot);
            if (!initBytes) throw new Error('fMP4 init generation failed');
            await append(initBytes);

            const total = this.engine.sampleCount(trackSlot);
            const limit = Math.min(total, Math.max(60, this.networkBatchFrames * 2));
            const step = Math.max(30, this.networkBatchFrames);
            let seq = 1;
            for (let start = 0; start < limit; start += step) {
                const cnt = Math.min(step, limit - start);
                const sFirst = this.engine.getSample(trackSlot, start);
                const sLast = this.engine.getSample(trackSlot, start + cnt - 1);
                const spanLen = (sLast.offset + sLast.size) - sFirst.offset;
                const raw = await this.source.read(sFirst.offset, spanLen);
                const seg = this.engine.buildFmp4Media(trackSlot, seq++, start, cnt, sFirst.offset, raw);
                if (seg) await append(seg);
            }
            return video;
        };

        try {
            this.mseVideo0 = await createMseVideo(0);
            if (this.isDual) {
                this.mseVideo1 = await createMseVideo(1);
            }
            return true;
        } catch {
            return false;
        }
    }

    dispose() {
        this._disposed = true;
        this.playing = false;
        if (this.source && this.source.onPrefetchDone === this._onPrefetchDone) {
            this.source.onPrefetchDone = null;
        }
        if (this._abort) this._abort.abort();
        this._activeChunk = null;
        this._stopScheduledAudio();
        this._clearQueues();
        if (this.activeFrame0) { this.activeFrame0.close(); this.activeFrame0 = null; }
        if (this.activeFrame1) { this.activeFrame1.close(); this.activeFrame1 = null; }
        this._closeDecoders();
        if (this.audioCtx) {
            this.audioCtx.close().catch(() => {});
            this.audioCtx = null;
        }
        for (const u of this.mseUrls) URL.revokeObjectURL(u);
        this.mseUrls = [];
    }
}
