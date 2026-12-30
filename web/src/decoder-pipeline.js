// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Dual-stream 10-bit HEVC WebCodecs decoder pipeline + AAC audio clock sync
// + background GOP prefetch + automatic MSE fMP4 fallback driven by C++ WASM.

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
        // Some WebCodecs backends accept Main Tier syntax when High Tier level is flagged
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
        this._endedFired = false;

        // WebCodecs decoders & paired frame queues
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

        // Streaming feeder state: use 0.5s GOP chunks (~15 MiB) for 8K60 responsiveness
        this.nextSampleIdx = 0;
        this.nextAudioIdx = 0;
        const fps = clipInfo.nominalFps || 30;
        this.gopBatchSize = clipInfo.videoWidth >= 3000
            ? Math.max(15, Math.min(30, Math.round(fps * 0.5)))
            : Math.max(15, Math.min(60, Math.round(fps)));
        this.maxQueueDepth = clipInfo.videoWidth >= 3000 ? 6 : 12;
        this._feeding = false;
        this._seekEpoch = 0;
        this._abort = null;
        this._disposed = false;
        this._skipBeforeUs = 0;
        this._loopSeeking = false;
        this._needsKey0 = true;
        this._needsKey1 = true;
        this._flushed = false;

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
    }

    isFirstFrameReady() {
        if (this.mode === 'mse') {
            return Boolean(this.mseVideo0 && this.mseVideo0.readyState >= 2);
        }
        return Boolean(this.activeFrame0 && (!this.isDual || this.activeFrame1));
    }

    async init(initialSeekUs = 0, autoPlay = false) {
        const canWebCodecs = typeof VideoDecoder !== 'undefined' && typeof EncodedVideoChunk !== 'undefined';
        if (canWebCodecs) {
            const ok = await this._tryInitWebCodecs();
            if (ok) {
                this.mode = 'webcodecs';
                await this.seek(initialSeekUs, autoPlay);
                return;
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

        throw new Error(
            `Browser cannot decode ${this.clipInfo.video0Codec || 'HEVC Main 10'} (${this.clipInfo.videoWidth}x${this.clipInfo.videoHeight} ${this.clipInfo.bitDepth}-bit) via WebCodecs or MSE. ` +
            'Use Chrome/Edge/Safari with hardware HEVC Main 10 support.'
        );
    }

    async _tryInitWebCodecs() {
        const desc0 = this.engine.getCodecConfig(0);
        const desc1 = this.isDual ? this.engine.getCodecConfig(1) : null;
        const candidates = buildCodecCandidates(this.clipInfo.video0Codec);

        let matchedCodec = null;
        let chosenAccel = 'prefer-hardware';

        for (const accel of ['prefer-hardware', 'no-preference']) {
            for (const cand of candidates) {
                const cfg = {
                    codec: cand,
                    codedWidth: this.clipInfo.videoWidth,
                    codedHeight: this.clipInfo.videoHeight,
                    hardwareAcceleration: accel,
                    optimizeForLatency: false,
                };
                if (desc0 && desc0.byteLength > 0) cfg.description = desc0;
                try {
                    const sup = await VideoDecoder.isConfigSupported(cfg);
                    if (sup.supported) {
                        matchedCodec = cand;
                        chosenAccel = accel;
                        break;
                    }
                } catch {
                    // Try next candidate
                }
            }
            if (matchedCodec) break;
        }

        if (!matchedCodec) return false;

        this.hwAccelLabel = chosenAccel === 'prefer-hardware'
            ? `WebCodecs HW (${this.clipInfo.bitDepth}-bit)`
            : `WebCodecs (${this.clipInfo.bitDepth}-bit)`;

        this._cfg0 = {
            codec: matchedCodec,
            codedWidth: this.clipInfo.videoWidth,
            codedHeight: this.clipInfo.videoHeight,
            hardwareAcceleration: chosenAccel,
            optimizeForLatency: false,
        };
        if (desc0 && desc0.byteLength > 0) this._cfg0.description = desc0;

        if (this.isDual) {
            this._cfg1 = {
                codec: matchedCodec,
                codedWidth: this.clipInfo.videoWidth,
                codedHeight: this.clipInfo.videoHeight,
                hardwareAcceleration: chosenAccel,
                optimizeForLatency: false,
            };
            if (desc1 && desc1.byteLength > 0) this._cfg1.description = desc1;
        }

        this._createDecoders();
        return true;
    }

    _createDecoders() {
        this._closeDecoders();
        this._needsKey0 = true;
        this._needsKey1 = true;
        this._flushed = false;

        const epoch = this._seekEpoch;
        this.dec0 = new VideoDecoder({
            output: (frame) => {
                if (this._disposed || epoch !== this._seekEpoch) {
                    frame.close();
                    return;
                }
                if (frame.timestamp + 2000 < this._skipBeforeUs) {
                    frame.close();
                    return;
                }
                this.decodedFrames++;
                this.queue0.push(frame);
                this._trimQueue(this.queue0, this.maxQueueDepth + 12);
            },
            error: (err) => {
                if (!this._disposed) this.cb.onError?.(err);
            },
        });
        this.dec0.configure(this._cfg0);

        if (this.isDual) {
            this.dec1 = new VideoDecoder({
                output: (frame) => {
                    if (this._disposed || epoch !== this._seekEpoch) {
                        frame.close();
                        return;
                    }
                    if (frame.timestamp + 2000 < this._skipBeforeUs) {
                        frame.close();
                        return;
                    }
                    this.queue1.push(frame);
                    this._trimQueue(this.queue1, this.maxQueueDepth + 12);
                },
                error: (err) => {
                    if (!this._disposed) this.cb.onError?.(err);
                },
            });
            this.dec1.configure(this._cfg1);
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
        this._clockMediaOriginUs = this.currentTimeUs;
        this._clockPerfOrigin = performance.now();
        if (this.mode === 'mse') {
            this.mseVideo0?.play().catch(() => {});
            this.mseVideo1?.play().catch(() => {});
            if (this.mseAudio) {
                this.mseAudio.muted = this.muted;
                this.mseAudio.play().catch(() => {});
            }
        } else {
            if (!this.muted) this._ensureAudioContext();
            this._pumpDecoder();
        }
    }

    pause() {
        if (!this.playing) return;
        this.currentTimeUs = this.getCurrentTimeUs();
        this.playing = false;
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
        // Hold media clock cleanly while waiting for network/decoder frames so playback
        // never skips forward into the future when streaming 246 Mbps 8K60 over slower links
        const hasNextFrame = this.queue0.length > 0 && (!this.isDual || this.queue1.length > 0);
        if (!hasNextFrame && this.nextSampleIdx < this.clipInfo.totalVideoSamples) {
            this._clockMediaOriginUs = this.currentTimeUs;
            this._clockPerfOrigin = performance.now();
            return this.currentTimeUs;
        }
        const elapsedMs = (performance.now() - this._clockPerfOrigin) * this.playbackRate;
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
        this.currentTimeUs = clampedUs;
        this._clockMediaOriginUs = clampedUs;
        this._clockPerfOrigin = performance.now();
        this._endedFired = false;

        if (this.mode === 'mse') {
            const sec = clampedUs * 1e-6;
            if (this.mseVideo0) this.mseVideo0.currentTime = sec;
            if (this.mseVideo1) this.mseVideo1.currentTime = sec;
            if (this.mseAudio) this.mseAudio.currentTime = sec;
            return;
        }

        this._seekEpoch++;
        if (this._abort) this._abort.abort();
        this._abort = new AbortController();
        this._stopScheduledAudio();
        this._clearQueues();
        this._feeding = false;

        const targetIdx = this.engine.findSampleAtUs(0, clampedUs);
        let syncIdx = this.engine.findSyncBefore(0, targetIdx);
        if (this.isDual) {
            const sync1 = this.engine.findSyncBefore(1, targetIdx);
            syncIdx = Math.min(syncIdx, sync1);
        }

        this.nextSampleIdx = syncIdx;
        this.nextAudioIdx = this.hasAudio ? this.engine.findSampleAtUs(2, clampedUs) : 0;
        this._skipBeforeUs = Math.max(0, clampedUs - 40000);
        this._createDecoders();
        this.playing = keepPlaying;

        // Decode at least through targetIdx so paused seek lands on the exact target frame
        const minBatch = Math.max(1, (targetIdx - syncIdx) + 2);
        await this._pumpDecoder(true, minBatch);
    }

    async stepFrame(deltaFrames) {
        this.pause();
        const frameDurUs = 1e6 / (this.clipInfo.nominalFps || 30);
        const nextUs = Math.max(0, Math.min(this.durationUs - frameDurUs, this.currentTimeUs + deltaFrames * frameDurUs));
        await this.seek(nextUs, false);
    }

    async _pumpDecoder(waitForFirst = false, minCount = 0) {
        if (this._disposed || this.mode !== 'webcodecs' || this._feeding) return;
        const total = this.clipInfo.totalVideoSamples;
        if (this.nextSampleIdx >= total) return;

        const pending = this.queue0.length + (this.dec0 ? this.dec0.decodeQueueSize : 0);
        if (!waitForFirst && pending >= this.maxQueueDepth) return;

        this._feeding = true;
        const epoch = this._seekEpoch;
        const signal = this._abort?.signal;

        try {
            // If decoder was flushed (e.g. end-of-stream) and we resume at a delta frame,
            // rewind to the nearest prior sync sample so VideoDecoder always starts on a keyframe
            if (this._needsKey0 || (this.isDual && this._needsKey1)) {
                let sIdx = this.engine.findSyncBefore(0, this.nextSampleIdx);
                if (this.isDual) sIdx = Math.min(sIdx, this.engine.findSyncBefore(1, this.nextSampleIdx));
                if (sIdx < this.nextSampleIdx) {
                    this.nextSampleIdx = sIdx;
                    this._skipBeforeUs = Math.max(this._skipBeforeUs, this.currentTimeUs - 40000);
                }
            }

            const startIdx = this.nextSampleIdx;
            const targetBatch = waitForFirst && minCount > 0
                ? Math.min(Math.max(minCount, 8), this.gopBatchSize)
                : this.gopBatchSize;
            const batch = Math.min(targetBatch, total - startIdx);
            const plan = this.engine.planGopRange(startIdx, batch);
            if (!plan || plan.length <= 0) return;

            const buf = await this.source.read(plan.offset, plan.length, signal);
            if (this._disposed || epoch !== this._seekEpoch) return;

            // Pipeline up to 2 upcoming GOP chunks in the background while decoding this batch
            const afterIdx = startIdx + batch;
            if (typeof this.source.prefetch === 'function') {
                let prefCursor = afterIdx;
                for (let look = 0; look < 2 && prefCursor < total; look++) {
                    const nextBatch = Math.min(this.gopBatchSize, total - prefCursor);
                    const nextPlan = this.engine.planGopRange(prefCursor, nextBatch);
                    if (nextPlan && nextPlan.length > 0 && nextPlan.length <= 48 * 1024 * 1024) {
                        this.source.prefetch(nextPlan.offset, nextPlan.length);
                    }
                    prefCursor += nextBatch;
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

            for (let i = 0; i < batch; i++) {
                if (this._disposed || epoch !== this._seekEpoch) return;
                const idx = startIdx + i;

                if (this.hasDjmd && idx < this.clipInfo.totalDjmdSamples) {
                    const ds = this.engine.getSample(3, idx);
                    const db = sliceFor(ds);
                    if (db) this.engine.ingestDjmd(idx, db);
                }

                const s0 = this.engine.getSample(0, idx);
                const b0 = sliceFor(s0);
                if (s0 && b0 && this.dec0 && this.dec0.state === 'configured') {
                    let isKey = s0.isSync;
                    if (isKey && this.clipInfo.video0Codec.startsWith('hvc')) {
                        isKey = this.engine.isHevcIrap(0, b0);
                    }
                    if (!this._needsKey0 || isKey) {
                        this.dec0.decode(new EncodedVideoChunk({
                            type: isKey ? 'key' : 'delta',
                            timestamp: Math.round(s0.ptsUs),
                            duration: Math.round(s0.durUs),
                            data: b0,
                        }));
                        this._needsKey0 = false;
                    }
                }

                if (this.isDual && this.dec1 && this.dec1.state === 'configured') {
                    const s1 = this.engine.getSample(1, idx);
                    const b1 = sliceFor(s1);
                    if (s1 && b1) {
                        let isKey = s1.isSync;
                        if (isKey && this.clipInfo.video1Codec.startsWith('hvc')) {
                            isKey = this.engine.isHevcIrap(1, b1);
                        }
                        if (!this._needsKey1 || isKey) {
                            this.dec1.decode(new EncodedVideoChunk({
                                type: isKey ? 'key' : 'delta',
                                timestamp: Math.round(s1.ptsUs),
                                duration: Math.round(s1.durUs),
                                data: b1,
                            }));
                            this._needsKey1 = false;
                        }
                    }
                }
            }

            if (this.hasAudio && this.audioDec && this.audioDec.state === 'configured' && plan.audioCount > 0) {
                for (let a = 0; a < plan.audioCount; a++) {
                    const aIdx = plan.audioStart + a;
                    if (aIdx < this.nextAudioIdx) continue;
                    const sa = this.engine.getSample(2, aIdx);
                    const ba = sliceFor(sa);
                    if (sa && ba) {
                        this.audioDec.decode(new EncodedAudioChunk({
                            type: 'key',
                            timestamp: Math.round(sa.ptsUs),
                            duration: Math.round(sa.durUs),
                            data: ba,
                        }));
                        this.nextAudioIdx = aIdx + 1;
                    }
                }
            }

            this.nextSampleIdx = afterIdx;

            // IMPORTANT: Never call VideoDecoder.flush() mid-GOP (WebCodecs resets the decoder
            // on flush() and requires the next decode() to be a key frame!). Wait briefly for
            // the hardware decoder to emit the first paired frame instead.
            if (waitForFirst) {
                const deadline = performance.now() + 350;
                while (performance.now() < deadline && !this._disposed && epoch === this._seekEpoch) {
                    const ready0 = this.queue0.length > 0;
                    const ready1 = !this.isDual || this.queue1.length > 0;
                    if (ready0 && ready1) break;
                    await new Promise((r) => setTimeout(r, 8));
                }
                this._advanceDecodedFrames(this.currentTimeUs);
            }

            // Only flush when we truly reached the end of the clip's sample table
            if (this.nextSampleIdx >= total && !this._flushed) {
                this._flushed = true;
                this._needsKey0 = true;
                this._needsKey1 = true;
                this.dec0?.flush().catch(() => {});
                this.dec1?.flush().catch(() => {});
            }
        } catch (err) {
            if (err?.name !== 'AbortError' && !this._disposed) {
                this.cb.onError?.(err);
            }
        } finally {
            this._feeding = false;
        }
    }

    acquireFramePair() {
        const timeUs = this.getCurrentTimeUs();

        if (this.mode === 'mse') {
            return {
                frame0: this.mseVideo0 && this.mseVideo0.readyState >= 2 ? this.mseVideo0 : null,
                frame1: this.isDual
                    ? (this.mseVideo1 && this.mseVideo1.readyState >= 2 ? this.mseVideo1 : null)
                    : null,
                timeUs,
                changed: true,
            };
        }

        const changed = this._advanceDecodedFrames(timeUs);

        const buffered = this.queue0.length + (this.dec0 ? this.dec0.decodeQueueSize : 0);
        if (buffered < Math.max(4, Math.floor(this.maxQueueDepth * 0.6)) && !this._feeding) {
            this._pumpDecoder(false);
        }

        return {
            frame0: this.activeFrame0,
            frame1: this.isDual ? this.activeFrame1 : null,
            timeUs,
            changed,
        };
    }

    _advanceDecodedFrames(timeUs) {
        let changed = false;
        const toleranceUs = 8000;

        while (this.queue0.length > 0) {
            const cand0 = this.queue0[0];
            if (this.activeFrame0 && cand0.timestamp > timeUs + toleranceUs) {
                break;
            }
            if (this.isDual) {
                if (this.queue1.length === 0) break;
                while (this.queue1.length > 1 && this.queue1[0].timestamp + 10000 < cand0.timestamp) {
                    this.queue1.shift().close();
                }
                if (this.queue1[0].timestamp > cand0.timestamp + 10000) {
                    this.queue0.shift().close();
                    continue;
                }
                const f0 = this.queue0.shift();
                const f1 = this.queue1.shift();
                if (this.activeFrame0) this.activeFrame0.close();
                if (this.activeFrame1) this.activeFrame1.close();
                this.activeFrame0 = f0;
                this.activeFrame1 = f1;
                this.activePtsUs = f0.timestamp;
                changed = true;
            } else {
                const f0 = this.queue0.shift();
                if (this.activeFrame0) this.activeFrame0.close();
                this.activeFrame0 = f0;
                this.activePtsUs = f0.timestamp;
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

            // Append first 2 GOPs immediately for fast MSE startup (avoid loading 50GB)
            const total = this.engine.sampleCount(trackSlot);
            const limit = Math.min(total, Math.max(60, this.gopBatchSize * 2));
            const step = Math.max(30, this.gopBatchSize);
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
        if (this._abort) this._abort.abort();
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
