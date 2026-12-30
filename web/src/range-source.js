// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Random-access byte source for direct browser CORS HTTP 206 Byte-Range streaming
// (with HuggingFace signed CDN URL reuse, LRU block cache & background prefetch)
// and zero-copy local File.slice() reads.

export class HttpRangeSource {
    /**
     * @param {string} url
     * @param {number | { knownSize?: number, maxCacheBytes?: number }} [opts]
     */
    constructor(url, opts = {}) {
        const cfg = typeof opts === 'number' ? { maxCacheBytes: opts } : (opts || {});
        this.url = url;
        this._directUrl = null; // Cached redirected signed CDN URL (e.g. us.aws.cdn.hf.co)
        this.size = Number(cfg.knownSize || 0);
        this.supportsRanges = this.size > 0;
        const defaultCacheMb = (typeof navigator !== 'undefined' && navigator.deviceMemory && navigator.deviceMemory <= 4)
            ? 256
            : 512;
        this.maxCacheBytes = cfg.maxCacheBytes || defaultCacheMb * 1024 * 1024;
        this.cachedBytes = 0;
        /** @type {Map<string, {offset: number, length: number, data: Uint8Array}>} */
        this.cache = new Map();
        /** @type {Map<string, Promise<Uint8Array>>} */
        this._inFlight = new Map();
        this.totalRequests = 0;
        this.totalBytesFetched = 0;
        this._fullFallback = null;
        this._prefetchAbort = new AbortController();
        this._bwSamples = []; // [{ tMs, bytes }] rolling 5s throughput window
        this.throughputMbps = 0;
        this.onPrefetchDone = null;
    }

    _recordBytes(bytes) {
        if (bytes <= 0) return;
        const now = performance.now();
        this._bwSamples.push({ t: now, b: bytes });
        const cutoff = now - 5000;
        while (this._bwSamples.length > 0 && this._bwSamples[0].t < cutoff) {
            this._bwSamples.shift();
        }
        let sum = 0;
        for (let i = 0; i < this._bwSamples.length; i++) sum += this._bwSamples[i].b;
        const spanSec = Math.max(0.5, (now - (this._bwSamples[0]?.t ?? now)) * 0.001);
        this.throughputMbps = (sum * 8) / (spanSec * 1e6);
    }

    getThroughputMbps() {
        const now = performance.now();
        const cutoff = now - 5000;
        while (this._bwSamples.length > 0 && this._bwSamples[0].t < cutoff) {
            this._bwSamples.shift();
        }
        if (this._bwSamples.length === 0) {
            this.throughputMbps = 0;
            return 0;
        }
        let sum = 0;
        for (let i = 0; i < this._bwSamples.length; i++) sum += this._bwSamples[i].b;
        const spanSec = Math.max(0.5, (now - this._bwSamples[0].t) * 0.001);
        this.throughputMbps = (sum * 8) / (spanSec * 1e6);
        return this.throughputMbps;
    }

    async open() {
        // Skip HEAD/0-0 probe when exact size is already known (e.g. from HuggingFace Hub API)
        if (this.size > 0) {
            this.supportsRanges = true;
            return this.size;
        }

        try {
            const head = await fetch(this.url, {
                method: 'HEAD',
                mode: 'cors',
                credentials: 'omit',
                cache: 'no-store',
            });
            if (head.ok) {
                const len = Number(head.headers.get('content-length') || head.headers.get('x-linked-size') || 0);
                const ar = (head.headers.get('accept-ranges') || '').toLowerCase();
                if (len > 0) {
                    this.size = len;
                    this.supportsRanges = ar.includes('bytes');
                    if (head.url && head.url !== this.url) {
                        this._directUrl = head.url;
                    }
                }
            }
        } catch {
            // Some CORS configs restrict HEAD; probe via 1-byte Range request below
        }

        if (!this.size || !this.supportsRanges) {
            const resp = await fetch(this.url, {
                headers: { Range: 'bytes=0-0' },
                mode: 'cors',
                credentials: 'omit',
                cache: 'no-store',
            });
            if (resp.status === 206) {
                const cr = resp.headers.get('content-range') || '';
                const m = cr.match(/\/(\d+)$/);
                if (m) {
                    this.size = Number(m[1]);
                    this.supportsRanges = true;
                }
                if (resp.url && resp.url !== this.url) {
                    this._directUrl = resp.url;
                }
                await resp.arrayBuffer();
            } else if (resp.ok) {
                const buf = new Uint8Array(await resp.arrayBuffer());
                this.size = buf.byteLength;
                this.supportsRanges = false;
                this._fullFallback = buf;
                this.totalRequests++;
                this.totalBytesFetched += buf.byteLength;
            } else {
                throw new Error(`HTTP ${resp.status} probing ${this.url}`);
            }
        }

        if (!this.size) {
            throw new Error(`Unable to determine Content-Length for ${this.url}`);
        }
        return this.size;
    }

    _lookupCache(offset, length) {
        for (const [key, entry] of this.cache) {
            if (offset >= entry.offset && offset + length <= entry.offset + entry.length) {
                this.cache.delete(key);
                this.cache.set(key, entry);
                const rel = offset - entry.offset;
                return entry.data.subarray(rel, rel + length);
            }
        }
        return null;
    }

    /**
     * Fetch byte range [offset, offset + length) via direct CORS HTTP 206 with LRU reuse.
     * @param {number} offset
     * @param {number} length
     * @param {AbortSignal} [signal]
     * @returns {Promise<Uint8Array>}
     */
    async read(offset, length, signal) {
        const clampedOff = Math.max(0, Math.min(Math.floor(offset), this.size));
        const clampedLen = Math.max(0, Math.min(Math.ceil(length), this.size - clampedOff));
        if (clampedLen === 0) return new Uint8Array(0);

        if (this._fullFallback) {
            return this._fullFallback.subarray(clampedOff, clampedOff + clampedLen);
        }

        const cached = this._lookupCache(clampedOff, clampedLen);
        if (cached) return cached;

        const key = `${clampedOff}:${clampedLen}`;
        if (this._inFlight.has(key)) {
            try {
                const shared = await this._inFlight.get(key);
                if (shared && shared.byteLength >= clampedLen) {
                    return shared.byteLength > clampedLen ? shared.subarray(0, clampedLen) : shared;
                }
            } catch (err) {
                if (signal?.aborted || err?.name === 'AbortError') throw err;
                // Shared prefetch failed transiently; fall through to fresh fetch
            }
        }

        const promise = this._fetchRangeInternal(clampedOff, clampedLen, signal);
        this._inFlight.set(key, promise);
        try {
            const data = await promise;
            return data.byteLength > clampedLen ? data.subarray(0, clampedLen) : data;
        } finally {
            if (this._inFlight.get(key) === promise) {
                this._inFlight.delete(key);
            }
        }
    }

    isRangeCached(offset, length) {
        const clampedOff = Math.max(0, Math.min(Math.floor(offset), this.size));
        const clampedLen = Math.max(0, Math.min(Math.ceil(length), this.size - clampedOff));
        if (clampedLen === 0) return true;
        if (this._fullFallback) return true;
        for (const entry of this.cache.values()) {
            if (clampedOff >= entry.offset && clampedOff + clampedLen <= entry.offset + entry.length) {
                return true;
            }
        }
        return false;
    }

    get inFlightCount() {
        return this._inFlight.size;
    }

    cancelPrefetches() {
        try { this._prefetchAbort.abort(); } catch {}
        this._prefetchAbort = new AbortController();
    }

    /**
     * Kick off a non-blocking background HTTP 206 prefetch into the LRU cache.
     */
    prefetch(offset, length) {
        const clampedOff = Math.max(0, Math.min(Math.floor(offset), this.size));
        const clampedLen = Math.max(0, Math.min(Math.ceil(length), this.size - clampedOff));
        if (clampedLen === 0 || this._fullFallback) return;
        if (this._lookupCache(clampedOff, clampedLen)) return;
        const key = `${clampedOff}:${clampedLen}`;
        if (this._inFlight.has(key)) return;
        const p = this._fetchRangeInternal(clampedOff, clampedLen, this._prefetchAbort.signal);
        this._inFlight.set(key, p);
        p.catch(() => {}).finally(() => {
            if (this._inFlight.get(key) === p) {
                this._inFlight.delete(key);
            }
            if (typeof this.onPrefetchDone === 'function') {
                try { this.onPrefetchDone(); } catch {}
            }
        });
    }

    async _fetchRangeInternal(offset, length, signal) {
        const endInclusive = offset + length - 1;
        const maxAttempts = 3;
        let lastErr = null;

        for (let attempt = 0; attempt < maxAttempts; attempt++) {
            if (signal?.aborted) {
                const abortErr = new Error('Range read aborted');
                abortErr.name = 'AbortError';
                throw abortErr;
            }

            // Combine caller abort signal with stall detection:
            // 10s max for response headers, then 6s max zero-byte inactivity during body read.
            // CRITICAL: always pass cache: 'no-store' so Chromium's HttpCache::ActiveEntry
            // lock NEVER serializes concurrent HTTP 206 Range fetches to the same CDN URL!
            const timeoutCtrl = new AbortController();
            let activeReader = null;
            const abortNow = () => {
                timeoutCtrl.abort();
                if (activeReader) {
                    try { activeReader.cancel().catch(() => {}); } catch {}
                }
            };
            const onCallerAbort = () => abortNow();
            if (signal) signal.addEventListener('abort', onCallerAbort, { once: true });
            let timer = setTimeout(abortNow, 10000);
            const resetStallTimer = (ms) => {
                clearTimeout(timer);
                timer = setTimeout(abortNow, ms);
            };

            try {
                const targetUrl = (attempt === 0 && this._directUrl) ? this._directUrl : this.url;
                let resp = await fetch(targetUrl, {
                    headers: { Range: `bytes=${offset}-${endInclusive}` },
                    mode: 'cors',
                    credentials: 'omit',
                    cache: 'no-store',
                    signal: timeoutCtrl.signal,
                });

                // If a cached signed CDN URL expired (401/403/404/429), re-resolve via primary URL immediately
                if (this._directUrl && targetUrl === this._directUrl &&
                    (resp.status === 401 || resp.status === 403 || resp.status === 404 || resp.status === 429)) {
                    this._directUrl = null;
                    resetStallTimer(10000);
                    resp = await fetch(this.url, {
                        headers: { Range: `bytes=${offset}-${endInclusive}` },
                        mode: 'cors',
                        credentials: 'omit',
                        cache: 'no-store',
                        signal: timeoutCtrl.signal,
                    });
                }

                if (resp.status !== 206 && resp.status !== 200) {
                    throw new Error(`HTTP ${resp.status} fetching bytes=${offset}-${endInclusive}`);
                }

                if (resp.url && resp.url !== this.url && !this._directUrl) {
                    this._directUrl = resp.url;
                }

                // Stream response body with per-chunk 6s inactivity watchdog so a stalled
                // HTTP/2 stream aborts cleanly without dropping normal CDN jitter spikes.
                let buf;
                if (resp.body && typeof resp.body.getReader === 'function' && resp.status === 206) {
                    const reader = resp.body.getReader();
                    activeReader = reader;
                    const out = new Uint8Array(length);
                    let filled = 0;
                    resetStallTimer(6000);
                    try {
                        while (true) {
                            const { done, value } = await reader.read();
                            if (done) break;
                            if (value && value.byteLength > 0) {
                                resetStallTimer(6000);
                                this._recordBytes(value.byteLength);
                                const take = Math.min(value.byteLength, length - filled);
                                if (take > 0) {
                                    out.set(take === value.byteLength ? value : value.subarray(0, take), filled);
                                    filled += take;
                                }
                            }
                        }
                    } finally {
                        activeReader = null;
                        try { reader.releaseLock(); } catch {}
                    }
                    buf = filled === length ? out : out.subarray(0, filled);
                } else {
                    resetStallTimer(15000);
                    buf = new Uint8Array(await resp.arrayBuffer());
                    this._recordBytes(buf.byteLength);
                }

                this.totalRequests++;
                this.totalBytesFetched += buf.byteLength;

                if (resp.status === 200 && buf.byteLength === this.size) {
                    this._fullFallback = buf;
                    return buf.subarray(offset, offset + length);
                }

                if (buf.byteLength < length) {
                    throw new Error(`Truncated HTTP 206 response (${buf.byteLength}/${length} bytes)`);
                }

                this._putCache(offset, buf);
                return buf;
            } catch (err) {
                lastErr = err;
                if (signal?.aborted) {
                    const abortErr = new Error('Range read aborted');
                    abortErr.name = 'AbortError';
                    throw abortErr;
                }
                // Clear cached signed CDN URL on failure/stall so retry opens a fresh stream
                this._directUrl = null;
                if (attempt + 1 < maxAttempts) {
                    await new Promise((r) => setTimeout(r, 250 * (attempt + 1)));
                }
            } finally {
                clearTimeout(timer);
                if (signal) signal.removeEventListener('abort', onCallerAbort);
            }
        }

        throw lastErr || new Error(`Failed fetching bytes=${offset}-${endInclusive}`);
    }

    _putCache(offset, data) {
        if (data.byteLength > this.maxCacheBytes) return;
        const key = `${offset}:${data.byteLength}`;
        if (this.cache.has(key)) return;
        while (this.cachedBytes + data.byteLength > this.maxCacheBytes && this.cache.size > 0) {
            const oldestKey = this.cache.keys().next().value;
            const oldest = this.cache.get(oldestKey);
            this.cache.delete(oldestKey);
            this.cachedBytes -= oldest.length;
        }
        this.cache.set(key, { offset, length: data.byteLength, data });
        this.cachedBytes += data.byteLength;
    }

    setMaxCacheBytes(bytes) {
        this.maxCacheBytes = Math.max(64 * 1024 * 1024, Math.floor(bytes));
        while (this.cachedBytes > this.maxCacheBytes && this.cache.size > 0) {
            const oldestKey = this.cache.keys().next().value;
            const oldest = this.cache.get(oldestKey);
            this.cache.delete(oldestKey);
            this.cachedBytes -= oldest.length;
        }
    }

    clearCache() {
        this.cache.clear();
        this.cachedBytes = 0;
    }
}

export class FileByteSource {
    /** @param {File|Blob} file */
    constructor(file) {
        this.file = file;
        this.size = file.size;
        this.supportsRanges = true;
        this.totalRequests = 0;
        this.totalBytesFetched = 0;
    }

    async open() {
        this.size = this.file.size;
        return this.size;
    }

    async read(offset, length) {
        const start = Math.max(0, Math.min(offset, this.size));
        const end = Math.max(start, Math.min(start + length, this.size));
        const ab = await this.file.slice(start, end).arrayBuffer();
        this.totalRequests++;
        this.totalBytesFetched += ab.byteLength;
        return new Uint8Array(ab);
    }

    prefetch() {}
    cancelPrefetches() {}
    isRangeCached() { return true; }
    get inFlightCount() { return 0; }
    get cachedBytes() { return 0; }
    get maxCacheBytes() { return 0; }
    getThroughputMbps() { return 0; }
    setMaxCacheBytes() {}
    clearCache() {}
}
