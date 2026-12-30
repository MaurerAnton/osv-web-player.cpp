// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Random-access byte source for streaming multi-gigabyte .OSV files via HTTP
// Range requests (with bounded LRU block cache) or local File.slice() reads.

export class HttpRangeSource {
    /**
     * @param {string} url
     * @param {number} maxCacheBytes
     */
    constructor(url, maxCacheBytes = 96 * 1024 * 1024) {
        this.url = url;
        this.size = 0;
        this.supportsRanges = false;
        this.maxCacheBytes = maxCacheBytes;
        this.cachedBytes = 0;
        /** @type {Map<string, {offset: number, length: number, data: Uint8Array}>} */
        this.cache = new Map();
        this.totalRequests = 0;
        this.totalBytesFetched = 0;
        this._fullFallback = null;
    }

    async open() {
        // First try HEAD for Content-Length & Accept-Ranges
        try {
            const head = await fetch(this.url, { method: 'HEAD' });
            if (head.ok) {
                const len = Number(head.headers.get('content-length') || 0);
                const ar = (head.headers.get('accept-ranges') || '').toLowerCase();
                if (len > 0) {
                    this.size = len;
                    this.supportsRanges = ar.includes('bytes');
                }
            }
        } catch {
            // Some CORS configs block HEAD; probe with 1-byte Range request below
        }

        if (!this.size || !this.supportsRanges) {
            const resp = await fetch(this.url, {
                headers: { Range: 'bytes=0-0' },
            });
            if (resp.status === 206) {
                const cr = resp.headers.get('content-range') || '';
                const m = cr.match(/\/(\d+)$/);
                if (m) {
                    this.size = Number(m[1]);
                    this.supportsRanges = true;
                }
                await resp.arrayBuffer();
            } else if (resp.ok) {
                // Static server ignored Range header and sent the whole file (fine for small clips)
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

    /**
     * Fetch byte range [offset, offset + length) with LRU reuse.
     * @param {number} offset
     * @param {number} length
     * @param {AbortSignal} [signal]
     * @returns {Promise<Uint8Array>}
     */
    async read(offset, length, signal) {
        const clampedOff = Math.max(0, Math.min(offset, this.size));
        const clampedLen = Math.max(0, Math.min(length, this.size - clampedOff));
        if (clampedLen === 0) return new Uint8Array(0);

        if (this._fullFallback) {
            return this._fullFallback.subarray(clampedOff, clampedOff + clampedLen);
        }

        // Check if any cached span fully covers [clampedOff, clampedOff + clampedLen)
        for (const [key, entry] of this.cache) {
            if (clampedOff >= entry.offset && clampedOff + clampedLen <= entry.offset + entry.length) {
                // Refresh LRU order
                this.cache.delete(key);
                this.cache.set(key, entry);
                const rel = clampedOff - entry.offset;
                return entry.data.subarray(rel, rel + clampedLen);
            }
        }

        const endInclusive = clampedOff + clampedLen - 1;
        const resp = await fetch(this.url, {
            headers: { Range: `bytes=${clampedOff}-${endInclusive}` },
            signal,
        });
        if (resp.status !== 206 && resp.status !== 200) {
            throw new Error(`HTTP ${resp.status} fetching range ${clampedOff}-${endInclusive}`);
        }
        const buf = new Uint8Array(await resp.arrayBuffer());
        this.totalRequests++;
        this.totalBytesFetched += buf.byteLength;

        if (resp.status === 200 && buf.byteLength === this.size) {
            this._fullFallback = buf;
            return buf.subarray(clampedOff, clampedOff + clampedLen);
        }

        this._putCache(clampedOff, buf);
        return buf.byteLength > clampedLen ? buf.subarray(0, clampedLen) : buf;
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

    clearCache() {}
}
