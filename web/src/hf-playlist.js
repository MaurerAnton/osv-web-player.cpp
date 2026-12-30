// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Dynamic HuggingFace Dataset chronological playlist discovery and unified
// continuous single-video timeline mapper for seamless multi-clip .OSV streaming.

/**
 * Extract capture timestamp and sequence counter from DJI/CAM filenames:
 *   e.g. CAM_20261229164113_0002_D.OSV -> 2026-12-29 16:41:13, seq=2
 *        DJI_20261229171114_0003_D.OSV -> 2026-12-29 17:11:14, seq=3
 * Falls back gracefully to ISO date patterns or natural path ordering.
 */
export function parseChronologicalKey(filePath) {
    const base = filePath.split('/').pop() || filePath;
    const dji = base.match(/(?:CAM|DJI|OSV)[_-]?(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?:[_-](\d+))?/i);
    if (dji) {
        const [, y, mo, d, h, mi, s, seq] = dji;
        const tsMs = Date.UTC(Number(y), Number(mo) - 1, Number(d), Number(h), Number(mi), Number(s));
        return {
            hasTimestamp: true,
            timestampMs: tsMs,
            sequence: seq ? Number(seq) : 0,
            label: `${y}-${mo}-${d} ${h}:${mi}:${s}`,
            baseName: base,
        };
    }

    const iso = base.match(/(\d{4})[-_](\d{2})[-_](\d{2})[T _-]?(\d{2})[-_:]?(\d{2})[-_:]?(\d{2})/);
    if (iso) {
        const [, y, mo, d, h, mi, s] = iso;
        const tsMs = Date.UTC(Number(y), Number(mo) - 1, Number(d), Number(h), Number(mi), Number(s));
        return {
            hasTimestamp: true,
            timestampMs: tsMs,
            sequence: 0,
            label: `${y}-${mo}-${d} ${h}:${mi}:${s}`,
            baseName: base,
        };
    }

    return {
        hasTimestamp: false,
        timestampMs: Number.MAX_SAFE_INTEGER,
        sequence: 0,
        label: base.replace(/\.(osv|lrf|mp4)$/i, ''),
        baseName: base,
    };
}

/**
 * Query the public HuggingFace Hub API directly from the browser (CORS) to list
 * every .OSV clip in `datasetId` sorted chronologically. Any future uploads to the
 * dataset appear automatically without touching the static web host.
 *
 * @param {string} datasetId e.g. "drivesim/city_8k60_360"
 * @param {string} [branch="main"]
 */
export async function fetchHfDatasetClips(datasetId, branch = 'main') {
    const cleanRepo = datasetId.replace(/^https?:\/\/huggingface\.co\/datasets\//i, '').replace(/\/tree\/.*$/, '').replace(/^\/+|\/+$/g, '');
    const apiUrl = `https://huggingface.co/api/datasets/${cleanRepo}/tree/${encodeURIComponent(branch)}?recursive=true`;
    const resp = await fetch(apiUrl, { mode: 'cors', credentials: 'omit' });
    if (!resp.ok) {
        throw new Error(`HuggingFace Hub API returned HTTP ${resp.status} for ${cleanRepo}`);
    }
    const entries = await resp.json();
    if (!Array.isArray(entries)) {
        throw new Error(`Unexpected HuggingFace tree response for ${cleanRepo}`);
    }

    const resolveUrlFor = (relPath) => {
        const encoded = relPath.split('/').map(encodeURIComponent).join('/');
        return `https://huggingface.co/datasets/${cleanRepo}/resolve/${encodeURIComponent(branch)}/${encoded}`;
    };

    // Index companion .LRF proxy files by full stem, basename stem, and capture timestamp+seq
    // so .LRF files work whether placed next to .OSV files, inside an lrf/ subfolder, or with
    // differing camera suffixes (e.g. _D.OSV paired with _L.LRF).
    const lrfByPathStem = new Map();
    const lrfByBaseStem = new Map();
    const lrfByChrono = new Map();
    const allLrfs = [];
    for (const item of entries) {
        if (item.type !== 'file' || !/\.lrf$/i.test(item.path)) continue;
        const size = Number(item.size || item.lfs?.size || 0);
        if (size <= 0) continue;
        const meta = parseChronologicalKey(item.path);
        const pathStem = item.path.replace(/\.lrf$/i, '').toLowerCase();
        const baseStem = meta.baseName.replace(/\.lrf$/i, '').toLowerCase();
        const rec = {
            path: item.path,
            url: resolveUrlFor(item.path),
            size,
            baseName: meta.baseName,
            meta,
            matched: false,
        };
        allLrfs.push(rec);
        lrfByPathStem.set(pathStem, rec);
        if (!lrfByBaseStem.has(baseStem)) lrfByBaseStem.set(baseStem, rec);
        if (meta.hasTimestamp) {
            const cKey = `${meta.timestampMs}:${meta.sequence}`;
            if (!lrfByChrono.has(cKey)) lrfByChrono.set(cKey, rec);
        }
    }

    const clips = [];
    for (const item of entries) {
        if (item.type !== 'file' || !/\.osv$/i.test(item.path)) continue;
        const size = Number(item.size || item.lfs?.size || 0);
        if (size <= 0) continue;
        const meta = parseChronologicalKey(item.path);
        const pathStem = item.path.replace(/\.osv$/i, '').toLowerCase();
        const baseStem = meta.baseName.replace(/\.osv$/i, '').toLowerCase();
        const chronoKey = meta.hasTimestamp ? `${meta.timestampMs}:${meta.sequence}` : null;

        let lrf = lrfByPathStem.get(pathStem) || lrfByBaseStem.get(baseStem) ||
            (chronoKey ? lrfByChrono.get(chronoKey) : null) || null;
        if (lrf && lrf.matched) lrf = null;
        if (lrf) lrf.matched = true;

        clips.push({
            path: item.path,
            url: resolveUrlFor(item.path),
            size,
            lrfPath: lrf ? lrf.path : null,
            lrfUrl: lrf ? lrf.url : null,
            lrfSize: lrf ? lrf.size : 0,
            lrfBaseName: lrf ? lrf.baseName : null,
            hasTimestamp: meta.hasTimestamp,
            timestampMs: meta.timestampMs,
            sequence: meta.sequence,
            label: meta.label,
            baseName: meta.baseName,
            // Default estimate (~28 MB/s = 224 Mbps for 8K60 10-bit); refined immediately on moov probe
            durationUs: Math.max(1e6, (size / (28 * 1024 * 1024)) * 1e6),
            durationExact: false,
            startUs: 0,
        });
    }

    // Include any standalone .LRF clips that have no companion .OSV yet (only played in Auto/LRF,
    // strictly skipped in OSV-Only mode!)
    for (const lrf of allLrfs) {
        if (lrf.matched) continue;
        const meta = lrf.meta;
        clips.push({
            path: lrf.path,
            url: null,
            size: 0,
            lrfPath: lrf.path,
            lrfUrl: lrf.url,
            lrfSize: lrf.size,
            lrfBaseName: lrf.baseName,
            hasTimestamp: meta.hasTimestamp,
            timestampMs: meta.timestampMs,
            sequence: meta.sequence,
            label: meta.label,
            baseName: lrf.baseName,
            // Typical DJI Osmo 360 .LRF bitrate (~2.5 MB/s = 20 Mbps)
            durationUs: Math.max(1e6, (lrf.size / (2.5 * 1024 * 1024)) * 1e6),
            durationExact: false,
            startUs: 0,
        });
    }

    // Chronological order: capture timestamp -> camera sequence number -> natural path
    clips.sort((a, b) => {
        if (a.timestampMs !== b.timestampMs) return a.timestampMs - b.timestampMs;
        if (a.sequence !== b.sequence) return a.sequence - b.sequence;
        return a.path.localeCompare(b.path, undefined, { numeric: true, sensitivity: 'base' });
    });

    if (clips.length === 0) {
        throw new Error(`No .OSV or .LRF video files found in HuggingFace dataset ${cleanRepo}`);
    }

    return {
        datasetId: cleanRepo,
        branch,
        clips,
        hasAnyOsv: clips.some((c) => Boolean(c.url)),
        hasAnyLrf: clips.some((c) => Boolean(c.lrfUrl)),
    };
}

/**
 * Maps an ordered array of .OSV clips onto one continuous single-video timeline.
 */
export class ConcatenatedTimeline {
    constructor(clips = []) {
        this.clips = clips;
        this.totalDurationUs = 0;
        this.totalSizeBytes = 0;
        this.recompute();
    }

    setExactDuration(index, durationUs) {
        const clip = this.clips[index];
        if (!clip || !Number.isFinite(durationUs) || durationUs <= 0) return;
        clip.durationUs = durationUs;
        clip.durationExact = true;

        // Refine unprobed clips using measured average bytes/us for OSV clips and LRF-only clips separately
        let exactOsvBytes = 0, exactOsvDurUs = 0;
        let exactLrfBytes = 0, exactLrfDurUs = 0;
        for (const c of this.clips) {
            if (!c.durationExact || c.durationUs <= 0) continue;
            if (c.size > 0) {
                exactOsvBytes += c.size;
                exactOsvDurUs += c.durationUs;
            } else if (c.lrfSize > 0) {
                exactLrfBytes += c.lrfSize;
                exactLrfDurUs += c.durationUs;
            }
        }
        if (exactOsvBytes > 0 && exactOsvDurUs > 0) {
            const bytesPerUs = exactOsvBytes / exactOsvDurUs;
            for (const c of this.clips) {
                if (!c.durationExact && c.size > 0) {
                    c.durationUs = Math.max(1e6, c.size / bytesPerUs);
                }
            }
        }
        if (exactLrfBytes > 0 && exactLrfDurUs > 0) {
            const bytesPerUs = exactLrfBytes / exactLrfDurUs;
            for (const c of this.clips) {
                if (!c.durationExact && c.size === 0 && c.lrfSize > 0) {
                    c.durationUs = Math.max(1e6, c.lrfSize / bytesPerUs);
                }
            }
        }
        this.recompute();
    }

    recompute() {
        let cursor = 0;
        let totalBytes = 0;
        let totalLrfBytes = 0;
        for (const c of this.clips) {
            c.startUs = cursor;
            cursor += c.durationUs;
            totalBytes += c.size || 0;
            totalLrfBytes += c.lrfSize || 0;
        }
        this.totalDurationUs = Math.max(cursor, 1);
        this.totalSizeBytes = totalBytes;
        this.totalLrfSizeBytes = totalLrfBytes;
    }

    /**
     * Convert a global timeline timestamp into { clipIndex, localTimeUs }.
     */
    resolveGlobalUs(globalUs) {
        if (this.clips.length === 0) return { clipIndex: 0, localTimeUs: 0 };
        const clamped = Math.max(0, Math.min(globalUs, this.totalDurationUs));
        for (let i = 0; i < this.clips.length; i++) {
            const c = this.clips[i];
            if (clamped < c.startUs + c.durationUs || i === this.clips.length - 1) {
                return {
                    clipIndex: i,
                    localTimeUs: Math.max(0, Math.min(clamped - c.startUs, Math.max(0, c.durationUs - 1000))),
                };
            }
        }
        const last = this.clips.length - 1;
        return { clipIndex: last, localTimeUs: 0 };
    }

    toGlobalUs(clipIndex, localTimeUs) {
        const c = this.clips[clipIndex];
        if (!c) return Math.max(0, localTimeUs);
        return Math.min(this.totalDurationUs, c.startUs + Math.max(0, localTimeUs));
    }

    /**
     * Normalized [0..1] boundary markers between concatenated clips.
     */
    boundaryFractions() {
        if (this.clips.length <= 1 || this.totalDurationUs <= 0) return [];
        const out = [];
        for (let i = 1; i < this.clips.length; i++) {
            out.push({
                index: i,
                fraction: this.clips[i].startUs / this.totalDurationUs,
                label: this.clips[i].label,
            });
        }
        return out;
    }
}
