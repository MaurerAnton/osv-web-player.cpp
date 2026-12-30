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

    // Index any companion .LRF proxy files by stem name
    const lrfMap = new Map();
    for (const item of entries) {
        if (item.type === 'file' && /\.lrf$/i.test(item.path)) {
            const stem = item.path.replace(/\.lrf$/i, '').toLowerCase();
            lrfMap.set(stem, {
                url: resolveUrlFor(item.path),
                size: Number(item.size || item.lfs?.size || 0),
            });
        }
    }

    const osvClips = [];
    for (const item of entries) {
        if (item.type !== 'file' || !/\.osv$/i.test(item.path)) continue;
        const size = Number(item.size || item.lfs?.size || 0);
        if (size <= 0) continue;
        const meta = parseChronologicalKey(item.path);
        const stem = item.path.replace(/\.osv$/i, '').toLowerCase();
        const lrf = lrfMap.get(stem) || null;
        osvClips.push({
            path: item.path,
            url: resolveUrlFor(item.path),
            size,
            lrfUrl: lrf ? lrf.url : null,
            lrfSize: lrf ? lrf.size : 0,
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

    // Chronological order: capture timestamp -> camera sequence number -> natural path
    osvClips.sort((a, b) => {
        if (a.timestampMs !== b.timestampMs) return a.timestampMs - b.timestampMs;
        if (a.sequence !== b.sequence) return a.sequence - b.sequence;
        return a.path.localeCompare(b.path, undefined, { numeric: true, sensitivity: 'base' });
    });

    if (osvClips.length === 0) {
        throw new Error(`No .OSV video files found in HuggingFace dataset ${cleanRepo}`);
    }

    return {
        datasetId: cleanRepo,
        branch,
        clips: osvClips,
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

        // Refine unprobed clips using measured average bytes/us from probed clips
        let exactBytes = 0;
        let exactDurUs = 0;
        for (const c of this.clips) {
            if (c.durationExact && c.size > 0 && c.durationUs > 0) {
                exactBytes += c.size;
                exactDurUs += c.durationUs;
            }
        }
        if (exactBytes > 0 && exactDurUs > 0) {
            const bytesPerUs = exactBytes / exactDurUs;
            for (const c of this.clips) {
                if (!c.durationExact && c.size > 0) {
                    c.durationUs = Math.max(1e6, c.size / bytesPerUs);
                }
            }
        }
        this.recompute();
    }

    recompute() {
        let cursor = 0;
        let totalBytes = 0;
        for (const c of this.clips) {
            c.startUs = cursor;
            cursor += c.durationUs;
            totalBytes += c.size || 0;
        }
        this.totalDurationUs = Math.max(cursor, 1);
        this.totalSizeBytes = totalBytes;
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
