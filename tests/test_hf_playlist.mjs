// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Live integration test verifying HuggingFace dataset chronological discovery,
// direct CORS HTTP 206 Range streaming + signed CDN reuse, and seamless
// ConcatenatedTimeline mapping across BOTH real 50 GB & 46 GB DJI Osmo 360 II clips.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { ConcatenatedTimeline, fetchHfDatasetClips, parseChronologicalKey } from '../web/src/hf-playlist.js';
import { HttpRangeSource } from '../web/src/range-source.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

// 1. Unit check chronological filename sorting
const kA = parseChronologicalKey('CAM_20261229164113_0002_D.OSV');
const kB = parseChronologicalKey('CAM_20261229171114_0003_D.OSV');
assert.ok(kA.hasTimestamp && kB.hasTimestamp);
assert.ok(kA.timestampMs < kB.timestampMs, 'Clip A must sort chronologically before Clip B');
console.log(`[PASS] Chronological key parser: ${kA.label} < ${kB.label}`);

// 2. Discover live HuggingFace dataset clips via Hub API
const { clips } = await fetchHfDatasetClips('drivesim/city_8k60_360', 'main');
assert.ok(clips.length >= 2, `Expected >= 2 OSV clips, found ${clips.length}`);
console.log(`[PASS] Discovered ${clips.length} chronological .OSV clips in drivesim/city_8k60_360:`);
for (const c of clips) {
    console.log(`       - ${c.path} (${(c.size / (1024 ** 3)).toFixed(2)} GiB, ${c.label})`);
}

// 3. Initialize BOTH real multi-GB .OSV clips through compiled dist/osv_core.wasm via HTTP 206!
const wasmBytes = fs.readFileSync(path.join(rootDir, 'dist', 'osv_core.wasm'));
const wasmMod = await WebAssembly.compile(wasmBytes);
const timeline = new ConcatenatedTimeline(clips);

for (let i = 0; i < clips.length; i++) {
    const clip = clips[i];
    const src = new HttpRangeSource(clip.url, { knownSize: clip.size });
    await src.open();

    const { exports: ex } = await WebAssembly.instantiate(wasmMod, {});
    const readC = (p) => {
        if (!p) return '';
        const m = new Uint8Array(ex.memory.buffer);
        let e = p;
        while (m[e]) e++;
        return new TextDecoder().decode(m.subarray(p, e));
    };

    const eng = ex.osv_engine_create(clip.size);
    const reqScratch = ex.osv_wasm_alloc(16);
    let steps = 0;
    while (ex.osv_engine_next_init_request(eng, reqScratch, reqScratch + 8)) {
        const dv = new DataView(ex.memory.buffer, reqScratch, 16);
        const off = dv.getFloat64(0, true);
        const len = dv.getFloat64(8, true);
        const bytes = await src.read(off, len);
        const bp = ex.osv_wasm_alloc(bytes.byteLength);
        new Uint8Array(ex.memory.buffer, bp, bytes.byteLength).set(bytes);
        const ok = ex.osv_engine_feed_init_chunk(eng, off, bp, bytes.byteLength);
        ex.osv_wasm_free(bp);
        assert.equal(ok, 1, `Clip ${i} init failed: ${readC(ex.osv_engine_error(eng))}`);
        steps++;
        assert.ok(steps <= 6, `Unexpectedly many init steps (${steps}) for ${clip.path}`);
    }
    ex.osv_wasm_free(reqScratch);
    assert.equal(ex.osv_engine_phase(eng), 4, `Clip ${i} did not reach Ready phase`);

    const ip = ex.osv_wasm_alloc(80);
    assert.equal(ex.osv_engine_get_clip_info(eng, ip), 1);
    const iv = new DataView(ex.memory.buffer, ip, 80);
    const w = iv.getUint32(0, true);
    const h = iv.getUint32(4, true);
    const bd = iv.getUint32(8, true);
    const schema = iv.getUint32(40, true);
    const colorMode = iv.getInt32(44, true);
    const extriMode = iv.getInt32(48, true);
    const hasCal = iv.getUint32(56, true);
    const durUs = iv.getFloat64(64, true);
    const fps = iv.getFloat64(72, true);
    const codec = readC(ex.osv_engine_get_string(eng, 3));
    const product = readC(ex.osv_engine_get_string(eng, 0));
    ex.osv_wasm_free(ip);
    ex.osv_engine_destroy(eng);

    assert.equal(w, 3840);
    assert.equal(h, 3840);
    assert.equal(bd, 10);
    assert.equal(schema, 2, 'Expected Osmo360II schema');
    assert.equal(colorMode, 0, 'Expected Normal color mode (0)');
    assert.equal(extriMode, 0, 'Expected Bare lenses (0)');
    assert.equal(hasCal, 1, 'Expected embedded Kannala-Brandt calibration');
    assert.ok(codec.startsWith('hvc1.2.4.H186'), `Unexpected codec ${codec}`);
    assert.ok(src._directUrl && src._directUrl.includes('cdn.hf.co'), 'Expected signed HF CDN URL reuse');

    timeline.setExactDuration(i, durUs);
    console.log(
        `[PASS] Clip ${i + 1}/${clips.length} (${product}, ${codec}): ${w}x${h}x2 ${bd}-bit @ ${fps.toFixed(2)}fps, ` +
        `dur=${(durUs / 1e6).toFixed(1)}s, init=${steps} CORS 206 reqs (${(src.totalBytesFetched / (1024 * 1024)).toFixed(2)} MiB)`
    );
}

// 4. Verify unified continuous timeline mapping across clip boundaries
const totalSec = timeline.totalDurationUs / 1e6;
assert.ok(totalSec > 3000, `Expected >50 min total continuous duration, got ${totalSec.toFixed(1)}s`);
const rStart = timeline.resolveGlobalUs(10e6);
assert.equal(rStart.clipIndex, 0);
assert.equal(rStart.localTimeUs, 10e6);
const boundaryUs = clips[0].durationUs;
const rCross = timeline.resolveGlobalUs(boundaryUs + 15e6);
assert.equal(rCross.clipIndex, 1);
assert.ok(Math.abs(rCross.localTimeUs - 15e6) < 1000);
console.log(
    `[PASS] Unified continuous timeline verified: ${(totalSec / 60).toFixed(2)} min total ` +
    `(${(timeline.totalSizeBytes / (1024 ** 3)).toFixed(2)} GiB), boundary at ${(boundaryUs / 1e6).toFixed(1)}s`
);

// 5. Verify LRF duration refinement never corrupts OSV bitrate estimation on mixed timelines
const synthetic = new ConcatenatedTimeline([
    { path: 'CAM_20261229164113_0002_D.OSV', url: 'https://x/a.osv', size: 50e9, lrfUrl: 'https://x/a.lrf', lrfSize: 2e9, label: 'A', durationUs: 1000e6, durationExact: false, startUs: 0 },
    { path: 'CAM_20261229171114_0003_D.OSV', url: 'https://x/b.osv', size: 25e9, lrfUrl: 'https://x/b.lrf', lrfSize: 1e9, label: 'B', durationUs: 1000e6, durationExact: false, startUs: 0 },
]);
synthetic.setExactDuration(0, 1800e6);
assert.ok(Math.abs(synthetic.clips[1].durationUs - 900e6) < 1e6, 'Second clip duration should scale proportionally by OSV bytes');
assert.equal(synthetic.totalLrfSizeBytes, 3e9);
console.log('[PASS] Companion .LRF + .OSV timeline bitrate scaling verified');
