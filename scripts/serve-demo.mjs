#!/usr/bin/env node
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Zero-dependency static HTTP server supporting HTTP 206 Byte-Range requests
// for testing multi-gigabyte .OSV streaming locally.

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const port = Number(process.env.PORT || 8089);

const MIME = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.wasm': 'application/wasm',
    '.wgsl': 'text/plain; charset=utf-8',
    '.glsl': 'text/plain; charset=utf-8',
    '.osv': 'video/mp4',
    '.lrf': 'video/mp4',
    '.mp4': 'video/mp4',
    '.json': 'application/json',
};

const server = http.createServer((req, res) => {
    const rawUrl = (req.url || '/').split('?')[0];
    const relPath = rawUrl === '/' ? '/web/index.html' : decodeURIComponent(rawUrl);
    const fullPath = path.resolve(rootDir, '.' + relPath);

    if (!fullPath.startsWith(rootDir)) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
    }

    let stat;
    try {
        stat = fs.statSync(fullPath);
        if (stat.isDirectory()) {
            res.writeHead(302, { Location: rawUrl.replace(/\/?$/, '/index.html') });
            res.end();
            return;
        }
    } catch {
        res.writeHead(404);
        res.end('Not Found');
        return;
    }

    const ext = path.extname(fullPath).toLowerCase();
    const contentType = MIME[ext] || 'application/octet-stream';
    const commonHeaders = {
        'Content-Type': contentType,
        'Accept-Ranges': 'bytes',
        'Access-Control-Allow-Origin': '*',
        'Cache-Control': 'no-cache',
    };

    if (req.method === 'HEAD') {
        res.writeHead(200, { ...commonHeaders, 'Content-Length': stat.size });
        res.end();
        return;
    }

    const range = req.headers.range;
    if (range) {
        const m = range.match(/bytes=(\d*)-(\d*)/);
        if (m) {
            const start = m[1] ? Number(m[1]) : 0;
            const end = m[2] ? Math.min(Number(m[2]), stat.size - 1) : stat.size - 1;
            if (start >= stat.size || start > end) {
                res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
                res.end();
                return;
            }
            const chunkLen = end - start + 1;
            res.writeHead(206, {
                ...commonHeaders,
                'Content-Range': `bytes ${start}-${end}/${stat.size}`,
                'Content-Length': chunkLen,
            });
            fs.createReadStream(fullPath, { start, end }).pipe(res);
            return;
        }
    }

    res.writeHead(200, { ...commonHeaders, 'Content-Length': stat.size });
    fs.createReadStream(fullPath).pipe(res);
});

server.listen(port, '127.0.0.1', () => {
    console.log(`[osv-serve] Serving ${rootDir}`);
    console.log(`[osv-serve] Open http://127.0.0.1:${port}/web/index.html`);
});
