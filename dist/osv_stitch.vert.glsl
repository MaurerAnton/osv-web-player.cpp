#version 300 es
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
// Fullscreen triangle vertex shader for WebGL2 dual-fisheye OSV renderer.

precision highp float;

out vec2 v_uv;

void main() {
    vec2 pos = vec2(
        (gl_VertexID == 1) ? 3.0 : -1.0,
        (gl_VertexID == 2) ? 3.0 : -1.0
    );
    gl_Position = vec4(pos, 0.0, 1.0);
    v_uv = vec2(0.5 * (pos.x + 1.0), 0.5 * (1.0 - pos.y));
}
