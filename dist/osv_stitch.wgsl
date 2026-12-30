// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// WebGPU WGSL 10-bit HDR dual-fisheye stitcher, Kannala-Brandt 5-term remapper,
// D-Log M / HLG scene-linear color pipeline, and eye-offset 360 reframer.
// Reads the exact 400-byte (25 x vec4<f32>) uniform buffer packed by C++ WASM.

@group(0) @binding(0) var<uniform> u: array<vec4<f32>, 25>;
@group(0) @binding(1) var tex_sampler: sampler;
@group(0) @binding(2) var tex_lens0: texture_external;
@group(0) @binding(3) var tex_lens1: texture_external;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    // Top-left (0, 0) to bottom-right (1, 1) screen coordinates
    out.uv = vec2<f32>(0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y));
    return out;
}

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const HALF_PI: f32 = 1.57079632679;

fn mul_mat3(r0: vec3<f32>, r1: vec3<f32>, r2: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(r0, v), dot(r1, v), dot(r2, v));
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) { return x / 12.92; }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = max(c, 0.0);
    if (x <= 0.0031308) { return x * 12.92; }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn hlg_to_linear_ch(c: f32) -> f32 {
    let e = clamp(c, 0.0, 1.0);
    if (e <= 0.5) {
        return (e * e) / 3.0;
    }
    return (exp((e - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
}

fn dlogm_to_linear_ch(c: f32) -> f32 {
    let a = u[19]; // scale, y_shift, x_shift, cut
    let b = u[20]; // slope1, intercept1, slope2, mid_gray_scale
    let code = clamp(c, 0.0, 1.0);
    let tmp = exp2(a.x * code + a.y) + a.z;
    let v = select(tmp * b.z, tmp * b.x + b.y, tmp < a.w);
    return max(v * b.w, 0.0);
}

fn decode_input_linear(rgb: vec3<f32>, in_mode: f32) -> vec3<f32> {
    if (in_mode > 1.5) {
        return vec3<f32>(hlg_to_linear_ch(rgb.r), hlg_to_linear_ch(rgb.g), hlg_to_linear_ch(rgb.b));
    }
    if (in_mode > 0.5) {
        return vec3<f32>(dlogm_to_linear_ch(rgb.r), dlogm_to_linear_ch(rgb.g), dlogm_to_linear_ch(rgb.b));
    }
    return vec3<f32>(srgb_to_linear_ch(rgb.r), srgb_to_linear_ch(rgb.g), srgb_to_linear_ch(rgb.b));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((v * (a * v + b)) / (v * (c * v + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_lens_protector(theta: f32) -> f32 {
    let t3 = theta * theta * theta;
    let t5 = t3 * theta * theta;
    return clamp(theta + 0.0178 * theta - 0.0029 * t3 + 0.00125 * t5, 0.0, PI);
}

struct LensSample {
    uv: vec2<f32>,
    theta: f32,
    weight: f32,
};

fn project_lens(
    d_body: vec3<f32>,
    r0: vec3<f32>, r1: vec3<f32>, r2: vec3<f32>,
    intr: vec4<f32>, k03: vec4<f32>, k4p: vec4<f32>,
    theta_max: f32, feather: f32, use_guard: bool
) -> LensSample {
    let dl = mul_mat3(r0, r1, r2, d_body);
    let rho = length(dl.xy);
    let theta = atan2(rho, dl.z);

    var eff_th = theta;
    if (use_guard) {
        eff_th = apply_lens_protector(theta);
    }

    let t2 = eff_th * eff_th;
    let poly = 1.0 + t2 * (k03.x + t2 * (k03.y + t2 * (k03.z + t2 * (k03.w + t2 * k4p.x))));
    let rd = eff_th * poly;

    var dir2 = vec2<f32>(0.0, 0.0);
    if (rho > 1e-6) {
        dir2 = dl.xy / rho;
    }

    let uv = vec2<f32>(intr.z + intr.x * rd * dir2.x, intr.w + intr.y * rd * dir2.y);

    // Smooth angular feathering + valid sensor bounds fade
    var w = 1.0 - smoothstep(theta_max - feather, theta_max, theta);
    let edge_x = min(uv.x, 1.0 - uv.x);
    let edge_y = min(uv.y, 1.0 - uv.y);
    let border = smoothstep(0.001, 0.012, min(edge_x, edge_y));
    w = w * border;

    return LensSample(uv, theta, w);
}

fn finish_color(lin_in: vec3<f32>, out_mode: f32, exposure: f32, saturation: f32) -> vec3<f32> {
    var col = mul_mat3(u[21].xyz, u[22].xyz, u[23].xyz, lin_in) * exposure;
    // Apply perceptual saturation in linear light
    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    col = max(mix(vec3<f32>(luma), col, saturation), vec3<f32>(0.0));

    if (out_mode > 1.5 && out_mode < 2.5) {
        // HDR Extended Linear (WebGPU rgba16float toneMapping: extended):
        // Preserve specular headroom > 1.0 while gently rolling off above HDR peak
        let peak = max(u[24].z / 203.0, 1.5);
        let soft = col / (vec3<f32>(1.0) + max(col - vec3<f32>(peak * 0.65), vec3<f32>(0.0)) / peak);
        return soft;
    }
    if (out_mode > 0.5 && out_mode < 1.5) {
        // Clean Rec.709 Standard tone map
        let mapped = col / (vec3<f32>(1.0) + col * 0.28);
        return vec3<f32>(linear_to_srgb_ch(mapped.r), linear_to_srgb_ch(mapped.g), linear_to_srgb_ch(mapped.b));
    }
    // Rec.709 Filmic (DJI Look)
    let filmic = aces_filmic(col * 1.12);
    return vec3<f32>(linear_to_srgb_ch(filmic.r), linear_to_srgb_ch(filmic.g), linear_to_srgb_ch(filmic.b));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let vp_w = u[0].x;
    let vp_h = u[0].y;
    let focal_px = u[0].z;
    let eye_d = u[0].w;

    let proj_mode = u[1].x;
    let video_layout = u[1].y;
    let in_mode = u[1].z;
    let out_mode = u[1].w;

    let theta_max = u[2].x;
    let feather = u[2].y;
    let use_guard = u[2].z > 0.5;
    let seam_bias = u[2].w;

    let exposure = u[3].x;
    let saturation = u[3].y;
    let gain0 = u[3].z;
    let gain1 = u[3].w;

    // Mode 2: Side-by-side raw dual-fisheye diagnostic view
    if (proj_mode > 1.5) {
        let is_right = in.uv.x >= 0.5;
        let local_uv = vec2<f32>(fract(in.uv.x * 2.0), in.uv.y);
        var raw = vec3<f32>(0.0);
        if (video_layout > 1.5 && video_layout < 2.5) {
            raw = textureSampleBaseClampToEdge(tex_lens0, tex_sampler, in.uv).rgb;
        } else if (is_right) {
            raw = textureSampleBaseClampToEdge(tex_lens1, tex_sampler, local_uv).rgb;
        } else {
            raw = textureSampleBaseClampToEdge(tex_lens0, tex_sampler, local_uv).rgb;
        }
        if (out_mode > 2.5) {
            return vec4<f32>(raw, 1.0);
        }
        let lin = decode_input_linear(raw, in_mode);
        return vec4<f32>(finish_color(lin, out_mode, exposure, saturation), 1.0);
    }

    // Generate 3D view ray (+X right, +Y forward, +Z up)
    var d_view = vec3<f32>(0.0, 1.0, 0.0);
    if (proj_mode > 0.5) {
        // Equirectangular 360 mode
        let lon = (in.uv.x - 0.5) * TWO_PI;
        let lat = (0.5 - in.uv.y) * PI;
        let clat = cos(lat);
        d_view = vec3<f32>(sin(lon) * clat, cos(lon) * clat, sin(lat));
    } else {
        // Generalized eye-offset projection (d=0 rectilinear .. d=1 stereographic)
        let px = in.uv.x * vp_w;
        let py = in.uv.y * vp_h;
        let nx = (px - 0.5 * vp_w) / focal_px;
        let ny = (0.5 * vp_h - py) / focal_px;
        let r = length(vec2<f32>(nx, ny));
        if (r > 1e-6) {
            let k = r / (1.0 + eye_d);
            let arg = (k * eye_d) / sqrt(1.0 + k * k);
            if (arg > 0.99999) {
                return vec4<f32>(0.01, 0.01, 0.015, 1.0);
            }
            let theta = atan(k) + asin(arg);
            let asymp = select(HALF_PI, acos(-eye_d), eye_d > 1e-5);
            if (theta >= asymp - 1e-4) {
                return vec4<f32>(0.01, 0.01, 0.015, 1.0);
            }
            let st = sin(theta);
            d_view = vec3<f32>(st * (nx / r), cos(theta), st * (ny / r));
        }
    }

    // Transform view ray -> camera body frame (includes IMU stabilization + user yaw/pitch/roll)
    let d_body = normalize(mul_mat3(u[4].xyz, u[5].xyz, u[6].xyz, d_view));

    // Single-track stitched equirectangular fallback (video_layout == 3)
    if (video_layout > 2.5) {
        let lon = atan2(d_body.x, d_body.y);
        let lat = asin(clamp(d_body.z, -1.0, 1.0));
        let eq_uv = vec2<f32>(lon / TWO_PI + 0.5, 0.5 - lat / PI);
        let raw = textureSampleBaseClampToEdge(tex_lens0, tex_sampler, eq_uv).rgb;
        if (out_mode > 2.5) {
            return vec4<f32>(raw, 1.0);
        }
        let lin = decode_input_linear(raw, in_mode);
        return vec4<f32>(finish_color(lin, out_mode, exposure, saturation), 1.0);
    }

    // Project body ray onto both Kannala-Brandt 5-term fisheye lenses
    let s0 = project_lens(d_body, u[7].xyz, u[8].xyz, u[9].xyz, u[13], u[14], u[15], theta_max, feather, use_guard);
    let s1 = project_lens(d_body, u[10].xyz, u[11].xyz, u[12].xyz, u[16], u[17], u[18], theta_max, feather, use_guard);

    // Map UV for side-by-side .LRF (layout == 2) vs dual-track .OSV (layout == 1)
    var uv0 = s0.uv;
    var uv1 = s1.uv;
    let is_lrf = (video_layout > 1.5 && video_layout < 2.5);
    if (is_lrf) {
        uv0 = vec2<f32>(clamp(s0.uv.x, 0.0, 1.0) * 0.5, clamp(s0.uv.y, 0.0, 1.0));
        uv1 = vec2<f32>(0.5 + clamp(s1.uv.x, 0.0, 1.0) * 0.5, clamp(s1.uv.y, 0.0, 1.0));
    }

    let raw0 = textureSampleBaseClampToEdge(tex_lens0, tex_sampler, uv0).rgb;
    let raw1 = select(
        textureSampleBaseClampToEdge(tex_lens1, tex_sampler, uv1).rgb,
        textureSampleBaseClampToEdge(tex_lens0, tex_sampler, uv1).rgb,
        is_lrf
    );

    // Smooth angular seam crossover favoring the lens closer to its optical axis
    let half_band = max(feather * 0.75, 0.015);
    let diff = (s0.theta - s1.theta) + seam_bias;
    let mix1 = smoothstep(-half_band, half_band, diff);
    let w0 = s0.weight * (1.0 - mix1);
    let w1 = s1.weight * mix1;
    let wsum = max(w0 + w1, 1e-6);

    var out_rgb = vec3<f32>(0.0);
    if (out_mode > 2.5) {
        // D-Log M Raw Passthrough (stitched directly in code space)
        out_rgb = (raw0 * w0 + raw1 * w1) / wsum;
    } else {
        // Blend strictly in scene-linear light to prevent dark/purple seam artifacts
        let lin0 = decode_input_linear(raw0, in_mode) * gain0;
        let lin1 = decode_input_linear(raw1, in_mode) * gain1;
        let lin_blend = (lin0 * w0 + lin1 * w1) / wsum;
        out_rgb = finish_color(lin_blend, out_mode, exposure, saturation);
    }

    // Optional diagnostic overlays: seam overlap band & spherical degree grid
    if (u[24].x > 0.5) {
        let seam_band = 1.0 - smoothstep(0.0, half_band * 1.4, abs(diff));
        out_rgb = mix(out_rgb, vec3<f32>(1.0, 0.15, 0.85), seam_band * 0.55);
    }
    if (u[24].y > 0.5) {
        let lon_d = abs(atan2(d_body.x, d_body.y) * 57.29578);
        let lat_d = abs(asin(clamp(d_body.z, -1.0, 1.0)) * 57.29578);
        let g_lon = abs((lon_d + 15.0) % 30.0 - 15.0);
        let g_lat = abs((lat_d + 7.5) % 15.0 - 7.5);
        if (g_lon < 0.35 || g_lat < 0.35) {
            out_rgb = mix(out_rgb, vec3<f32>(0.2, 0.95, 1.0), 0.45);
        }
    }

    return vec4<f32>(out_rgb, 1.0);
}
