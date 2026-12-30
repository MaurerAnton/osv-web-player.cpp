#version 300 es
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// WebGL2 GLSL ES 3.00 dual-fisheye 10-bit OSV stitcher & D-Log M / HLG color pipeline.
// Exact parity with osv_stitch.wgsl, reading the 25 x vec4 uniform array from C++ WASM.

precision highp float;

uniform vec4 u_params[25];
uniform sampler2D u_tex0;
uniform sampler2D u_tex1;

in vec2 v_uv;
out vec4 fragColor;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;
const float HALF_PI = 1.57079632679;

vec3 mulMat3(vec3 r0, vec3 r1, vec3 r2, vec3 v) {
    return vec3(dot(r0, v), dot(r1, v), dot(r2, v));
}

float srgbToLinearCh(float c) {
    float x = clamp(c, 0.0, 1.0);
    return (x <= 0.04045) ? (x / 12.92) : pow((x + 0.055) / 1.055, 2.4);
}

float linearToSrgbCh(float c) {
    float x = max(c, 0.0);
    return (x <= 0.0031308) ? (x * 12.92) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}

float hlgToLinearCh(float c) {
    float e = clamp(c, 0.0, 1.0);
    if (e <= 0.5) return (e * e) / 3.0;
    return (exp((e - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
}

float dlogmToLinearCh(float c) {
    vec4 a = u_params[19];
    vec4 b = u_params[20];
    float code = clamp(c, 0.0, 1.0);
    float tmp = exp2(a.x * code + a.y) + a.z;
    float v = (tmp < a.w) ? (tmp * b.x + b.y) : (tmp * b.z);
    return max(v * b.w, 0.0);
}

vec3 decodeInputLinear(vec3 rgb, float inMode) {
    if (inMode > 1.5) {
        return vec3(hlgToLinearCh(rgb.r), hlgToLinearCh(rgb.g), hlgToLinearCh(rgb.b));
    }
    if (inMode > 0.5) {
        return vec3(dlogmToLinearCh(rgb.r), dlogmToLinearCh(rgb.g), dlogmToLinearCh(rgb.b));
    }
    return vec3(srgbToLinearCh(rgb.r), srgbToLinearCh(rgb.g), srgbToLinearCh(rgb.b));
}

vec3 acesFilmic(vec3 x) {
    vec3 v = max(x, vec3(0.0));
    return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0);
}

float applyLensProtector(float theta) {
    float t3 = theta * theta * theta;
    float t5 = t3 * theta * theta;
    return clamp(theta + 0.0178 * theta - 0.0029 * t3 + 0.00125 * t5, 0.0, PI);
}

struct LensSample {
    vec2 uv;
    float theta;
    float weight;
};

LensSample projectLens(
    vec3 dBody,
    vec3 r0, vec3 r1, vec3 r2,
    vec4 intr, vec4 k03, vec4 k4p,
    float thetaMax, float feather, bool useGuard
) {
    vec3 dl = mulMat3(r0, r1, r2, dBody);
    float rho = length(dl.xy);
    float theta = atan(rho, dl.z);
    float effTh = useGuard ? applyLensProtector(theta) : theta;

    float t2 = effTh * effTh;
    float poly = 1.0 + t2 * (k03.x + t2 * (k03.y + t2 * (k03.z + t2 * (k03.w + t2 * k4p.x))));
    float rd = effTh * poly;

    vec2 dir2 = (rho > 1e-6) ? (dl.xy / rho) : vec2(0.0);
    vec2 uv = vec2(intr.z + intr.x * rd * dir2.x, intr.w + intr.y * rd * dir2.y);

    float w = 1.0 - smoothstep(thetaMax - feather, thetaMax, theta);
    float border = smoothstep(0.001, 0.012, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return LensSample(uv, theta, w * border);
}

vec3 finishColor(vec3 linIn, float outMode, float exposure, float saturation) {
    vec3 col = mulMat3(u_params[21].xyz, u_params[22].xyz, u_params[23].xyz, linIn) * exposure;
    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = max(mix(vec3(luma), col, saturation), vec3(0.0));

    if (outMode > 1.5 && outMode < 2.5) {
        // Extended dynamic range compression for WebGL2 float/SDR fallback
        vec3 mapped = col / (vec3(1.0) + col * 0.18);
        return vec3(linearToSrgbCh(mapped.r), linearToSrgbCh(mapped.g), linearToSrgbCh(mapped.b));
    }
    if (outMode > 0.5 && outMode < 1.5) {
        vec3 mapped = col / (vec3(1.0) + col * 0.28);
        return vec3(linearToSrgbCh(mapped.r), linearToSrgbCh(mapped.g), linearToSrgbCh(mapped.b));
    }
    vec3 filmic = acesFilmic(col * 1.12);
    return vec3(linearToSrgbCh(filmic.r), linearToSrgbCh(filmic.g), linearToSrgbCh(filmic.b));
}

void main() {
    float vpW = u_params[0].x;
    float vpH = u_params[0].y;
    float focalPx = u_params[0].z;
    float eyeD = u_params[0].w;

    float projMode = u_params[1].x;
    float videoLayout = u_params[1].y;
    float inMode = u_params[1].z;
    float outMode = u_params[1].w;

    float thetaMax = u_params[2].x;
    float feather = u_params[2].y;
    bool useGuard = u_params[2].z > 0.5;
    float seamBias = u_params[2].w;

    float exposure = u_params[3].x;
    float saturation = u_params[3].y;
    float gain0 = u_params[3].z;
    float gain1 = u_params[3].w;

    if (projMode > 1.5) {
        bool isRight = v_uv.x >= 0.5;
        vec2 localUv = vec2(fract(v_uv.x * 2.0), v_uv.y);
        vec3 raw;
        if (videoLayout > 1.5 && videoLayout < 2.5) {
            raw = texture(u_tex0, v_uv).rgb;
        } else {
            raw = isRight ? texture(u_tex1, localUv).rgb : texture(u_tex0, localUv).rgb;
        }
        if (outMode > 2.5) {
            fragColor = vec4(raw, 1.0);
            return;
        }
        fragColor = vec4(finishColor(decodeInputLinear(raw, inMode), outMode, exposure, saturation), 1.0);
        return;
    }

    vec3 dView = vec3(0.0, 1.0, 0.0);
    if (projMode > 0.5) {
        float lon = (v_uv.x - 0.5) * TWO_PI;
        float lat = (0.5 - v_uv.y) * PI;
        float clat = cos(lat);
        dView = vec3(sin(lon) * clat, cos(lon) * clat, sin(lat));
    } else {
        float px = v_uv.x * vpW;
        float py = v_uv.y * vpH;
        float nx = (px - 0.5 * vpW) / focalPx;
        float ny = (0.5 * vpH - py) / focalPx;
        float r = length(vec2(nx, ny));
        if (r > 1e-6) {
            float k = r / (1.0 + eyeD);
            float arg = (k * eyeD) / sqrt(1.0 + k * k);
            if (arg > 0.99999) {
                fragColor = vec4(0.01, 0.01, 0.015, 1.0);
                return;
            }
            float theta = atan(k) + asin(arg);
            float asymp = (eyeD > 1e-5) ? acos(-eyeD) : HALF_PI;
            if (theta >= asymp - 1e-4) {
                fragColor = vec4(0.01, 0.01, 0.015, 1.0);
                return;
            }
            float st = sin(theta);
            dView = vec3(st * (nx / r), cos(theta), st * (ny / r));
        }
    }

    vec3 dBody = normalize(mulMat3(u_params[4].xyz, u_params[5].xyz, u_params[6].xyz, dView));

    if (videoLayout > 2.5) {
        float lon = atan(dBody.x, dBody.y);
        float lat = asin(clamp(dBody.z, -1.0, 1.0));
        vec2 eqUv = vec2(lon / TWO_PI + 0.5, 0.5 - lat / PI);
        vec3 raw = texture(u_tex0, eqUv).rgb;
        if (outMode > 2.5) {
            fragColor = vec4(raw, 1.0);
            return;
        }
        fragColor = vec4(finishColor(decodeInputLinear(raw, inMode), outMode, exposure, saturation), 1.0);
        return;
    }

    LensSample s0 = projectLens(dBody, u_params[7].xyz, u_params[8].xyz, u_params[9].xyz,
                                u_params[13], u_params[14], u_params[15], thetaMax, feather, useGuard);
    LensSample s1 = projectLens(dBody, u_params[10].xyz, u_params[11].xyz, u_params[12].xyz,
                                u_params[16], u_params[17], u_params[18], thetaMax, feather, useGuard);

    bool isLrf = (videoLayout > 1.5 && videoLayout < 2.5);
    vec2 uv0 = isLrf ? vec2(clamp(s0.uv.x, 0.0, 1.0) * 0.5, clamp(s0.uv.y, 0.0, 1.0)) : s0.uv;
    vec2 uv1 = isLrf ? vec2(0.5 + clamp(s1.uv.x, 0.0, 1.0) * 0.5, clamp(s1.uv.y, 0.0, 1.0)) : s1.uv;

    vec3 raw0 = texture(u_tex0, uv0).rgb;
    vec3 raw1 = isLrf ? texture(u_tex0, uv1).rgb : texture(u_tex1, uv1).rgb;

    float halfBand = max(feather * 0.75, 0.015);
    float diff = (s0.theta - s1.theta) + seamBias;
    float mix1 = smoothstep(-halfBand, halfBand, diff);
    float w0 = s0.weight * (1.0 - mix1);
    float w1 = s1.weight * mix1;
    float wsum = max(w0 + w1, 1e-6);

    vec3 outRgb;
    if (outMode > 2.5) {
        outRgb = (raw0 * w0 + raw1 * w1) / wsum;
    } else {
        vec3 lin0 = decodeInputLinear(raw0, inMode) * gain0;
        vec3 lin1 = decodeInputLinear(raw1, inMode) * gain1;
        outRgb = finishColor((lin0 * w0 + lin1 * w1) / wsum, outMode, exposure, saturation);
    }

    if (u_params[24].x > 0.5) {
        float seamBand = 1.0 - smoothstep(0.0, halfBand * 1.4, abs(diff));
        outRgb = mix(outRgb, vec3(1.0, 0.15, 0.85), seamBand * 0.55);
    }
    if (u_params[24].y > 0.5) {
        float lonD = abs(atan(dBody.x, dBody.y) * 57.29578);
        float latD = abs(asin(clamp(dBody.z, -1.0, 1.0)) * 57.29578);
        float gLon = abs(mod(lonD + 15.0, 30.0) - 15.0);
        float gLat = abs(mod(latD + 7.5, 15.0) - 7.5);
        if (gLon < 0.35 || gLat < 0.35) {
            outRgb = mix(outRgb, vec3(0.2, 0.95, 1.0), 0.45);
        }
    }

    fragColor = vec4(outRgb, 1.0);
}
