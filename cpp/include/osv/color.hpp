// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 10-bit D-Log M / HLG / Normal color science for DJI Osmo 360 & Osmo 360 II.

#pragma once

#include "osv/djmd.hpp"
#include "osv/math.hpp"
#include "osv/platform.hpp"

namespace osv {

enum class ColorInputMode : uint32_t {
    Normal = 0, // Standard Rec.709 / sRGB gamma
    DLogM  = 1, // DJI 10-bit D-Log M (Osmo 360 / Osmo 360 II)
    HLG    = 2, // Rec.2100 HLG
};

enum class ColorOutputMode : uint32_t {
    Rec709Filmic = 0, // DJI Studio-style SDR filmic look (Rec.709)
    Rec709Std    = 1, // Clean Rec.709 tone map
    HdrExtended  = 2, // Scene-linear HDR extended output for WebGPU rgba16float HDR displays
    Passthrough  = 3, // Raw D-Log M / native passthrough without grade
};

// Analytic 7-parameter D-Log M -> Scene-Linear curve:
//   tmp = 2^(scale * code + y_shift) + x_shift
//   lin = (tmp < cut ? tmp * slope1 + intercept1 : tmp * slope2) * mid_gray_scale
struct DLogMCurveParams {
    float scale          = 7.19f;
    float y_shift        = -2.946f;
    float x_shift        = -0.055f;
    float cut            = 0.23305f;
    float slope1         = 1.4724f;
    float intercept1     = -0.11009f;
    float slope2         = 1.0f;
    float mid_gray_scale = 0.200526f; // pins code 0.400 -> scene-linear 0.180 exactly
};

struct ColorPipelineConfig {
    ColorInputMode  input_mode  = ColorInputMode::Normal;
    ColorOutputMode output_mode = ColorOutputMode::Rec709Filmic;
    float           exposure_ev = 0.0f; // [-3.0, +3.0]
    float           saturation  = 1.0f; // [0.0, 2.0]
    float           gain_lens0  = 1.0f; // per-lens seam exposure balance
    float           gain_lens1  = 1.0f;
    float           hdr_nits    = 1000.0f;
};

// Map DJMD StreamMeta ColorMode enum to shader ColorInputMode
ColorInputMode color_input_from_djmd(ColorMode cm) noexcept;

// Get Osmo 360 / Osmo 360 II D-Log M curve parameters
DLogMCurveParams dlogm_curve_for_schema(CameraSchema schema) noexcept;

// Evaluate D-Log M code [0, 1] -> scene-linear light (18% grey at code 0.40 -> 0.18)
double dlogm_to_linear(double code, const DLogMCurveParams& p) noexcept;

// Exact inverse: scene-linear light -> D-Log M code [0, 1] (used by tests & synthetic OSV generator)
double linear_to_dlogm(double lin, const DLogMCurveParams& p) noexcept;

// 3x3 linear gamut conversion matrix (Native DJI gamut -> Rec.709 or Rec.2020)
Mat3 color_gamut_matrix(ColorInputMode in_mode, ColorOutputMode out_mode) noexcept;

// Build a 1024-entry 10-bit precision float32 1D transfer LUT in C++
void build_dlogm_1d_lut(const DLogMCurveParams& p, float* out_1024) noexcept;

} // namespace osv
