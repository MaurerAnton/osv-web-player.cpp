// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 10-bit D-Log M / HLG / Rec.709 / HDR Extended color science.

#include "osv/color.hpp"

namespace osv {

ColorInputMode color_input_from_djmd(ColorMode cm) noexcept {
    switch (cm) {
        case ColorMode::DLogM:
        case ColorMode::DLog:
        case ColorMode::DLog2:
            return ColorInputMode::DLogM;
        case ColorMode::HLG:
            return ColorInputMode::HLG;
        default:
            return ColorInputMode::Normal;
    }
}

DLogMCurveParams dlogm_curve_for_schema(CameraSchema schema) noexcept {
    DLogMCurveParams p{};
    // Calibrated Osmo 360 / Osmo 360 II curve:
    //   code 0.000 -> 0.000 linear
    //   code 0.400 -> 0.180 linear (18% middle grey pinned exactly)
    //   code 0.714 -> 0.903 linear (~HLG 0.740 diffuse white)
    //   code 1.000 -> 3.788 linear (~14.5-stop highlight headroom)
    p.scale          = 7.19f;
    p.y_shift        = -2.946f;
    p.x_shift        = -0.055f;
    p.cut            = 0.23305f;
    p.slope1         = 1.4724f;
    p.intercept1     = -0.11009f;
    p.slope2         = 1.0f;
    p.mid_gray_scale = 0.200526f;

    if (schema == CameraSchema::Avata360) {
        // Slightly lower peak matching Avata 360 D-Log M LUT (code 1.0 -> 3.631)
        p.scale          = 7.12f;
        p.y_shift        = -2.918f;
        p.mid_gray_scale = 0.200526f;
    }
    return p;
}

double dlogm_to_linear(double code, const DLogMCurveParams& p) noexcept {
    double c   = math::clamp(code, 0.0, 1.0);
    double tmp = math::exp2(static_cast<double>(p.scale) * c + static_cast<double>(p.y_shift)) +
                 static_cast<double>(p.x_shift);
    double v   = (tmp < static_cast<double>(p.cut))
                     ? (tmp * static_cast<double>(p.slope1) + static_cast<double>(p.intercept1))
                     : (tmp * static_cast<double>(p.slope2));
    double lin = v * static_cast<double>(p.mid_gray_scale);
    return lin > 0.0 ? lin : 0.0;
}

double linear_to_dlogm(double lin, const DLogMCurveParams& p) noexcept {
    if (lin <= 0.0) return 0.0;
    double v = lin / static_cast<double>(p.mid_gray_scale);
    double tmp = 0.0;
    double cut_val = static_cast<double>(p.cut) * static_cast<double>(p.slope2);
    if (v < cut_val) {
        tmp = (v - static_cast<double>(p.intercept1)) / static_cast<double>(p.slope1);
    } else {
        tmp = v / static_cast<double>(p.slope2);
    }
    double shifted = tmp - static_cast<double>(p.x_shift);
    if (shifted <= 1e-9) return 0.0;
    double code = (math::log2(shifted) - static_cast<double>(p.y_shift)) / static_cast<double>(p.scale);
    return math::clamp(code, 0.0, 1.0);
}

Mat3 color_gamut_matrix(ColorInputMode in_mode, ColorOutputMode out_mode) noexcept {
    if (out_mode == ColorOutputMode::Passthrough || in_mode == ColorInputMode::Normal) {
        return Mat3::identity();
    }

    if (in_mode == ColorInputMode::HLG) {
        if (out_mode == ColorOutputMode::HdrExtended) {
            return Mat3::identity(); // Rec.2020 -> Rec.2020/extended
        }
        // Standard ITU-R BT.2020 -> BT.709 linear conversion matrix
        return Mat3{{
             1.660491, -0.587641, -0.072850,
            -0.124550,  1.132900, -0.008349,
            -0.018151, -0.100579,  1.118730,
        }};
    }

    // D-Log M (DJI wide gamut) -> Rec.709 linear matrix (balanced chroma preserving skin & sky)
    if (out_mode == ColorOutputMode::HdrExtended) {
        // D-Log M native -> Rec.2020 / Display-P3 wide HDR gamut
        return Mat3{{
             0.8920,  0.0880,  0.0200,
             0.0320,  0.9460,  0.0220,
            -0.0050,  0.0310,  0.9740,
        }};
    }

    // D-Log M native -> Rec.709 SDR gamut (row-sum = 1.0 preserving D65 neutral axis)
    return Mat3{{
         1.1620, -0.1180, -0.0440,
        -0.0420,  1.1140, -0.0720,
        -0.0180, -0.0860,  1.1040,
    }};
}

void build_dlogm_1d_lut(const DLogMCurveParams& p, float* out_1024) noexcept {
    if (!out_1024) return;
    for (int i = 0; i < 1024; ++i) {
        double code = static_cast<double>(i) / 1023.0;
        out_1024[i] = static_cast<float>(dlogm_to_linear(code, p));
    }
}

} // namespace osv
