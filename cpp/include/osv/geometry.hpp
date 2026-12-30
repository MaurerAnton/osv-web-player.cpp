// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Optical geometry: 5-term Kannala-Brandt fisheye lens projection & unprojection,
// sensor-to-stream calibration scaling (8K / 6K / 4K / LRF), lens protector curve,
// and generalized eye-offset stereographic <-> rectilinear reframing projection.

#pragma once

#include "osv/djmd.hpp"
#include "osv/math.hpp"
#include "osv/platform.hpp"

namespace osv {

enum class ProjectionMode : uint32_t {
    EyeOffset      = 0, // Generalized stereographic (d=0 rectilinear .. d=1 stereographic)
    Equirect360    = 1, // Unwrapped 2:1 full 360 equirectangular view
    DualFisheyeRaw = 2, // Side-by-side raw dual-fisheye inspection view
};

enum class ViewPreset : uint32_t {
    Rectilinear = 0, // 95 deg HFOV, d = 0.0
    Wide        = 1, // 118 deg HFOV, d = 0.15
    UltraWide   = 2, // 148 deg HFOV, d = 0.40
    CrystalBall = 3, // 235 deg HFOV, d = 1.0
    TinyPlanet  = 4, // 295 deg HFOV, pitch = -90 deg, d = 1.0
    Equirect    = 5, // Full 360 equirectangular
    DualRaw     = 6, // Raw dual-fisheye debug
};

struct ScaledLensModel {
    double fx        = 1044.0;
    double fy        = 1044.0;
    double cx        = 1920.0;
    double cy        = 1920.0;
    double k[5]      = {0.0, 0.0, 0.0, 0.0, 0.0};
    double p[2]      = {0.0, 0.0};
    double stream_w  = 3840.0;
    double stream_h  = 3840.0;
    Mat3   r_lens    = Mat3::identity(); // body -> lens rotation matrix
};

// Default usable lens field of view (DJI Osmo 360 / Osmo 360 II)
inline constexpr double kDefaultThetaMaxRad = (195.18 * 0.5) * math::kDeg2Rad;
inline constexpr double kDefaultFeatherRad  = 4.0 * math::kDeg2Rad;

// Scale sensor-space calibration (3840x3840) to actual decoded video stream dimensions
// (8K = 3840, 6K = 3000 with central crop via digital_focal_length, 4K = 1920, LRF = 1024).
ScaledLensModel scale_lens_to_stream(const DewarpParams& cal,
                                     uint32_t stream_w,
                                     uint32_t stream_h,
                                     float digital_focal_length,
                                     bool is_sbs_lrf) noexcept;

// Smooth field-angle bending curve for DJI Transparent Lens Protectors
// (+0.52 deg at 30 deg, +1.28 deg at 90 deg, +1.66 deg at 98 deg).
double apply_lens_protector_theta(double theta_rad) noexcept;

// Forward Kannala-Brandt 5-term projection: unit ray in body frame -> stream pixel (px, py)
// Returns false if ray exceeds theta_max_rad.
bool project_body_to_lens(const ScaledLensModel& lens,
                          const Vec3& d_body,
                          bool lens_protector,
                          double theta_max_rad,
                          Vec2& out_px,
                          double& out_theta) noexcept;

// Inverse Kannala-Brandt 5-term unprojection (Newton-Raphson solver):
// stream pixel (px, py) -> unit ray in body frame.
bool unproject_lens_to_body(const ScaledLensModel& lens,
                            const Vec2& px,
                            Vec3& out_body,
                            double& out_theta) noexcept;

// Generalized eye-offset projection focal length and ray generator.
double eye_offset_max_hfov_deg(double d) noexcept;
double eye_offset_focal_px(double viewport_w, double hfov_deg, double d) noexcept;

// Pixel -> unit view ray (+X right, +Y forward, +Z up).
// Returns false if outside the eye-offset sphere asymptote.
bool eye_offset_pixel_to_ray(double px, double py,
                             double viewport_w, double viewport_h,
                             double focal_px, double d,
                             Vec3& out_ray) noexcept;

// Unit view ray -> pixel (exact inverse of eye_offset_pixel_to_ray).
bool eye_offset_ray_to_pixel(const Vec3& ray,
                             double viewport_w, double viewport_h,
                             double focal_px, double d,
                             Vec2& out_px) noexcept;

} // namespace osv
