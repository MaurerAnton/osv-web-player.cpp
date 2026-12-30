// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 1 kHz IMU attitude track processor and 360 stabilization engine
// (Off, Horizon Lock / HorizonSteady, Full World Lock, Smooth Follow).

#pragma once

#include "osv/djmd.hpp"
#include "osv/math.hpp"
#include "osv/platform.hpp"

namespace osv {

enum class StabMode : uint32_t {
    Off          = 0, // Raw camera body orientation
    HorizonLock  = 1, // Keep horizon level (cancel pitch + roll), follow camera heading (yaw)
    FullLock     = 2, // World-locked heading, pitch, and roll
    SmoothFollow = 3, // Horizon locked + low-pass smoothed heading
};

struct AttitudePoint {
    uint64_t time_us = 0;
    Quat     q_wb    = Quat::identity(); // body -> world rotation (world up = +Z)
};

class ImuStabilizer {
public:
    void reset(CameraSchema schema = CameraSchema::Osmo360) noexcept;

    // Ingest a decoded djmd FrameMeta sample at presentation timestamp pts_us.
    // Unpacks the high-frequency DeviceAttitude batch (or falls back to camera_attitude).
    void ingest_frame_meta(uint64_t pts_us, uint64_t frame_dur_us, const FrameMeta& fm) noexcept;

    // Convert raw DJI quaternion floats (w, x, y, z in file order) into body->world in rig axes.
    static Quat convert_dji_imu_quat(const Quat& raw, CameraSchema schema) noexcept;

    // Sample interpolated body->world quaternion at exact playback timestamp time_us.
    Quat sample_body_to_world(uint64_t time_us) const noexcept;

    // Compute R_body_from_world rotation matrix for the requested stabilization mode.
    // Combined in shader as: d_body = R_body_from_world * R_view * d_view.
    Mat3 compute_body_from_view_base(uint64_t time_us, StabMode mode) noexcept;

    size_t sample_count() const noexcept { return points_.size(); }
    bool   has_imu() const noexcept { return !points_.empty(); }

    // Reference yaw extracted at t=0 so FullLock starts facing the initial master lens heading
    double initial_heading_rad() const noexcept { return init_yaw_rad_; }

private:
    CameraSchema       schema_       = CameraSchema::Osmo360;
    Vec<AttitudePoint> points_{};
    bool               has_init_yaw_ = false;
    double             init_yaw_rad_ = 0.0;
    double             smooth_yaw_   = 0.0;
    uint64_t           last_time_us_ = 0;
};

} // namespace osv
