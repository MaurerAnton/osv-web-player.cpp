// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 1 kHz IMU attitude track processor, zero-phase yaw smoother, and 360° visual
// Focus-of-Expansion (FOE) direction-of-travel stabilization engine.

#pragma once

#include "osv/djmd.hpp"
#include "osv/math.hpp"
#include "osv/platform.hpp"

namespace osv {

enum class StabMode : uint32_t {
    Off          = 0, // Raw camera body orientation
    HorizonLock  = 1, // Keep horizon level (cancel pitch + roll), follow raw camera heading (yaw)
    FullLock     = 2, // World-locked heading, pitch, and roll
    SmoothFollow = 3, // Horizon locked + zero-phase Gaussian smoothed heading (RockSteady style)
    FollowTravel = 4, // Horizon locked + IMU-derotated 360° Focus-of-Expansion travel heading
};

struct AttitudePoint {
    uint64_t time_us = 0;
    Quat     q_wb    = Quat::identity(); // body -> world rotation (world up = +Z)
};

class ImuStabilizer {
public:
    void reset(CameraSchema schema = CameraSchema::Osmo360) noexcept;

    // Notify stabilizer of a timeline seek so transient filters & FOE strips reset cleanly.
    // Clears cached IMU points if target_us lies outside the currently buffered sliding window.
    void on_seek(uint64_t target_us) noexcept;

    // Ingest a decoded djmd FrameMeta sample at presentation timestamp pts_us.
    // Unpacks the 1 kHz DeviceAttitude batch (including prev_imu_batch for 30fps LRF gap fill)
    // and keeps a sliding window so multi-hour clips never freeze stabilization.
    void ingest_frame_meta(uint64_t pts_us, uint64_t frame_dur_us, const FrameMeta& fm,
                           uint32_t imu_rate_hz = 1000) noexcept;

    // Convert raw DJI quaternion floats (w, x, y, z in file order) into body->world in rig axes.
    static Quat convert_dji_imu_quat(const Quat& raw, CameraSchema schema) noexcept;

    // Sample exposure-center-aligned body->world quaternion for video frame at pts_us.
    Quat sample_body_to_world(uint64_t time_us) const noexcept;

    // Pure world->body rotation matrix (R_bw) at exposure center for IMU-derotated FOE capture.
    Mat3 compute_world_to_body(uint64_t time_us) const noexcept;

    // Feed an IMU-derotated world-aligned equirectangular horizon grayscale strip (w x h)
    // covering full 360° azimuth [-pi, +pi) to estimate horizontal direction of travel via FOE.
    // Returns true when a valid travel heading measurement was extracted.
    bool ingest_foe_strip(uint64_t pts_us, const uint8_t* luma, uint32_t w, uint32_t h) noexcept;

    // Compute R_body_from_world rotation matrix for the requested stabilization mode.
    // Combined in shader as: d_body = R_body_from_world * R_view * d_view.
    Mat3 compute_body_from_view_base(uint64_t time_us, StabMode mode, double dt_sec = 0.016) noexcept;

    size_t sample_count() const noexcept { return points_.size(); }
    bool   has_imu() const noexcept { return !points_.empty(); }

    // Reference yaw extracted at t=0 so FullLock starts facing the initial master lens heading
    double initial_heading_rad() const noexcept { return init_yaw_rad_; }

    // Current exposure-center alignment offset (us) applied to video frame timestamps
    uint64_t exposure_offset_us() const noexcept { return exposure_offset_us_; }

    // Visual travel-direction tracker telemetry
    bool   has_travel_lock() const noexcept { return has_travel_yaw_; }
    double travel_heading_deg() const noexcept { return display_travel_yaw_ * math::kRad2Deg; }
    float  travel_confidence() const noexcept { return travel_confidence_; }
    float  travel_flow_amp() const noexcept { return travel_flow_amp_; }

private:
    Quat   sample_raw_at(uint64_t query_us) const noexcept;
    double compute_zero_phase_smooth_yaw(uint64_t query_us) const noexcept;

    static constexpr size_t kMaxPoints   = 240000; // ~4 min of 1 kHz rolling window (~7.5 MiB)
    static constexpr size_t kEvictPoints = 60000;  // Drop oldest 60 s chunk on overflow

    CameraSchema       schema_             = CameraSchema::Osmo360;
    Vec<AttitudePoint> points_{};
    uint64_t           exposure_offset_us_ = 0;
    bool               has_init_yaw_       = false;
    double             init_yaw_rad_       = 0.0;
    bool               has_smooth_yaw_     = false;
    double             smooth_yaw_         = 0.0;
    uint64_t           last_time_us_       = 0;

    // 360° Focus-of-Expansion (FOE) direction-of-travel state
    Vec<uint8_t> prev_strip_{};
    uint32_t     prev_strip_w_       = 0;
    uint32_t     prev_strip_h_       = 0;
    uint64_t     prev_strip_time_us_ = 0;
    bool         has_travel_yaw_     = false;
    double       travel_yaw_         = 0.0;
    double       display_travel_yaw_ = 0.0;
    bool         has_display_travel_ = false;
    float        travel_confidence_  = 0.0f;
    float        travel_flow_amp_    = 0.0f;
    uint32_t     travel_lock_updates_ = 0;
    uint32_t     reverse_agree_count_ = 0;
};

} // namespace osv
