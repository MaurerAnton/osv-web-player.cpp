// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 1 kHz IMU attitude stabilization engine (Horizon Lock, Full Lock, Smooth Follow).

#include "osv/stabilizer.hpp"

namespace osv {

void ImuStabilizer::reset(CameraSchema schema) noexcept {
    schema_       = schema;
    points_.clear();
    has_init_yaw_ = false;
    init_yaw_rad_ = 0.0;
    smooth_yaw_   = 0.0;
    last_time_us_ = 0;
}

Quat ImuStabilizer::convert_dji_imu_quat(const Quat& raw, CameraSchema schema) noexcept {
    // DJI stores four floats (f0, f1, f2, f3) in protobuf fields (w, x, y, z) representing
    // world-to-body in the IMU's axes as (x, y, z, w). Relabeling into rig axes
    // (X right, Y forward, Z up) gives body -> world with world up = +Z:
    //   q_wb = (w = f3, x = -f1, y = f2, z = f0)
    Quat q_wb{raw.z, -raw.x, raw.y, raw.w};
    q_wb = q_wb.normalized();

    if (schema == CameraSchema::Avata360) {
        // Avata 360 mounts its 360 camera vertically: right = -X, forward = -Z, up = -Y
        Mat3 m_mount{{
            -1.0,  0.0,  0.0,
             0.0,  0.0, -1.0,
             0.0, -1.0,  0.0,
        }};
        Mat3 r_wb = q_wb.to_mat3() * m_mount.transposed();
        return Quat::from_mat3(r_wb);
    }
    return q_wb;
}

static double extract_heading_yaw_z(const Mat3& r_wb) noexcept {
    // Forward master lens axis in body frame is +Y = (0, 1, 0).
    // Project its world image onto the horizontal XY plane to measure heading about world +Z.
    Vec3 fwd_world = r_wb * Vec3{0.0, 1.0, 0.0};
    double horiz   = math::hypot(fwd_world.x, fwd_world.y);
    if (horiz < 1e-4) {
        // Camera pointed straight up or down: use body +X right vector instead
        Vec3 right_world = r_wb * Vec3{1.0, 0.0, 0.0};
        return math::atan2(right_world.y, right_world.x);
    }
    // Yaw = 0 when fwd_world aligns with world +Y (0, 1, 0); positive yaw rotates right->forward (CCW around +Z)
    return math::atan2(-fwd_world.x, fwd_world.y);
}

static double wrap_angle_pi(double a) noexcept {
    while (a > math::kPi) a -= math::kTwoPi;
    while (a < -math::kPi) a += math::kTwoPi;
    return a;
}

void ImuStabilizer::ingest_frame_meta(uint64_t pts_us, uint64_t frame_dur_us,
                                      const FrameMeta& fm) noexcept {
    if (!fm.present) return;

    // Avoid duplicate insertion if the same frame timestamp was already ingested (e.g. after seek)
    if (!points_.empty() && points_.back().time_us >= pts_us &&
        pts_us + frame_dur_us <= points_.back().time_us + 2000) {
        return;
    }

    // Cap stored points for multi-hour playback (~120,000 samples = ~2 min of 1 kHz or 33 min at 60 Hz)
    if (points_.size() > 240000) return;

    if (fm.imu_batch.count > 0) {
        size_t n = fm.imu_batch.count;
        uint64_t dur = frame_dur_us > 0 ? frame_dur_us : 16667;
        for (size_t i = 0; i < n; ++i) {
            uint64_t t = pts_us + (dur * i) / n;
            Quat q_wb  = convert_dji_imu_quat(fm.imu_batch.samples[i], schema_);
            if (!points_.empty() && t <= points_.back().time_us) {
                t = points_.back().time_us + 1;
            }
            points_.push_back({t, q_wb});
            if (!has_init_yaw_) {
                init_yaw_rad_ = extract_heading_yaw_z(q_wb.to_mat3());
                smooth_yaw_   = init_yaw_rad_;
                has_init_yaw_ = true;
            }
        }
    } else if (fm.has_attitude) {
        Quat q_wb = convert_dji_imu_quat(fm.camera_attitude, schema_);
        uint64_t t = pts_us;
        if (!points_.empty() && t <= points_.back().time_us) return;
        points_.push_back({t, q_wb});
        if (!has_init_yaw_) {
            init_yaw_rad_ = extract_heading_yaw_z(q_wb.to_mat3());
            smooth_yaw_   = init_yaw_rad_;
            has_init_yaw_ = true;
        }
    }
}

Quat ImuStabilizer::sample_body_to_world(uint64_t time_us) const noexcept {
    if (points_.empty()) return Quat::identity();
    if (time_us <= points_.front().time_us) return points_.front().q_wb;
    if (time_us >= points_.back().time_us) return points_.back().q_wb;

    // Binary search surrounding samples
    size_t lo = 0;
    size_t hi = points_.size() - 1;
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (points_[mid].time_us <= time_us) lo = mid;
        else hi = mid;
    }

    const AttitudePoint& a = points_[lo];
    const AttitudePoint& b = points_[hi];
    uint64_t span = (b.time_us > a.time_us) ? (b.time_us - a.time_us) : 1;
    double alpha  = static_cast<double>(time_us - a.time_us) / static_cast<double>(span);
    return Quat::slerp(a.q_wb, b.q_wb, math::clamp(alpha, 0.0, 1.0));
}

Mat3 ImuStabilizer::compute_body_from_view_base(uint64_t time_us, StabMode mode) noexcept {
    if (mode == StabMode::Off || points_.empty()) {
        return Mat3::identity();
    }

    Quat q_wb = sample_body_to_world(time_us);
    Mat3 r_wb = q_wb.to_mat3();      // body -> world
    Mat3 r_bw = r_wb.transposed();   // world -> body

    if (mode == StabMode::FullLock) {
        // Keep world fixed at the clip's starting yaw so view faces initial master direction
        return r_bw * Mat3::rot_z(init_yaw_rad_);
    }

    double cur_yaw = extract_heading_yaw_z(r_wb);

    if (mode == StabMode::HorizonLock) {
        // Cancel pitch and roll completely (world +Z stays vertical), while following camera yaw
        return r_bw * Mat3::rot_z(cur_yaw);
    }

    // SmoothFollow: level horizon + exponential low-pass filter on heading yaw
    if (last_time_us_ == 0 || time_us < last_time_us_ || (time_us - last_time_us_) > 500000) {
        smooth_yaw_ = cur_yaw;
    } else {
        double dt = static_cast<double>(time_us - last_time_us_) * 1e-6;
        // 0.35 s time constant smooths walking/driving yaw jitter naturally
        double alpha = 1.0 - math::exp2(-dt / (0.35 * 0.693147));
        double diff  = wrap_angle_pi(cur_yaw - smooth_yaw_);
        smooth_yaw_  = wrap_angle_pi(smooth_yaw_ + diff * math::clamp(alpha, 0.0, 1.0));
    }
    last_time_us_ = time_us;
    return r_bw * Mat3::rot_z(smooth_yaw_);
}

} // namespace osv
