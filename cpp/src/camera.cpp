// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Interactive virtual 360 camera controller in C++.

#include "osv/camera.hpp"

namespace osv {

void VirtualCamera::reset() noexcept {
    cur_       = CameraState{};
    target_    = cur_;
    animating_ = false;
    vel_yaw_   = 0.0;
    vel_pitch_ = 0.0;
    key_yaw_   = 0.0;
    key_pitch_ = 0.0;
    key_roll_  = 0.0;
    key_fov_   = 0.0;
}

static double normalize_deg_180(double deg) noexcept {
    while (deg > 180.0) deg -= 360.0;
    while (deg < -180.0) deg += 360.0;
    return deg;
}

void VirtualCamera::on_pointer_drag(double dx_px, double dy_px,
                                    double viewport_w, double viewport_h) noexcept {
    animating_ = false;
    double w = viewport_w > 1.0 ? viewport_w : 1280.0;
    double h = viewport_h > 1.0 ? viewport_h : 720.0;

    // Scale angular sensitivity by current HFOV so zoomed-in panning feels precise
    double sens_x = cur_.hfov_deg / w;
    double sens_y = (cur_.hfov_deg * (h / w)) / h;
    if (cur_.projection == ProjectionMode::Equirect360) {
        sens_x = 360.0 / w;
        sens_y = 180.0 / h;
    }

    // Grab-and-drag sphere convention: dragging right pulls the scene right (yaw increases)
    double dyaw   = dx_px * sens_x;
    double dpitch = dy_px * sens_y;

    cur_.yaw_deg   = normalize_deg_180(cur_.yaw_deg + dyaw);
    cur_.pitch_deg = math::clamp(cur_.pitch_deg + dpitch, -89.9, 89.9);

    // Exponentially smoothed velocity estimate for inertial coasting on release
    vel_yaw_   = vel_yaw_ * 0.55 + (dyaw * 45.0) * 0.45;
    vel_pitch_ = vel_pitch_ * 0.55 + (dpitch * 45.0) * 0.45;
}

void VirtualCamera::on_pointer_up() noexcept {
    // Clamp max fling velocity
    vel_yaw_   = math::clamp(vel_yaw_, -360.0, 360.0);
    vel_pitch_ = math::clamp(vel_pitch_, -240.0, 240.0);
}

void VirtualCamera::on_zoom_delta(double delta_deg) noexcept {
    animating_ = false;
    double max_fov = eye_offset_max_hfov_deg(cur_.eye_offset);
    cur_.hfov_deg  = math::clamp(cur_.hfov_deg + delta_deg, 25.0, max_fov);
}

void VirtualCamera::set_key_velocity(double yaw_deg_s, double pitch_deg_s,
                                     double roll_deg_s, double fov_deg_s) noexcept {
    key_yaw_   = yaw_deg_s;
    key_pitch_ = pitch_deg_s;
    key_roll_  = roll_deg_s;
    key_fov_   = fov_deg_s;
    if (math::abs(yaw_deg_s) + math::abs(pitch_deg_s) + math::abs(roll_deg_s) + math::abs(fov_deg_s) > 0.01) {
        animating_ = false;
    }
}

void VirtualCamera::apply_preset(ViewPreset preset, bool immediate) noexcept {
    CameraState dst = cur_;
    dst.roll_deg    = 0.0;
    switch (preset) {
        case ViewPreset::Rectilinear:
            dst.projection = ProjectionMode::EyeOffset;
            dst.hfov_deg   = 95.0;
            dst.eye_offset = 0.0;
            dst.pitch_deg  = 0.0;
            break;
        case ViewPreset::Wide:
            dst.projection = ProjectionMode::EyeOffset;
            dst.hfov_deg   = 118.0;
            dst.eye_offset = 0.15;
            dst.pitch_deg  = 0.0;
            break;
        case ViewPreset::UltraWide:
            dst.projection = ProjectionMode::EyeOffset;
            dst.hfov_deg   = 148.0;
            dst.eye_offset = 0.40;
            dst.pitch_deg  = 0.0;
            break;
        case ViewPreset::CrystalBall:
            dst.projection = ProjectionMode::EyeOffset;
            dst.hfov_deg   = 235.0;
            dst.eye_offset = 1.0;
            dst.pitch_deg  = 0.0;
            break;
        case ViewPreset::TinyPlanet:
            dst.projection = ProjectionMode::EyeOffset;
            dst.hfov_deg   = 295.0;
            dst.eye_offset = 1.0;
            dst.pitch_deg  = -89.5;
            break;
        case ViewPreset::Equirect:
            dst.projection = ProjectionMode::Equirect360;
            dst.hfov_deg   = 120.0;
            dst.eye_offset = 0.0;
            dst.pitch_deg  = 0.0;
            break;
        case ViewPreset::DualRaw:
            dst.projection = ProjectionMode::DualFisheyeRaw;
            dst.hfov_deg   = 120.0;
            dst.eye_offset = 0.0;
            dst.pitch_deg  = 0.0;
            break;
    }

    vel_yaw_   = 0.0;
    vel_pitch_ = 0.0;
    if (immediate || dst.projection != cur_.projection) {
        cur_       = dst;
        target_    = dst;
        animating_ = false;
    } else {
        target_    = dst;
        animating_ = true;
    }
}

void VirtualCamera::set_yaw_pitch_roll(double yaw_deg, double pitch_deg, double roll_deg) noexcept {
    animating_     = false;
    vel_yaw_       = 0.0;
    vel_pitch_     = 0.0;
    cur_.yaw_deg   = normalize_deg_180(yaw_deg);
    cur_.pitch_deg = math::clamp(pitch_deg, -89.9, 89.9);
    cur_.roll_deg  = normalize_deg_180(roll_deg);
}

void VirtualCamera::set_hfov(double hfov_deg) noexcept {
    animating_    = false;
    cur_.hfov_deg = math::clamp(hfov_deg, 25.0, eye_offset_max_hfov_deg(cur_.eye_offset));
}

void VirtualCamera::set_eye_offset(double d) noexcept {
    animating_      = false;
    cur_.eye_offset = math::clamp(d, 0.0, 1.0);
    double max_fov  = eye_offset_max_hfov_deg(cur_.eye_offset);
    if (cur_.hfov_deg > max_fov) cur_.hfov_deg = max_fov;
}

void VirtualCamera::set_projection(ProjectionMode mode) noexcept {
    animating_      = false;
    cur_.projection = mode;
}

void VirtualCamera::step(double dt_sec) noexcept {
    double dt = math::clamp(dt_sec, 0.0, 0.1);
    if (dt <= 0.0) return;

    if (animating_) {
        double alpha = 1.0 - math::exp2(-dt * 10.0);
        cur_.pitch_deg  += (target_.pitch_deg - cur_.pitch_deg) * alpha;
        cur_.roll_deg   += (target_.roll_deg - cur_.roll_deg) * alpha;
        cur_.hfov_deg   += (target_.hfov_deg - cur_.hfov_deg) * alpha;
        cur_.eye_offset += (target_.eye_offset - cur_.eye_offset) * alpha;

        double err = math::abs(target_.pitch_deg - cur_.pitch_deg) +
                     math::abs(target_.hfov_deg - cur_.hfov_deg) +
                     math::abs(target_.eye_offset - cur_.eye_offset) * 100.0;
        if (err < 0.05) {
            cur_.pitch_deg  = target_.pitch_deg;
            cur_.roll_deg   = target_.roll_deg;
            cur_.hfov_deg   = target_.hfov_deg;
            cur_.eye_offset = target_.eye_offset;
            animating_      = false;
        }
    } else {
        // Inertial coasting
        if (math::abs(vel_yaw_) > 0.05 || math::abs(vel_pitch_) > 0.05) {
            cur_.yaw_deg   = normalize_deg_180(cur_.yaw_deg + vel_yaw_ * dt);
            cur_.pitch_deg = math::clamp(cur_.pitch_deg + vel_pitch_ * dt, -89.9, 89.9);
            double damp    = math::exp2(-dt * 7.5);
            vel_yaw_      *= damp;
            vel_pitch_    *= damp;
        } else {
            vel_yaw_   = 0.0;
            vel_pitch_ = 0.0;
        }

        // Keyboard velocity integration
        if (math::abs(key_yaw_) > 0.01) {
            cur_.yaw_deg = normalize_deg_180(cur_.yaw_deg + key_yaw_ * dt);
        }
        if (math::abs(key_pitch_) > 0.01) {
            cur_.pitch_deg = math::clamp(cur_.pitch_deg + key_pitch_ * dt, -89.9, 89.9);
        }
        if (math::abs(key_roll_) > 0.01) {
            cur_.roll_deg = normalize_deg_180(cur_.roll_deg + key_roll_ * dt);
        }
        if (math::abs(key_fov_) > 0.01) {
            double max_fov = eye_offset_max_hfov_deg(cur_.eye_offset);
            cur_.hfov_deg  = math::clamp(cur_.hfov_deg + key_fov_ * dt, 25.0, max_fov);
        }
    }
}

Mat3 VirtualCamera::rotation_matrix() const noexcept {
    // View frame: +X right, +Y forward, +Z up -> Rz(yaw) * Rx(pitch) * Ry(roll)
    return Mat3::rot_z(cur_.yaw_deg * math::kDeg2Rad) *
           Mat3::rot_x(cur_.pitch_deg * math::kDeg2Rad) *
           Mat3::rot_y(cur_.roll_deg * math::kDeg2Rad);
}

} // namespace osv
