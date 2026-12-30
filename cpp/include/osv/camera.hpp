// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Interactive virtual 360 camera controller with inertial damping and preset transitions.

#pragma once

#include "osv/geometry.hpp"
#include "osv/math.hpp"
#include "osv/platform.hpp"

namespace osv {

struct CameraState {
    double         yaw_deg         = 0.0;
    double         pitch_deg       = 0.0;
    double         roll_deg        = 0.0;
    double         hfov_deg        = 112.0;
    double         eye_offset      = 0.15;
    ProjectionMode projection      = ProjectionMode::EyeOffset;
};

class VirtualCamera {
public:
    void reset() noexcept;

    // Apply interactive pointer drag in viewport pixel deltas
    void on_pointer_drag(double dx_px, double dy_px, double viewport_w, double viewport_h) noexcept;
    // Release drag and preserve angular velocity for smooth inertial coasting
    void on_pointer_up() noexcept;
    // Apply scroll wheel or pinch zoom delta (positive = zoom out / wider FOV)
    void on_zoom_delta(double delta_deg) noexcept;
    // Direct angular nudges (keyboard navigation)
    void set_key_velocity(double yaw_deg_s, double pitch_deg_s, double roll_deg_s, double fov_deg_s) noexcept;

    // Smoothly transition to a named 360 projection preset
    void apply_preset(ViewPreset preset, bool immediate = false) noexcept;

    // Direct setters (from UI sliders / HTML attributes)
    void set_yaw_pitch_roll(double yaw_deg, double pitch_deg, double roll_deg) noexcept;
    void set_hfov(double hfov_deg) noexcept;
    void set_eye_offset(double d) noexcept;
    void set_projection(ProjectionMode mode) noexcept;

    // Advance inertia and smooth preset animations by dt_sec
    void step(double dt_sec) noexcept;

    const CameraState& state() const noexcept { return cur_; }

    // Rotation matrix R_view = Rz(yaw) * Rx(pitch) * Ry(roll) mapping view frame -> body/world
    Mat3 rotation_matrix() const noexcept;

private:
    CameraState cur_{};
    CameraState target_{};
    bool        animating_     = false;
    double      vel_yaw_       = 0.0;
    double      vel_pitch_     = 0.0;
    double      key_yaw_       = 0.0;
    double      key_pitch_     = 0.0;
    double      key_roll_      = 0.0;
    double      key_fov_       = 0.0;
};

} // namespace osv
