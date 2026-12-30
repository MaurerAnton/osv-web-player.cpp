// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Kannala-Brandt 5-term optical projection and generalized eye-offset reframing.

#include "osv/geometry.hpp"

namespace osv {

ScaledLensModel scale_lens_to_stream(const DewarpParams& cal,
                                     uint32_t stream_w,
                                     uint32_t stream_h,
                                     float digital_focal_length,
                                     bool is_sbs_lrf) noexcept {
    ScaledLensModel out{};
    double lens_w = is_sbs_lrf ? static_cast<double>(stream_w) * 0.5 : static_cast<double>(stream_w);
    double lens_h = static_cast<double>(stream_h);
    if (lens_w < 64.0) lens_w = 3840.0;
    if (lens_h < 64.0) lens_h = 3840.0;

    double cal_w = cal.width > 64.0f ? static_cast<double>(cal.width) : 3840.0;
    double cal_h = cal.height > 64.0f ? static_cast<double>(cal.height) : 3840.0;

    // Exact scale resolution:
    //  - 8K native (stream_w == cal_w): scale = 1.0
    //  - 6K / 4K cropped modes: DJI writes stream-space digital_focal_length in ClipMeta.8
    //    (e.g. 6K 3000px uses central 3776px of 3840px sensor -> scale = digital_focal_length / fx)
    //  - LRF side-by-side: scaled directly from calibration width to half-frame width
    double scale_x = lens_w / cal_w;
    double scale_y = lens_h / cal_h;

    if (!is_sbs_lrf && math::abs(lens_w - cal_w) > 4.0 &&
        digital_focal_length > 100.0f && cal.fx > 100.0f) {
        double dfl_scale = static_cast<double>(digital_focal_length) / static_cast<double>(cal.fx);
        // Guard against nonsensical values (e.g. stale digital_focal_length from another mode)
        if (dfl_scale > scale_x * 0.85 && dfl_scale < scale_x * 1.15) {
            scale_x = dfl_scale;
            scale_y = dfl_scale;
        }
    }

    out.fx       = static_cast<double>(cal.fx) * scale_x;
    out.fy       = static_cast<double>(cal.fy) * scale_y;
    out.cx       = (lens_w * 0.5) + (static_cast<double>(cal.cx) - cal_w * 0.5) * scale_x;
    out.cy       = (lens_h * 0.5) + (static_cast<double>(cal.cy) - cal_h * 0.5) * scale_y;
    for (int i = 0; i < 5; ++i) out.k[i] = static_cast<double>(cal.k[i]);
    out.p[0]     = static_cast<double>(cal.p[0]);
    out.p[1]     = static_cast<double>(cal.p[1]);
    out.stream_w = lens_w;
    out.stream_h = lens_h;
    Mat3 r_ext   = cal.resolved_extrinsic_q().to_mat3();
    // DJI Osmo 360 II (dvtm_OQ102.proto) writes cam_extri_q in the master-lens
    // camera frame (master = identity, slave = 180 deg about Y, so |r_ext[2,2]| ~= 1),
    // whereas Osmo 360 v1 (dvtm_oq101.proto) writes cam_extri_q in the body frame
    // (+X right, +Y forward, +Z up, so |r_ext[2,1]| ~= 1). Map master-camera-frame
    // extrinsics into our right-handed rig body frame aligned with the IMU attitude.
    if (math::abs(r_ext.m[8]) > 0.7) {
        Mat3 m_body_to_cam{{
            -1.0,  0.0,  0.0,
             0.0,  0.0, -1.0,
             0.0, -1.0,  0.0,
        }};
        out.r_lens = r_ext * m_body_to_cam;
    } else {
        out.r_lens = r_ext;
    }
    return out;
}

double apply_lens_protector_theta(double theta_rad) noexcept {
    // Smooth odd polynomial fit to DJI transparent lens guard refraction delta:
    // +0.52 deg at 30 deg, +1.28 deg at 90 deg, +1.66 deg at 98 deg.
    double t  = theta_rad;
    double t3 = t * t * t;
    double t5 = t3 * t * t;
    double delta = 0.0178 * t - 0.0029 * t3 + 0.00125 * t5;
    return math::clamp(t + delta, 0.0, math::kPi);
}

bool project_body_to_lens(const ScaledLensModel& lens,
                          const Vec3& d_body,
                          bool lens_protector,
                          double theta_max_rad,
                          Vec2& out_px,
                          double& out_theta) noexcept {
    Vec3 dl    = lens.r_lens * d_body;
    double rho = math::hypot(dl.x, dl.y);
    double th  = math::atan2(rho, dl.z);
    out_theta  = th;
    if (th > theta_max_rad) return false;

    double eff_th = lens_protector ? apply_lens_protector_theta(th) : th;
    double th2    = eff_th * eff_th;
    double poly   = 1.0 + th2 * (lens.k[0] + th2 * (lens.k[1] + th2 * (lens.k[2] +
                    th2 * (lens.k[3] + th2 * lens.k[4]))));
    double rd     = eff_th * poly;

    double ux = (rho > 1e-12) ? (dl.x / rho) : 0.0;
    double uy = (rho > 1e-12) ? (dl.y / rho) : 0.0;

    out_px.x = lens.cx + lens.fx * rd * ux;
    out_px.y = lens.cy + lens.fy * rd * uy;
    return true;
}

bool unproject_lens_to_body(const ScaledLensModel& lens,
                            const Vec2& px,
                            Vec3& out_body,
                            double& out_theta) noexcept {
    if (lens.fx <= 1e-6 || lens.fy <= 1e-6) return false;
    double dx = (px.x - lens.cx) / lens.fx;
    double dy = (px.y - lens.cy) / lens.fy;
    double rd = math::hypot(dx, dy);

    if (rd < 1e-12) {
        out_theta = 0.0;
        out_body  = (lens.r_lens.transposed() * Vec3{0.0, 0.0, 1.0}).normalized();
        return true;
    }

    // Solve rd = theta * (1 + k1*th^2 + k2*th^4 + k3*th^6 + k4*th^8 + k5*th^10)
    // via damped Newton-Raphson (converges to < 1e-12 in 6-8 iterations)
    double th = math::clamp(rd, 0.0, 1.9);
    for (int iter = 0; iter < 16; ++iter) {
        double t2  = th * th;
        double f   = th * (1.0 + t2 * (lens.k[0] + t2 * (lens.k[1] + t2 * (lens.k[2] +
                     t2 * (lens.k[3] + t2 * lens.k[4]))))) - rd;
        double df  = 1.0 + t2 * (3.0 * lens.k[0] + t2 * (5.0 * lens.k[1] +
                     t2 * (7.0 * lens.k[2] + t2 * (9.0 * lens.k[3] +
                     t2 * (11.0 * lens.k[4])))));
        if (math::abs(df) < 1e-9) break;
        double step = f / df;
        th = math::clamp(th - step, 0.0, 2.2);
        if (math::abs(step) < 1e-12) break;
    }

    out_theta    = th;
    double s     = math::sin(th);
    double c     = math::cos(th);
    Vec3 d_lens  = {s * (dx / rd), s * (dy / rd), c};
    out_body     = (lens.r_lens.transposed() * d_lens).normalized();
    return true;
}

double eye_offset_max_hfov_deg(double d) noexcept {
    double dc = math::clamp(d, 0.0, 1.0);
    // Asymptote sits at theta = acos(-d); keep 1 deg margin so inverse stays well conditioned
    double max_deg = 2.0 * math::acos(-dc) * math::kRad2Deg - 1.0;
    return math::clamp(max_deg, 10.0, 355.0);
}

double eye_offset_focal_px(double viewport_w, double hfov_deg, double d) noexcept {
    double dc        = math::clamp(d, 0.0, 1.0);
    double safe_hfov = math::clamp(hfov_deg, 10.0, eye_offset_max_hfov_deg(dc));
    double half      = 0.5 * safe_hfov * math::kDeg2Rad;
    double denom     = (1.0 + dc) * math::sin(half);
    if (denom < 1e-9) return viewport_w;
    return (viewport_w * 0.5) * (dc + math::cos(half)) / denom;
}

bool eye_offset_pixel_to_ray(double px, double py,
                             double viewport_w, double viewport_h,
                             double focal_px, double d,
                             Vec3& out_ray) noexcept {
    if (focal_px <= 1e-6) return false;
    double dc = math::clamp(d, 0.0, 1.0);
    double nx = (px - viewport_w * 0.5) / focal_px;
    double ny = (viewport_h * 0.5 - py) / focal_px; // +ny is up (+Z in view frame)
    double r  = math::hypot(nx, ny);

    if (r < 1e-12) {
        out_ray = {0.0, 1.0, 0.0};
        return true;
    }

    double k     = r / (1.0 + dc);
    double arg   = (k * dc) / math::sqrt(1.0 + k * k);
    if (arg > 1.0) return false;
    double theta = math::atan(k) + math::asin(arg);

    double asymptote = (dc > 1e-9) ? math::acos(-dc) : math::kHalfPi;
    if (theta >= asymptote - 1e-5) return false;

    double s = math::sin(theta);
    double c = math::cos(theta);
    out_ray  = {s * (nx / r), c, s * (ny / r)};
    return true;
}

bool eye_offset_ray_to_pixel(const Vec3& ray,
                             double viewport_w, double viewport_h,
                             double focal_px, double d,
                             Vec2& out_px) noexcept {
    Vec3 u   = ray.normalized();
    double dc = math::clamp(d, 0.0, 1.0);
    double rho = math::hypot(u.x, u.z);
    double theta = math::atan2(rho, u.y);
    double denom = dc + math::cos(theta);
    if (denom <= 1e-6) return false;

    double r = focal_px * (1.0 + dc) * math::sin(theta) / denom;
    if (rho < 1e-12) {
        out_px = {viewport_w * 0.5, viewport_h * 0.5};
        return true;
    }
    out_px.x = viewport_w * 0.5 + r * (u.x / rho);
    out_px.y = viewport_h * 0.5 - r * (u.z / rho);
    return true;
}

} // namespace osv
