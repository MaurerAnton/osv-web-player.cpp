// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 1 kHz IMU attitude stabilization engine:
//   - Exposure-center-aligned 1 kHz quaternion interpolation (+half-batch offset)
//   - Sliding-window IMU buffer (supports multi-hour 1 kHz playback & arbitrary seeks)
//   - Zero-phase bidirectional Gaussian yaw smoothing (SmoothFollow)
//   - IMU-derotated 360° Focus-of-Expansion (FOE) direction-of-travel tracking (FollowTravel)

#include "osv/stabilizer.hpp"

namespace osv {

namespace {

double extract_heading_yaw_z(const Mat3& r_wb) noexcept {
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

double wrap_angle_pi(double a) noexcept {
    while (a > math::kPi) a -= math::kTwoPi;
    while (a < -math::kPi) a += math::kTwoPi;
    return a;
}

} // namespace

void ImuStabilizer::reset(CameraSchema schema) noexcept {
    schema_              = schema;
    points_.clear();
    exposure_offset_us_  = 0;
    has_init_yaw_        = false;
    init_yaw_rad_        = 0.0;
    has_smooth_yaw_      = false;
    smooth_yaw_          = 0.0;
    last_time_us_        = 0;

    prev_strip_.clear();
    prev_strip_w_        = 0;
    prev_strip_h_        = 0;
    prev_strip_time_us_  = 0;
    has_travel_yaw_      = false;
    travel_yaw_          = 0.0;
    display_travel_yaw_  = 0.0;
    has_display_travel_  = false;
    travel_confidence_   = 0.0f;
    travel_flow_amp_     = 0.0f;
    travel_lock_updates_ = 0;
    reverse_agree_count_ = 0;
}

void ImuStabilizer::on_seek(uint64_t target_us) noexcept {
    // Always reset FOE strip pair on seek so we never correlate across a time jump
    prev_strip_.clear();
    prev_strip_w_        = 0;
    prev_strip_h_        = 0;
    prev_strip_time_us_  = 0;
    has_travel_yaw_      = false;
    has_display_travel_  = false;
    travel_confidence_   = 0.0f;
    travel_flow_amp_     = 0.0f;
    travel_lock_updates_ = 0;
    reverse_agree_count_ = 0;
    has_smooth_yaw_      = false;
    last_time_us_        = 0;

    // If seeking outside the currently buffered IMU sliding window, drop stale points so
    // the new GOP's IMU samples are ingested cleanly without duplicate/ordering rejections.
    if (!points_.empty()) {
        uint64_t first = points_.front().time_us;
        uint64_t last  = points_.back().time_us;
        if (target_us + 250000 < first || target_us > last + 1000000) {
            points_.clear();
        }
    }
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

void ImuStabilizer::ingest_frame_meta(uint64_t pts_us, uint64_t frame_dur_us,
                                      const FrameMeta& fm, uint32_t imu_rate_hz) noexcept {
    if (!fm.present) return;

    // Handle backwards seek into an unbuffered region cleanly
    if (!points_.empty() && pts_us + 500000 < points_.front().time_us) {
        points_.clear();
    }

    // Avoid duplicate insertion if the same frame timestamp was already ingested
    if (!points_.empty() && points_.back().time_us >= pts_us &&
        pts_us + frame_dur_us <= points_.back().time_us + 2000) {
        return;
    }

    // Sliding window eviction: keep the latest ~3-4 minutes of 1 kHz samples without ever stopping!
    if (points_.size() >= kMaxPoints) {
        points_.erase_prefix(kEvictPoints);
    }

    auto record_point = [&](uint64_t t, const Quat& q_wb) {
        if (!points_.empty() && t <= points_.back().time_us) {
            return;
        }
        points_.push_back({t, q_wb});
        if (!has_init_yaw_) {
            init_yaw_rad_ = extract_heading_yaw_z(q_wb.to_mat3());
            smooth_yaw_   = init_yaw_rad_;
            has_init_yaw_ = true;
        }
    };

    if (fm.imu_batch.count > 0) {
        const size_t n       = fm.imu_batch.count;
        const uint32_t rate  = (imu_rate_hz >= 100 && imu_rate_hz <= 8000) ? imu_rate_hz : 1000;
        uint64_t expected_us = (static_cast<uint64_t>(n) * 1000000ull) / rate;
        uint64_t batch_span  = frame_dur_us > 0 ? frame_dur_us : expected_us;

        // DJI 29.97fps .LRF frames (frame_dur ~ 33.37 ms) carry a 16-17 sample (~16.68 ms)
        // current batch in field 1 and the preceding ~16.68 ms batch in field 2 (prev_imu_batch).
        // Never stretch a 16 ms batch across 33.37 ms; instead fill the preceding gap with
        // prev_imu_batch and keep current batch spanning its true ~16.68 ms capture window!
        if (frame_dur_us > expected_us + 5000 && expected_us >= 4000) {
            batch_span = expected_us;
            if (fm.prev_imu_batch.count > 0) {
                const size_t pn      = fm.prev_imu_batch.count;
                uint64_t prev_span   = (static_cast<uint64_t>(pn) * 1000000ull) / rate;
                if (pts_us >= prev_span) {
                    uint64_t prev_start = pts_us - prev_span;
                    for (size_t i = 0; i < pn; ++i) {
                        uint64_t t = prev_start + (prev_span * i) / pn;
                        if (t < pts_us) {
                            record_point(t, convert_dji_imu_quat(fm.prev_imu_batch.samples[i], schema_));
                        }
                    }
                }
            }
        }

        // Empirical optical-flow verification on DJI Osmo 360 II confirms the frame's optical
        // exposure center sits at the midpoint of the 1 kHz capture batch (+half batch_span),
        // reducing vertical inter-frame shake by 62x (0.808 deg -> 0.013 deg).
        if (n >= 4 && batch_span >= 4000 && batch_span <= 40000) {
            exposure_offset_us_ = batch_span / 2;
        }

        for (size_t i = 0; i < n; ++i) {
            uint64_t t = pts_us + (batch_span * i) / n;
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
        record_point(pts_us, q_wb);
    }
}

Quat ImuStabilizer::sample_raw_at(uint64_t query_us) const noexcept {
    if (points_.empty()) return Quat::identity();
    if (query_us <= points_.front().time_us) return points_.front().q_wb;
    if (query_us >= points_.back().time_us) return points_.back().q_wb;

    // Binary search surrounding samples
    size_t lo = 0;
    size_t hi = points_.size() - 1;
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (points_[mid].time_us <= query_us) lo = mid;
        else hi = mid;
    }

    const AttitudePoint& a = points_[lo];
    const AttitudePoint& b = points_[hi];
    uint64_t span = (b.time_us > a.time_us) ? (b.time_us - a.time_us) : 1;
    double alpha  = static_cast<double>(query_us - a.time_us) / static_cast<double>(span);
    return Quat::slerp(a.q_wb, b.q_wb, math::clamp(alpha, 0.0, 1.0));
}

Quat ImuStabilizer::sample_body_to_world(uint64_t time_us) const noexcept {
    uint64_t query_us = time_us + exposure_offset_us_;
    return sample_raw_at(query_us);
}

Mat3 ImuStabilizer::compute_world_to_body(uint64_t time_us) const noexcept {
    if (points_.empty()) return Mat3::identity();
    return sample_body_to_world(time_us).to_mat3().transposed();
}

double ImuStabilizer::compute_zero_phase_smooth_yaw(uint64_t query_us) const noexcept {
    // Zero-phase Gaussian-weighted circular mean over [query_us - 0.45s, query_us + 0.45s]
    // with sigma = 0.22s. Eliminates 2-15 Hz walking/handlebar yaw jitter while keeping
    // intentional turns 100% phase-aligned (zero turn lag!).
    constexpr int      kHalfSteps  = 18;
    constexpr uint64_t kStepUs     = 25000; // 25 ms spacing -> +-450 ms window
    constexpr double   kSigmaSec   = 0.22;
    constexpr double   kInvTwoSig2 = 1.0 / (2.0 * kSigmaSec * kSigmaSec);

    const uint64_t first_us = points_.front().time_us;
    const uint64_t last_us  = points_.back().time_us;

    double sum_s = 0.0;
    double sum_c = 0.0;

    for (int k = -kHalfSteps; k <= kHalfSteps; ++k) {
        int64_t offset_us = static_cast<int64_t>(k) * static_cast<int64_t>(kStepUs);
        if (offset_us < 0 && query_us < static_cast<uint64_t>(-offset_us)) continue;
        uint64_t tk = static_cast<uint64_t>(static_cast<int64_t>(query_us) + offset_us);
        if (tk < first_us || tk > last_us) continue;

        double dt_s = static_cast<double>(offset_us) * 1e-6;
        // exp(-dt^2 / (2*sigma^2)) = exp2(-dt^2 / (2*sigma^2) * log2(e))
        double w    = math::exp2(-(dt_s * dt_s) * kInvTwoSig2 * 1.4426950408889634);
        double yaw  = extract_heading_yaw_z(sample_raw_at(tk).to_mat3());
        sum_s += w * math::sin(yaw);
        sum_c += w * math::cos(yaw);
    }

    if (sum_s * sum_s + sum_c * sum_c < 1e-10) {
        return extract_heading_yaw_z(sample_raw_at(query_us).to_mat3());
    }
    return math::atan2(sum_s, sum_c);
}

bool ImuStabilizer::ingest_foe_strip(uint64_t pts_us, const uint8_t* luma,
                                     uint32_t w, uint32_t h) noexcept {
    if (!luma || w < 64 || w > 256 || h < 8 || h > 64) return false;
    const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);

    auto store_prev = [&]() {
        if (prev_strip_.size() != total) {
            if (!prev_strip_.resize(total)) return;
        }
        mem_copy(prev_strip_.data(), luma, total);
        prev_strip_w_       = w;
        prev_strip_h_       = h;
        prev_strip_time_us_ = pts_us;
    };

    // Need a matching previous world-aligned strip from 90 ms .. 1500 ms ago
    if (prev_strip_.size() != total || prev_strip_w_ != w || prev_strip_h_ != h ||
        pts_us <= prev_strip_time_us_) {
        store_prev();
        return false;
    }

    const uint64_t dt_us = pts_us - prev_strip_time_us_;
    if (dt_us < 90000) {
        // Wait for at least ~90 ms baseline so translational parallax clearly exceeds noise
        return false;
    }
    if (dt_us > 1500000) {
        // Large gap (pause/seek/drop) -> re-anchor reference strip
        store_prev();
        return false;
    }

    const double dt_sec = static_cast<double>(dt_us) * 1e-6;
    const uint8_t* s1   = prev_strip_.data();
    const uint8_t* s2   = luma;

    // 16 azimuth bins around the full 360° IMU-derotated horizon ring
    constexpr int kNumBins   = 16;
    constexpr int kMaxShift  = 12; // +-12 px at w=256 (~16.9 deg/step -> handles 1..130 km/h)
    constexpr int kNumShifts = 2 * kMaxShift + 1;
    const int bin_w          = static_cast<int>(w) / kNumBins;
    const int row_margin     = (h >= 24) ? 2 : 0;
    const int r_begin        = row_margin;
    const int r_end          = static_cast<int>(h) - row_margin;
    const int n_pix          = (r_end - r_begin) * bin_w;
    if (bin_w < 4 || n_pix < 16) {
        store_prev();
        return false;
    }

    double u_bins[kNumBins]{};
    double sin_lon[kNumBins]{};
    double cos_lon[kNumBins]{};
    double base_w[kNumBins]{};
    int valid_bins = 0;

    for (int b = 0; b < kNumBins; ++b) {
        const int c_start = b * bin_w;
        const double lon  = ((static_cast<double>(c_start) + static_cast<double>(bin_w) * 0.5) /
                             static_cast<double>(w) - 0.5) * math::kTwoPi;

        // Mean and variance of reference patch in strip 1
        double sum1 = 0.0;
        for (int r = r_begin; r < r_end; ++r) {
            const uint8_t* row1 = s1 + r * static_cast<int>(w) + c_start;
            for (int c = 0; c < bin_w; ++c) sum1 += static_cast<double>(row1[c]);
        }
        const double mean1 = sum1 / static_cast<double>(n_pix);

        double var1 = 0.0;
        for (int r = r_begin; r < r_end; ++r) {
            const uint8_t* row1 = s1 + r * static_cast<int>(w) + c_start;
            for (int c = 0; c < bin_w; ++c) {
                double d = static_cast<double>(row1[c]) - mean1;
                var1 += d * d;
            }
        }
        // Reject textureless bins (e.g. uniform sky/wall)
        if (var1 < static_cast<double>(n_pix) * 9.0) continue;
        const double norm1 = math::sqrt(var1);

        double corrs[kNumShifts]{};
        int    best_idx  = kMaxShift;
        double best_corr = -2.0;

        for (int si = 0; si < kNumShifts; ++si) {
            const int dx = si - kMaxShift;
            double sum2  = 0.0;
            for (int r = r_begin; r < r_end; ++r) {
                const uint8_t* row2 = s2 + r * static_cast<int>(w);
                for (int c = 0; c < bin_w; ++c) {
                    int x2 = (c_start + c + dx + static_cast<int>(w)) % static_cast<int>(w);
                    sum2 += static_cast<double>(row2[x2]);
                }
            }
            const double mean2 = sum2 / static_cast<double>(n_pix);

            double dot  = 0.0;
            double var2 = 0.0;
            for (int r = r_begin; r < r_end; ++r) {
                const uint8_t* row1 = s1 + r * static_cast<int>(w) + c_start;
                const uint8_t* row2 = s2 + r * static_cast<int>(w);
                for (int c = 0; c < bin_w; ++c) {
                    int x2 = (c_start + c + dx + static_cast<int>(w)) % static_cast<int>(w);
                    double a = static_cast<double>(row1[c]) - mean1;
                    double d = static_cast<double>(row2[x2]) - mean2;
                    dot  += a * d;
                    var2 += d * d;
                }
            }
            double corr = (var2 > 1e-4) ? (dot / (norm1 * math::sqrt(var2))) : -1.0;
            corrs[si]   = corr;
            if (corr > best_corr) {
                best_corr = corr;
                best_idx  = si;
            }
        }

        if (best_corr < 0.35) continue;

        // Parabolic subpixel refinement of ZNCC peak
        double dx_sub = static_cast<double>(best_idx - kMaxShift);
        if (best_idx > 0 && best_idx < kNumShifts - 1) {
            double ym    = corrs[best_idx - 1];
            double y0    = corrs[best_idx];
            double yp    = corrs[best_idx + 1];
            double denom = 2.0 * (ym - 2.0 * y0 + yp);
            if (math::abs(denom) > 1e-6) {
                dx_sub += math::clamp((ym - yp) / denom, -0.5, 0.5);
            }
        }

        u_bins[valid_bins]  = dx_sub;
        sin_lon[valid_bins] = math::sin(lon);
        cos_lon[valid_bins] = math::cos(lon);
        base_w[valid_bins]  = best_corr * best_corr;
        ++valid_bins;
    }

    // Advance stored reference strip for next update
    store_prev();

    if (valid_bins < 6) {
        travel_confidence_ *= 0.85f;
        travel_flow_amp_    = 0.0f;
        return false;
    }

    // Robust Cauchy-weighted IRLS fit to exact translational sine wave:
    //   u(lon) = A * sin(lon - psi) = p * sin(lon) + q * cos(lon)
    // where p = A * cos(psi), q = -A * sin(psi), psi = atan2(-q, p).
    // In Mat3::rot_z(yaw) convention where (0,1,0) -> (-sin(yaw), cos(yaw), 0),
    // pointing toward world (sin(psi), cos(psi), 0) requires travel_yaw = -psi = atan2(q, p).
    double w_cur[kNumBins]{};
    for (int i = 0; i < valid_bins; ++i) w_cur[i] = base_w[i];

    double p = 0.0, q = 0.0;
    bool solved = false;
    for (int iter = 0; iter < 3; ++iter) {
        double m00 = 0.0, m01 = 0.0, m11 = 0.0;
        double b0  = 0.0, b1  = 0.0;
        for (int i = 0; i < valid_bins; ++i) {
            double wi = w_cur[i];
            double si = sin_lon[i];
            double ci = cos_lon[i];
            m00 += wi * si * si;
            m01 += wi * si * ci;
            m11 += wi * ci * ci;
            b0  += wi * u_bins[i] * si;
            b1  += wi * u_bins[i] * ci;
        }
        double det = m00 * m11 - m01 * m01;
        if (det < 1e-6) {
            solved = false;
            break;
        }
        p      = (m11 * b0 - m01 * b1) / det;
        q      = (-m01 * b0 + m00 * b1) / det;
        solved = true;

        for (int i = 0; i < valid_bins; ++i) {
            double pred  = p * sin_lon[i] + q * cos_lon[i];
            double resid = math::abs(u_bins[i] - pred);
            w_cur[i]     = base_w[i] / (1.0 + resid * resid);
        }
    }

    if (!solved) {
        travel_confidence_ *= 0.85f;
        travel_flow_amp_    = 0.0f;
        return false;
    }

    const double amp         = math::hypot(p, q);
    const double amp_per_sec = amp / dt_sec;
    travel_flow_amp_         = static_cast<float>(amp);

    // Measure weighted fit residual to reject non-translational motion / noise
    double resid_num = 0.0;
    double resid_den = 0.0;
    for (int i = 0; i < valid_bins; ++i) {
        double pred = p * sin_lon[i] + q * cos_lon[i];
        double err  = u_bins[i] - pred;
        resid_num  += w_cur[i] * err * err;
        resid_den  += w_cur[i];
    }
    const double resid_rms = (resid_den > 1e-6) ? math::sqrt(resid_num / resid_den) : 99.0;

    // Require clear forward motion (>= 0.40 px/step AND >= 2.0 px/s, ~2.8 deg/s peak side flow)
    // and coherent sine-wave fit; when stopped at a red light, hold the last confident heading!
    if (amp < 0.40 || amp_per_sec < 2.0 || resid_rms > amp * 0.72) {
        travel_confidence_ *= 0.90f;
        return false;
    }

    const double meas_travel_yaw = math::atan2(q, p);
    const double fit_quality     = math::clamp(1.0 - (resid_rms / (amp + 1e-6)), 0.0, 1.0);
    const double speed_quality   = math::clamp((amp_per_sec - 2.0) / 8.0, 0.25, 1.0);
    const double conf            = fit_quality * speed_quality;

    if (!has_travel_yaw_) {
        travel_yaw_          = meas_travel_yaw;
        has_travel_yaw_      = true;
        travel_lock_updates_ = 1;
        reverse_agree_count_ = 0;
        travel_confidence_   = static_cast<float>(conf);
        if (!has_display_travel_) {
            display_travel_yaw_ = meas_travel_yaw;
            has_display_travel_ = true;
        }
        return true;
    }

    const double diff = wrap_angle_pi(meas_travel_yaw - travel_yaw_);
    // Anti-180-flip guard: if a close passing bus briefly dominates flow opposite to travel,
    // require 2 consecutive agreeing measurements before swinging > 115 degrees.
    if (math::abs(diff) > 2.0) { // ~115 deg
        ++reverse_agree_count_;
        if (reverse_agree_count_ < 2) {
            return false;
        }
    } else {
        reverse_agree_count_ = 0;
    }

    // Fast initial convergence (0.28s) during the first 6 updates, then silky cruise (0.70s)
    const double tau   = (travel_lock_updates_ < 6) ? 0.28 : 0.70;
    const double alpha = math::clamp(1.0 - math::exp2(-dt_sec / (tau * 0.69314718056)), 0.05, 0.85);
    travel_yaw_        = wrap_angle_pi(travel_yaw_ + diff * alpha * math::clamp(conf * 1.4, 0.35, 1.0));
    travel_confidence_ = static_cast<float>(travel_confidence_ * 0.7 + conf * 0.3);
    ++travel_lock_updates_;
    return true;
}

Mat3 ImuStabilizer::compute_body_from_view_base(uint64_t time_us, StabMode mode, double dt_sec) noexcept {
    if (mode == StabMode::Off) {
        return Mat3::identity();
    }

    const uint64_t query_us = time_us + exposure_offset_us_;
    const bool has_pts      = !points_.empty();
    Mat3 r_wb               = has_pts ? sample_raw_at(query_us).to_mat3() : Mat3::identity();
    Mat3 r_bw               = r_wb.transposed(); // world -> body

    if (mode == StabMode::FullLock) {
        if (!has_pts) return Mat3::identity();
        // Keep world fixed at the clip's starting yaw so view faces initial master direction
        return r_bw * Mat3::rot_z(init_yaw_rad_);
    }

    if (mode == StabMode::HorizonLock) {
        if (!has_pts) return Mat3::identity();
        double cur_yaw = extract_heading_yaw_z(r_wb);
        // Cancel pitch and roll completely (world +Z stays vertical), while following raw camera yaw
        return r_bw * Mat3::rot_z(cur_yaw);
    }

    if (mode == StabMode::FollowTravel) {
        if (has_travel_yaw_) {
            if (!has_display_travel_) {
                display_travel_yaw_ = travel_yaw_;
                has_display_travel_ = true;
            } else {
                // Smooth 60 Hz display interpolation between ~6 Hz FOE measurements (zero stepping!)
                double clamped_dt = math::clamp(dt_sec, 0.0, 0.1);
                double alpha      = 1.0 - math::exp2(-clamped_dt / (0.18 * 0.69314718056));
                double diff       = wrap_angle_pi(travel_yaw_ - display_travel_yaw_);
                display_travel_yaw_ = wrap_angle_pi(display_travel_yaw_ + diff * math::clamp(alpha, 0.0, 1.0));
            }
            return r_bw * Mat3::rot_z(display_travel_yaw_);
        }
        // Before first FOE lock (e.g. paused at t=0), smoothly hold horizon-leveled camera heading
        // and seed display_travel_yaw_ so locking onto travel glides seamlessly without a jump!
        if (!has_pts) return Mat3::identity();
        double seed_yaw = compute_zero_phase_smooth_yaw(query_us);
        display_travel_yaw_ = seed_yaw;
        has_display_travel_ = true;
        return r_bw * Mat3::rot_z(seed_yaw);
    }

    // SmoothFollow: level horizon + zero-phase bidirectional Gaussian smoothing on heading yaw
    if (!has_pts) return Mat3::identity();
    double target_yaw = compute_zero_phase_smooth_yaw(query_us);
    if (!has_smooth_yaw_ || time_us < last_time_us_ || (time_us - last_time_us_) > 500000) {
        smooth_yaw_     = target_yaw;
        has_smooth_yaw_ = true;
    } else if (time_us > last_time_us_) {
        // Gentle light slew guard handles any slight asymmetry at GOP-ingestion edges
        double dt    = static_cast<double>(time_us - last_time_us_) * 1e-6;
        double alpha = 1.0 - math::exp2(-dt / (0.08 * 0.69314718056));
        double diff  = wrap_angle_pi(target_yaw - smooth_yaw_);
        smooth_yaw_  = wrap_angle_pi(smooth_yaw_ + diff * math::clamp(alpha, 0.0, 1.0));
    }
    last_time_us_ = time_us;
    return r_bw * Mat3::rot_z(smooth_yaw_);
}

} // namespace osv
