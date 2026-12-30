// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Top-level C++ PlayerEngine implementation.

#include "osv/player_engine.hpp"

namespace osv {

void PlayerEngine::reset(uint64_t total_file_size) noexcept {
    demuxer_.reset(total_file_size);
    stabilizer_.reset(CameraSchema::Osmo360);
    camera_.reset();
    summary_            = ClipSummary{};
    clip_meta_          = ClipMeta{};
    stream_meta_        = StreamMeta{};
    latest_frame_       = FrameMeta{};
    color_cfg_          = ColorPipelineConfig{};
    uniforms_           = GpuUniformBlock{};
    foe_uniforms_       = GpuUniformBlock{};
    stab_mode_          = StabMode::SmoothFollow;
    cal_slot_req_       = CalibrationSlot::Auto;
    lens_guard_override_ = -1;
    color_in_override_   = -1;
    theta_max_rad_      = kDefaultThetaMaxRad;
    feather_rad_        = kDefaultFeatherRad;
    seam_bias_rad_      = 0.0;
    debug_seam_         = false;
    debug_grid_         = false;
    fmp4_scratch_.clear();
}

bool PlayerEngine::feed_init_chunk(uint64_t file_offset, ByteSpan data) noexcept {
    bool was_ready = is_ready();
    if (!demuxer_.feed_init_chunk(file_offset, data)) return false;
    if (!was_ready && is_ready()) {
        finalize_init();
    }
    return true;
}

bool PlayerEngine::load_full_buffer(ByteSpan full_file) noexcept {
    reset(full_file.size());
    if (!demuxer_.parse_full_buffer(full_file)) return false;
    finalize_init();

    // Also ingest all djmd frames immediately when full buffer is available
    const TrackInfo* dj = demuxer_.track(demuxer_.djmd_track_idx());
    if (dj) {
        for (uint32_t i = 0; i < dj->samples.size(); ++i) {
            const SampleEntry& se = dj->samples[i];
            if (se.offset + se.size <= full_file.size() && se.size > 0) {
                ingest_djmd_sample(i, full_file.subspan(static_cast<size_t>(se.offset), se.size));
            }
        }
    }
    return true;
}

void PlayerEngine::finalize_init() noexcept {
    const TrackInfo* v0 = demuxer_.track(demuxer_.video0_track_idx());
    const TrackInfo* v1 = demuxer_.track(demuxer_.video1_track_idx());
    const TrackInfo* au = demuxer_.track(demuxer_.audio_track_idx());
    const TrackInfo* dj = demuxer_.track(demuxer_.djmd_track_idx());

    if (v0) timeline_.build(*v0);

    // Extract calibration & clip metadata from 'camd' or 'djmd' sample 0
    CameraSchema schema = CameraSchema::Osmo360;
    bool got_meta       = false;
    if (!demuxer_.camd_mdat_bytes().empty()) {
        got_meta = decode_camd_mdat(demuxer_.camd_mdat_bytes(), clip_meta_, stream_meta_, schema);
    }
    if ((!got_meta || !stream_meta_.has_dewarp) && !demuxer_.djmd0_bytes().empty()) {
        DjmdSample s0{};
        if (decode_djmd_sample(demuxer_.djmd0_bytes(), s0)) {
            schema = s0.schema;
            if (s0.clip.present) clip_meta_ = s0.clip;
            if (s0.stream.present) stream_meta_ = s0.stream;
            if (s0.frame.present && dj && !dj->samples.empty()) {
                latest_frame_ = s0.frame;
            }
            got_meta = true;
        }
    }

    stabilizer_.reset(schema);

    // Populate ClipSummary
    summary_ = ClipSummary{};
    summary_.layout          = demuxer_.layout();
    summary_.schema          = schema;
    summary_.has_camd        = demuxer_.has_camd();
    summary_.color_mode      = stream_meta_.color_mode;
    summary_.extri_lens_mode = stream_meta_.extri_lens_mode;
    summary_.product_name    = clip_meta_.product_name;
    summary_.firmware_version = clip_meta_.firmware_version;
    summary_.proto_file_name = clip_meta_.proto_file_name;

    if (v0) {
        summary_.video_width         = v0->width;
        summary_.video_height        = v0->height;
        summary_.bit_depth           = stream_meta_.bit_depth ? stream_meta_.bit_depth : v0->bit_depth;
        summary_.total_video_samples = static_cast<uint32_t>(v0->samples.size());
        summary_.video0_codec        = v0->codec_string;
        summary_.nominal_fps         = timeline_.info().nominal_fps;
        summary_.duration_us         = timeline_.info().duration_us;
        summary_.dropped_frames      = timeline_.info().dropped_frames;
    }
    if (v1) {
        summary_.video1_codec = v1->codec_string;
    }
    if (au) {
        summary_.total_audio_samples = static_cast<uint32_t>(au->samples.size());
        summary_.audio_channels      = au->channel_count;
        summary_.audio_sample_rate   = au->sample_rate;
        summary_.audio_codec         = au->codec_string;
    }
    if (dj) {
        summary_.total_djmd_samples = static_cast<uint32_t>(dj->samples.size());
    }

    color_cfg_.input_mode = color_input_from_djmd(stream_meta_.color_mode);
    rebuild_scaled_lenses();
}

void PlayerEngine::rebuild_scaled_lenses() noexcept {
    DewarpParams slave_cal{};
    DewarpParams master_cal{};
    uint8_t selected_slot = 0;

    if (stream_meta_.has_dewarp &&
        stream_meta_.dewarp.select_pair(cal_slot_req_, slave_cal, master_cal, &selected_slot)) {
        summary_.has_calibration  = true;
        summary_.calibration_slot = selected_slot;
    } else {
        nominal_osmo360_calibration(slave_cal, master_cal);
        summary_.has_calibration  = false;
        summary_.calibration_slot = 0;
    }

    uint32_t w = summary_.video_width ? summary_.video_width : 3840;
    uint32_t h = summary_.video_height ? summary_.video_height : 3840;
    bool is_lrf = (summary_.layout == VideoLayout::SideBySideLrf);

    lens0_ = scale_lens_to_stream(slave_cal, w, h, clip_meta_.digital_focal_length, is_lrf);
    lens1_ = scale_lens_to_stream(master_cal, w, h, clip_meta_.digital_focal_length, is_lrf);
}

void PlayerEngine::set_calibration_slot(CalibrationSlot slot) noexcept {
    cal_slot_req_ = slot;
    rebuild_scaled_lenses();
}

void PlayerEngine::set_lens_protector_override(int32_t mode) noexcept {
    lens_guard_override_ = math::clamp(mode, -1, 1);
}

void PlayerEngine::set_color_input_override(int32_t mode) noexcept {
    color_in_override_ = math::clamp(mode, -1, 2);
}

bool PlayerEngine::ingest_djmd_sample(uint32_t sample_idx, ByteSpan payload) noexcept {
    DjmdSample s{};
    if (!decode_djmd_sample(payload, s, summary_.schema)) return false;

    // Sample 0 may deliver calibration/color info if camd was absent
    if (sample_idx == 0) {
        bool need_rebuild = false;
        if (s.clip.present && !clip_meta_.present) {
            clip_meta_                = s.clip;
            summary_.schema           = s.schema;
            summary_.product_name     = s.clip.product_name;
            summary_.firmware_version = s.clip.firmware_version;
            summary_.proto_file_name  = s.clip.proto_file_name;
            need_rebuild              = true;
        }
        if (s.stream.present && !stream_meta_.has_dewarp && s.stream.has_dewarp) {
            stream_meta_             = s.stream;
            summary_.color_mode      = s.stream.color_mode;
            summary_.extri_lens_mode = s.stream.extri_lens_mode;
            color_cfg_.input_mode    = color_input_from_djmd(s.stream.color_mode);
            need_rebuild             = true;
        }
        if (need_rebuild) rebuild_scaled_lenses();
    }

    if (s.frame.present) {
        latest_frame_ = s.frame;
        const TrackInfo* v0 = demuxer_.track(demuxer_.video0_track_idx());
        uint64_t pts_us = v0 && sample_idx < v0->samples.size()
                              ? v0->sample_pts_us(sample_idx)
                              : timeline_.time_us_for_sample(sample_idx);
        uint64_t dur_us = v0 && sample_idx < v0->samples.size()
                              ? v0->sample_dur_us(sample_idx)
                              : timeline_.info().frame_duration_us;
        stabilizer_.ingest_frame_meta(pts_us, dur_us, s.frame, clip_meta_.imu_sampling_rate);
    }
    return true;
}

const GpuUniformBlock& PlayerEngine::pack_foe_uniforms(uint64_t video_time_us,
                                                       uint32_t strip_w,
                                                       uint32_t strip_h) noexcept {
    double vw = strip_w > 0 ? static_cast<double>(strip_w) : 256.0;
    double vh = strip_h > 0 ? static_cast<double>(strip_h) : 128.0;

    // Pure IMU world -> body derotation (NO user camera offset):
    // Equirectangular pixel lon = (u - 0.5) * 2*pi maps directly to world azimuth!
    Mat3 r_bw = stabilizer_.compute_world_to_body(video_time_us);

    bool lens_guard_active = (lens_guard_override_ == 1) ||
                             (lens_guard_override_ < 0 &&
                              summary_.extri_lens_mode == ExtriLensMode::LensGuards);

    auto set_vec4 = [&](size_t idx, float a, float b, float c, float d) {
        foe_uniforms_.f[idx * 4 + 0] = a;
        foe_uniforms_.f[idx * 4 + 1] = b;
        foe_uniforms_.f[idx * 4 + 2] = c;
        foe_uniforms_.f[idx * 4 + 3] = d;
    };
    auto set_mat3 = [&](size_t start_idx, const Mat3& M) {
        set_vec4(start_idx + 0, static_cast<float>(M.m[0]), static_cast<float>(M.m[1]), static_cast<float>(M.m[2]), 0.0f);
        set_vec4(start_idx + 1, static_cast<float>(M.m[3]), static_cast<float>(M.m[4]), static_cast<float>(M.m[5]), 0.0f);
        set_vec4(start_idx + 2, static_cast<float>(M.m[6]), static_cast<float>(M.m[7]), static_cast<float>(M.m[8]), 0.0f);
    };

    // u[0]: view_params
    set_vec4(0, static_cast<float>(vw), static_cast<float>(vh), 1.0f, 0.0f);
    // u[1]: Equirect360 (1), active video layout, Normal (0), Passthrough (3) for speed & linear contrast
    set_vec4(1,
             static_cast<float>(static_cast<uint32_t>(ProjectionMode::Equirect360)),
             static_cast<float>(static_cast<uint32_t>(summary_.layout)),
             0.0f,
             static_cast<float>(static_cast<uint32_t>(ColorOutputMode::Passthrough)));
    // u[2]: stitch_params
    set_vec4(2,
             static_cast<float>(theta_max_rad_),
             static_cast<float>(feather_rad_),
             lens_guard_active ? 1.0f : 0.0f,
             static_cast<float>(seam_bias_rad_));
    // u[3]: neutral grade
    set_vec4(3, 1.0f, 1.0f, 1.0f, 1.0f);

    // u[4..12]: R_bw, R_lens0, R_lens1
    set_mat3(4, r_bw);
    set_mat3(7, lens0_.r_lens);
    set_mat3(10, lens1_.r_lens);

    // u[13..18]: Kannala-Brandt intrinsics for lens 0 & lens 1
    set_vec4(13,
             static_cast<float>(lens0_.fx / lens0_.stream_w),
             static_cast<float>(lens0_.fy / lens0_.stream_h),
             static_cast<float>(lens0_.cx / lens0_.stream_w),
             static_cast<float>(lens0_.cy / lens0_.stream_h));
    set_vec4(14,
             static_cast<float>(lens0_.k[0]), static_cast<float>(lens0_.k[1]),
             static_cast<float>(lens0_.k[2]), static_cast<float>(lens0_.k[3]));
    set_vec4(15,
             static_cast<float>(lens0_.k[4]), static_cast<float>(lens0_.p[0]),
             static_cast<float>(lens0_.p[1]), static_cast<float>(lens0_.stream_w / lens0_.stream_h));

    set_vec4(16,
             static_cast<float>(lens1_.fx / lens1_.stream_w),
             static_cast<float>(lens1_.fy / lens1_.stream_h),
             static_cast<float>(lens1_.cx / lens1_.stream_w),
             static_cast<float>(lens1_.cy / lens1_.stream_h));
    set_vec4(17,
             static_cast<float>(lens1_.k[0]), static_cast<float>(lens1_.k[1]),
             static_cast<float>(lens1_.k[2]), static_cast<float>(lens1_.k[3]));
    set_vec4(18,
             static_cast<float>(lens1_.k[4]), static_cast<float>(lens1_.p[0]),
             static_cast<float>(lens1_.p[1]), static_cast<float>(lens1_.stream_w / lens1_.stream_h));

    set_vec4(19, 0.0f, 0.0f, 0.0f, 0.0f);
    set_vec4(20, 0.0f, 0.0f, 0.0f, 1.0f);
    set_mat3(21, Mat3::identity());
    set_vec4(24, 0.0f, 0.0f, 203.0f, static_cast<float>(static_cast<double>(video_time_us) * 1e-6));

    return foe_uniforms_;
}

const GpuUniformBlock& PlayerEngine::update_render_uniforms(double dt_sec, uint64_t video_time_us,
                                                            uint32_t viewport_w,
                                                            uint32_t viewport_h) noexcept {
    camera_.step(dt_sec);

    double vw = viewport_w > 0 ? static_cast<double>(viewport_w) : 1280.0;
    double vh = viewport_h > 0 ? static_cast<double>(viewport_h) : 720.0;

    const CameraState& cs = camera_.state();
    double focal_px = eye_offset_focal_px(vw, cs.hfov_deg, cs.eye_offset);

    Mat3 r_body_base = stabilizer_.compute_body_from_view_base(video_time_us, stab_mode_, dt_sec);
    Mat3 r_view      = camera_.rotation_matrix();
    Mat3 r_total     = r_body_base * r_view;

    ColorInputMode in_mode = (color_in_override_ >= 0)
                                 ? static_cast<ColorInputMode>(color_in_override_)
                                 : color_cfg_.input_mode;
    ColorOutputMode out_mode = color_cfg_.output_mode;
    DLogMCurveParams dlog    = dlogm_curve_for_schema(summary_.schema);
    Mat3 cmat                = color_gamut_matrix(in_mode, out_mode);

    bool lens_guard_active = (lens_guard_override_ == 1) ||
                             (lens_guard_override_ < 0 &&
                              summary_.extri_lens_mode == ExtriLensMode::LensGuards);

    auto set_vec4 = [&](size_t idx, float a, float b, float c, float d) {
        uniforms_.f[idx * 4 + 0] = a;
        uniforms_.f[idx * 4 + 1] = b;
        uniforms_.f[idx * 4 + 2] = c;
        uniforms_.f[idx * 4 + 3] = d;
    };

    auto set_mat3 = [&](size_t start_idx, const Mat3& M) {
        set_vec4(start_idx + 0, static_cast<float>(M.m[0]), static_cast<float>(M.m[1]), static_cast<float>(M.m[2]), 0.0f);
        set_vec4(start_idx + 1, static_cast<float>(M.m[3]), static_cast<float>(M.m[4]), static_cast<float>(M.m[5]), 0.0f);
        set_vec4(start_idx + 2, static_cast<float>(M.m[6]), static_cast<float>(M.m[7]), static_cast<float>(M.m[8]), 0.0f);
    };

    // u[0]: view_params
    set_vec4(0, static_cast<float>(vw), static_cast<float>(vh),
             static_cast<float>(focal_px), static_cast<float>(cs.eye_offset));
    // u[1]: mode_params
    set_vec4(1,
             static_cast<float>(static_cast<uint32_t>(cs.projection)),
             static_cast<float>(static_cast<uint32_t>(summary_.layout)),
             static_cast<float>(static_cast<uint32_t>(in_mode)),
             static_cast<float>(static_cast<uint32_t>(out_mode)));
    // u[2]: stitch_params
    set_vec4(2,
             static_cast<float>(theta_max_rad_),
             static_cast<float>(feather_rad_),
             lens_guard_active ? 1.0f : 0.0f,
             static_cast<float>(seam_bias_rad_));
    // u[3]: grade_params
    set_vec4(3,
             static_cast<float>(math::exp2(color_cfg_.exposure_ev)),
             color_cfg_.saturation,
             color_cfg_.gain_lens0,
             color_cfg_.gain_lens1);

    // u[4..6]: R_total (view -> body)
    set_mat3(4, r_total);
    // u[7..9]: R_lens0 (body -> lens0 / slave)
    set_mat3(7, lens0_.r_lens);
    // u[10..12]: R_lens1 (body -> lens1 / master)
    set_mat3(10, lens1_.r_lens);

    // u[13..15]: Lens 0 (slave) normalized intrinsics & Kannala-Brandt 5-term distortion
    set_vec4(13,
             static_cast<float>(lens0_.fx / lens0_.stream_w),
             static_cast<float>(lens0_.fy / lens0_.stream_h),
             static_cast<float>(lens0_.cx / lens0_.stream_w),
             static_cast<float>(lens0_.cy / lens0_.stream_h));
    set_vec4(14,
             static_cast<float>(lens0_.k[0]), static_cast<float>(lens0_.k[1]),
             static_cast<float>(lens0_.k[2]), static_cast<float>(lens0_.k[3]));
    set_vec4(15,
             static_cast<float>(lens0_.k[4]), static_cast<float>(lens0_.p[0]),
             static_cast<float>(lens0_.p[1]), static_cast<float>(lens0_.stream_w / lens0_.stream_h));

    // u[16..18]: Lens 1 (master) normalized intrinsics & Kannala-Brandt 5-term distortion
    set_vec4(16,
             static_cast<float>(lens1_.fx / lens1_.stream_w),
             static_cast<float>(lens1_.fy / lens1_.stream_h),
             static_cast<float>(lens1_.cx / lens1_.stream_w),
             static_cast<float>(lens1_.cy / lens1_.stream_h));
    set_vec4(17,
             static_cast<float>(lens1_.k[0]), static_cast<float>(lens1_.k[1]),
             static_cast<float>(lens1_.k[2]), static_cast<float>(lens1_.k[3]));
    set_vec4(18,
             static_cast<float>(lens1_.k[4]), static_cast<float>(lens1_.p[0]),
             static_cast<float>(lens1_.p[1]), static_cast<float>(lens1_.stream_w / lens1_.stream_h));

    // u[19..20]: Analytic D-Log M curve parameters
    set_vec4(19, dlog.scale, dlog.y_shift, dlog.x_shift, dlog.cut);
    set_vec4(20, dlog.slope1, dlog.intercept1, dlog.slope2, dlog.mid_gray_scale);

    // u[21..23]: Gamut conversion 3x3 matrix
    set_mat3(21, cmat);

    // u[24]: debug & HDR display peak
    set_vec4(24,
             debug_seam_ ? 1.0f : 0.0f,
             debug_grid_ ? 1.0f : 0.0f,
             color_cfg_.hdr_nits,
             static_cast<float>(static_cast<double>(video_time_us) * 1e-6));

    return uniforms_;
}

ByteSpan PlayerEngine::generate_fmp4_init(int32_t track_slot) noexcept {
    int32_t idx = -1;
    if (track_slot == 0) idx = demuxer_.video0_track_idx();
    else if (track_slot == 1) idx = demuxer_.video1_track_idx();
    else if (track_slot == 2) idx = demuxer_.audio_track_idx();
    const TrackInfo* tr = demuxer_.track(idx);
    if (!tr) return {};
    if (!build_fmp4_init_segment(*tr, fmp4_scratch_)) return {};
    return {fmp4_scratch_.data(), fmp4_scratch_.size()};
}

ByteSpan PlayerEngine::generate_fmp4_media(int32_t track_slot, uint32_t seq_num,
                                           uint32_t start_sample, uint32_t count,
                                           uint64_t src_offset, ByteSpan src_buf) noexcept {
    int32_t idx = -1;
    if (track_slot == 0) idx = demuxer_.video0_track_idx();
    else if (track_slot == 1) idx = demuxer_.video1_track_idx();
    else if (track_slot == 2) idx = demuxer_.audio_track_idx();
    const TrackInfo* tr = demuxer_.track(idx);
    if (!tr) return {};
    if (!build_fmp4_media_segment(*tr, seq_num, start_sample, count, src_offset, src_buf, fmp4_scratch_)) {
        return {};
    }
    return {fmp4_scratch_.data(), fmp4_scratch_.size()};
}

} // namespace osv
