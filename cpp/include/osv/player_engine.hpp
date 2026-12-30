// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Top-level C++ PlayerEngine orchestrating OSV demuxing, DJMD calibration/IMU,
// stabilization, 10-bit D-Log M / HDR color science, interactive camera, and GPU uniform packing.

#pragma once

#include "osv/camera.hpp"
#include "osv/color.hpp"
#include "osv/djmd.hpp"
#include "osv/fmp4.hpp"
#include "osv/geometry.hpp"
#include "osv/isobmff.hpp"
#include "osv/platform.hpp"
#include "osv/stabilizer.hpp"
#include "osv/timeline.hpp"

namespace osv {

// Exact std140 / WGSL-aligned 400-byte uniform block (25 x vec4<f32>).
// Shared verbatim between C++ WASM, WebGPU WGSL, and WebGL2 GLSL shaders.
struct alignas(16) GpuUniformBlock {
    static constexpr size_t kVec4Count  = 25;
    static constexpr size_t kFloatCount = kVec4Count * 4;
    float f[kFloatCount]{};
};

static_assert(sizeof(GpuUniformBlock) == 400, "GpuUniformBlock must be exactly 400 bytes");

struct ClipSummary {
    uint32_t     video_width         = 0;
    uint32_t     video_height        = 0;
    uint32_t     bit_depth           = 10;
    uint32_t     total_video_samples = 0;
    uint32_t     total_audio_samples = 0;
    uint32_t     total_djmd_samples  = 0;
    uint32_t     audio_channels      = 0;
    uint32_t     audio_sample_rate   = 0;
    uint32_t     dropped_frames      = 0;
    uint64_t     duration_us         = 0;
    double       nominal_fps         = 60.0;
    VideoLayout  layout              = VideoLayout::Unknown;
    CameraSchema schema              = CameraSchema::Unknown;
    ColorMode    color_mode          = ColorMode::Normal;
    ExtriLensMode extri_lens_mode    = ExtriLensMode::NativeRefine;
    uint8_t      calibration_slot    = 0;
    bool         has_calibration     = false;
    bool         has_camd            = false;
    FixedStr<64> product_name{};
    FixedStr<32> firmware_version{};
    FixedStr<64> proto_file_name{};
    FixedStr<64> video0_codec{};
    FixedStr<64> video1_codec{};
    FixedStr<64> audio_codec{};
};

class PlayerEngine {
public:
    void reset(uint64_t total_file_size) noexcept;

    // Streaming init protocol
    bool next_init_request(ByteRange& out_range) const noexcept { return demuxer_.next_init_request(out_range); }
    bool feed_init_chunk(uint64_t file_offset, ByteSpan data) noexcept;
    bool load_full_buffer(ByteSpan full_file) noexcept;

    bool is_ready() const noexcept { return demuxer_.phase() == DemuxPhase::Ready; }
    DemuxPhase phase() const noexcept { return demuxer_.phase(); }
    const char* error_message() const noexcept { return demuxer_.error_message(); }

    // Ingest a per-frame djmd sample (called as streaming chunks arrive)
    bool ingest_djmd_sample(uint32_t sample_idx, ByteSpan payload) noexcept;

    // Notify engine of a timeline seek (resets FOE strip baseline & out-of-window IMU buffer)
    void on_seek(uint64_t target_us) noexcept { stabilizer_.on_seek(target_us); }

    // Pack an IMU-derotated world-aligned equirectangular uniform block for the FOE strip pass
    const GpuUniformBlock& pack_foe_uniforms(uint64_t video_time_us,
                                             uint32_t strip_w, uint32_t strip_h) noexcept;

    // Feed a world-aligned horizon grayscale strip (w x h) to the 360° FOE direction-of-travel tracker
    bool ingest_foe_strip(uint64_t pts_us, const uint8_t* luma, uint32_t w, uint32_t h) noexcept {
        return stabilizer_.ingest_foe_strip(pts_us, luma, w, h);
    }

    // User-facing playback controls
    void set_stabilization_mode(StabMode mode) noexcept { stab_mode_ = mode; }
    void set_calibration_slot(CalibrationSlot slot) noexcept;
    void set_lens_protector_override(int32_t mode) noexcept; // -1 auto, 0 off, 1 on
    void set_color_input_override(int32_t mode) noexcept;    // -1 auto, 0 Normal, 1 DLogM, 2 HLG
    void set_color_output_mode(ColorOutputMode mode) noexcept { color_cfg_.output_mode = mode; }
    void set_exposure_ev(float ev) noexcept { color_cfg_.exposure_ev = math::clamp(ev, -3.0f, 3.0f); }
    void set_saturation(float sat) noexcept { color_cfg_.saturation = math::clamp(sat, 0.0f, 2.0f); }
    void set_seam_feather_deg(float deg) noexcept { feather_rad_ = math::clamp(double(deg), 0.5, 12.0) * math::kDeg2Rad; }
    void set_seam_bias_deg(float deg) noexcept { seam_bias_rad_ = math::clamp(double(deg), -4.0, 4.0) * math::kDeg2Rad; }
    void set_debug_flags(bool seam_overlay, bool grid_overlay) noexcept {
        debug_seam_ = seam_overlay;
        debug_grid_ = grid_overlay;
    }

    // Advance camera physics + IMU stabilization + pack the 400-byte GPU uniform block
    const GpuUniformBlock& update_render_uniforms(double dt_sec, uint64_t video_time_us,
                                                  uint32_t viewport_w, uint32_t viewport_h) noexcept;

    // Sub-system accessors
    const OsvDemuxer&      demuxer() const noexcept { return demuxer_; }
    const ClipTimeline&    timeline() const noexcept { return timeline_; }
    const ClipSummary&     summary() const noexcept { return summary_; }
    const ImuStabilizer&   stabilizer() const noexcept { return stabilizer_; }
    VirtualCamera&         camera() noexcept { return camera_; }
    const VirtualCamera&   camera() const noexcept { return camera_; }
    const GpuUniformBlock& uniforms() const noexcept { return uniforms_; }
    const ScaledLensModel& lens0() const noexcept { return lens0_; }
    const ScaledLensModel& lens1() const noexcept { return lens1_; }
    const FrameMeta&       latest_frame_meta() const noexcept { return latest_frame_; }

    // On-the-fly fMP4 generation (cached output buffer in WASM memory for MSE fallback)
    ByteSpan generate_fmp4_init(int32_t track_slot) noexcept;
    ByteSpan generate_fmp4_media(int32_t track_slot, uint32_t seq_num,
                                 uint32_t start_sample, uint32_t count,
                                 uint64_t src_offset, ByteSpan src_buf) noexcept;

private:
    void finalize_init() noexcept;
    void rebuild_scaled_lenses() noexcept;

    OsvDemuxer          demuxer_{};
    ClipTimeline        timeline_{};
    ImuStabilizer       stabilizer_{};
    VirtualCamera       camera_{};
    ClipSummary         summary_{};
    ClipMeta            clip_meta_{};
    StreamMeta          stream_meta_{};
    FrameMeta           latest_frame_{};
    ScaledLensModel     lens0_{};
    ScaledLensModel     lens1_{};
    ColorPipelineConfig color_cfg_{};
    GpuUniformBlock     uniforms_{};
    GpuUniformBlock     foe_uniforms_{};

    StabMode            stab_mode_          = StabMode::SmoothFollow;
    CalibrationSlot     cal_slot_req_       = CalibrationSlot::Auto;
    int32_t             lens_guard_override_ = -1; // -1 = auto from extri_lens_mode
    int32_t             color_in_override_   = -1; // -1 = auto from StreamMeta.color_mode
    double              theta_max_rad_      = kDefaultThetaMaxRad;
    double              feather_rad_        = kDefaultFeatherRad;
    double              seam_bias_rad_      = 0.0;
    bool                debug_seam_         = false;
    bool                debug_grid_         = false;

    Vec<uint8_t>        fmp4_scratch_{};
};

} // namespace osv
