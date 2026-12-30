// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// DJI 'djmd' / 'camd' Protocol Buffer metadata & calibration decoder.
// Supports DJI Osmo 360 (OQ101), DJI Osmo 360 II (OQ102), DJI Avata 360,
// and layout-based auto-detection for future firmware schema revisions.

#pragma once

#include "osv/math.hpp"
#include "osv/platform.hpp"
#include "osv/protobuf.hpp"

namespace osv {

enum class CameraSchema : uint8_t {
    Unknown   = 0,
    Osmo360   = 1, // dvtm_oq101.proto (Osmo 360)
    Osmo360II = 2, // dvtm_oq102.proto (Osmo 360 II)
    Avata360  = 3, // dvtm_avata360.proto
};

enum class ColorMode : int32_t {
    Normal    = 0,
    DCinelike = 1,
    DLog      = 2,
    HLG       = 9,
    Vivid     = 12,
    DLogM     = 19,
    DLog2     = 22,
};

enum class ExtriLensMode : int32_t {
    NativeRefine = 0,
    LensGuards   = 1,
    Underwater   = 2,
};

enum class CalibrationSlot : uint8_t {
    Auto            = 0,  // Best available native slot (native_refine -> native_refine_far -> far_11 -> native)
    NativeRefine    = 1,  // Slots 1/2
    NativeRefineFar = 3,  // Slots 3/4
    LensGuards      = 5,  // Slots 5/6
    WaterAbove      = 7,  // Slots 7/8
    WaterUnder      = 9,  // Slots 9/10
    Native          = 11, // Slots 11/12
    Far07           = 13, // 0.7 m
    Far09           = 15, // 0.9 m
    Far11           = 17, // 1.1 m
    Far12_5         = 19, // 1.25 m
    Far14           = 21, // 1.4 m
    Far16           = 23, // 1.6 m
};

struct DewarpParams {
    bool  valid       = false;
    float fx          = 0.0f;
    float fy          = 0.0f;
    float cx          = 0.0f;
    float cy          = 0.0f;
    float k[5]        = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; // Kannala-Brandt 5-term radial coefficients
    float xi          = 0.0f;
    float width       = 3840.0f;
    float height      = 3840.0f;
    float yaw_deg     = 0.0f;
    float pitch_deg   = 0.0f;
    float roll_deg    = 0.0f;
    float p[2]        = {0.0f, 0.0f}; // tangential terms
    Quat  cam_extri_q = Quat::identity();
    bool  has_quat    = false;
    bool  has_euler   = false;
    float lens_model  = 8.0f;
    float temperature = -1000.0f;

    // Up to 16-point occlusion polygon in calibration pixel space (selfie-stick side)
    static constexpr size_t kMaxOcclusionPts = 16;
    float  occ_x[kMaxOcclusionPts]{};
    float  occ_y[kMaxOcclusionPts]{};
    size_t occ_count = 0;

    // Synthesize body->lens quaternion from Euler degrees when camera omits cam_extri_q
    Quat resolved_extrinsic_q() const noexcept;
};

struct PanoDewarpParams {
    // 1-indexed slots 1..24 stored at [0..23]: odd = slave (track 1), even = master (track 2)
    static constexpr size_t kNumSlots = 24;
    DewarpParams slots[kNumSlots]{};

    bool has_pair(size_t odd_slot_1based) const noexcept;
    bool select_pair(CalibrationSlot requested, DewarpParams& out_slave, DewarpParams& out_master,
                     uint8_t* out_selected_slot = nullptr) const noexcept;
};

struct ClipMeta {
    bool         present             = false;
    FixedStr<64> proto_file_name{};
    FixedStr<32> library_version{};
    FixedStr<32> product_version{};
    FixedStr<64> serial_number{};
    FixedStr<32> firmware_version{};
    FixedStr<64> product_name{};
    uint64_t     clip_timestamp_us   = 0;
    uint32_t     video_stream_num    = 0;
    uint32_t     audio_stream_num    = 0;
    float        digital_focal_length = 0.0f;
    int32_t      eis_status          = 0;
    uint32_t     imu_sampling_rate   = 1000;
    float        sensor_fps          = 0.0f;
    uint32_t     sensor_width        = 3840;
    uint32_t     sensor_height       = 3840;
};

struct StreamMeta {
    bool            present         = false;
    uint32_t        width           = 0;
    uint32_t        height          = 0;
    float           framerate       = 0.0f;
    uint32_t        bit_depth       = 10;
    uint32_t        codec_type      = 1; // 0 = H264, 1 = H265
    ColorMode       color_mode      = ColorMode::Normal;
    bool            has_color_mode  = false;
    ExtriLensMode   extri_lens_mode = ExtriLensMode::NativeRefine;
    PanoDewarpParams dewarp{};
    bool            has_dewarp      = false;
};

struct AttitudeBatch {
    uint32_t timestamp = 0;
    uint32_t vsync     = 0;
    float    offset    = 0.0f;
    static constexpr size_t kMaxSamples = 96; // supports 1 kHz (17/frame) up to 4 kHz (67/frame)
    Quat     samples[kMaxSamples]{};
    size_t   count = 0;
};

struct FrameMeta {
    bool          present           = false;
    uint64_t      frame_seq_num     = 0;
    uint64_t      frame_timestamp_us = 0;
    uint32_t      stream_id         = 0;
    float         iso               = 0.0f;
    int32_t       shutter_num       = 0;
    int32_t       shutter_den       = 0;
    uint32_t      white_balance_k   = 0;
    float         sensor_temp_c     = 0.0f;
    Quat          camera_attitude   = Quat::identity();
    bool          has_attitude      = false;
    Vec3          camera_acc{};
    bool          has_acc           = false;
    AttitudeBatch imu_batch{};
    AttitudeBatch prev_imu_batch{};
};

struct DjmdSample {
    CameraSchema schema = CameraSchema::Osmo360;
    bool         detected_by_layout = false;
    ClipMeta     clip{};
    StreamMeta   stream{};
    FrameMeta    frame{};
};

// Decode a single djmd protobuf sample.
// Pass schema_hint from sample 0 when decoding frames >= 1 (which carry no ClipMeta).
bool decode_djmd_sample(ByteSpan payload, DjmdSample& out,
                        CameraSchema schema_hint = CameraSchema::Unknown) noexcept;

// Scan raw bytes of a 'camd' mdat or nested payload for header + config records.
bool decode_camd_mdat(ByteSpan mdat_payload, ClipMeta& out_clip, StreamMeta& out_stream,
                      CameraSchema& out_schema) noexcept;

// Nominal factory Kannala-Brandt 5-term calibration fallback for Osmo 360 / Osmo 360 II
// when no readable djmd/camd calibration is present.
void nominal_osmo360_calibration(DewarpParams& out_slave, DewarpParams& out_master) noexcept;

// Helper: encode a valid djmd sample 0 + frame sample (used by tests & synthetic OSV generator)
void encode_djmd_sample(const DjmdSample& sample, pb::Writer& out) noexcept;

} // namespace osv
