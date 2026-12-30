// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// C ABI exported from osv_core.wasm (and callable natively in C++ tests).
// Note: all 64-bit byte offsets/timestamps are passed as f64 or u32 pairs
// so JavaScript callers never depend on BigInt glue if unavailable.

#pragma once

#include "osv/platform.hpp"

// Flat C struct for querying a single media sample descriptor across WASM boundary
struct OsvSampleDesc {
    double   offset;      // exact up to 2^53 (~9 petabytes)
    uint32_t size;
    uint32_t is_sync;
    double   pts_us;
    double   dur_us;
};

// Flat C struct for GOP streaming range plan
struct OsvRangePlan {
    double   offset;
    double   length;
    uint32_t audio_start;
    uint32_t audio_count;
};

// Flat C struct for ClipSummary inspection
struct OsvClipInfo {
    uint32_t video_width;
    uint32_t video_height;
    uint32_t bit_depth;
    uint32_t total_video_samples;
    uint32_t total_audio_samples;
    uint32_t total_djmd_samples;
    uint32_t audio_channels;
    uint32_t audio_sample_rate;
    uint32_t dropped_frames;
    uint32_t layout;
    uint32_t schema;
    int32_t  color_mode;
    int32_t  extri_lens_mode;
    uint32_t calibration_slot;
    uint32_t has_calibration;
    uint32_t has_camd;
    double   duration_us;
    double   nominal_fps;
};

// Flat C struct for camera state readback
struct OsvCameraInfo {
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float hfov_deg;
    float eye_offset;
    uint32_t projection;
    uint32_t imu_samples;
    float iso;
    uint32_t wb_kelvin;
};

OSV_EXPORT uint32_t osv_abi_version(void);
OSV_EXPORT void*    osv_wasm_alloc(uint32_t size);
OSV_EXPORT void     osv_wasm_free(void* ptr);

OSV_EXPORT void*    osv_engine_create(double total_file_size);
OSV_EXPORT void     osv_engine_destroy(void* handle);
OSV_EXPORT uint32_t osv_engine_phase(void* handle);
OSV_EXPORT const char* osv_engine_error(void* handle);

// Streaming initialization pull/push API
OSV_EXPORT uint32_t osv_engine_next_init_request(void* handle, double* out_offset, double* out_length);
OSV_EXPORT uint32_t osv_engine_feed_init_chunk(void* handle, double file_offset, const uint8_t* data, uint32_t len);
OSV_EXPORT uint32_t osv_engine_load_full_buffer(void* handle, const uint8_t* data, uint32_t len);

// Clip metadata & codec descriptors
OSV_EXPORT uint32_t osv_engine_get_clip_info(void* handle, OsvClipInfo* out_info);
OSV_EXPORT const char* osv_engine_get_string(void* handle, uint32_t string_id);
// track_slot: 0 = video0 (slave), 1 = video1 (master), 2 = audio, 3 = djmd
OSV_EXPORT const uint8_t* osv_engine_get_codec_config_ptr(void* handle, uint32_t track_slot);
OSV_EXPORT uint32_t       osv_engine_get_codec_config_len(void* handle, uint32_t track_slot);

// Sample indexing, seeking, HEVC IRAP verification & GOP HTTP Range planning
OSV_EXPORT uint32_t osv_engine_sample_count(void* handle, uint32_t track_slot);
OSV_EXPORT uint32_t osv_engine_get_sample(void* handle, uint32_t track_slot, uint32_t index, OsvSampleDesc* out);
OSV_EXPORT uint32_t osv_engine_find_sample_at_us(void* handle, uint32_t track_slot, double pts_us);
OSV_EXPORT uint32_t osv_engine_find_sync_before(void* handle, uint32_t track_slot, uint32_t target_idx);
OSV_EXPORT uint32_t osv_engine_is_hevc_irap(void* handle, uint32_t track_slot, const uint8_t* sample_ptr, uint32_t sample_len);
OSV_EXPORT uint32_t osv_engine_plan_gop_range(void* handle, uint32_t start_video_sample, uint32_t count, OsvRangePlan* out_plan);

// Per-frame DJMD telemetry & IMU ingestion
OSV_EXPORT uint32_t osv_engine_ingest_djmd(void* handle, uint32_t sample_idx, const uint8_t* data, uint32_t len);

// On-the-fly fMP4 remuxing (for MSE fallback)
OSV_EXPORT const uint8_t* osv_engine_build_fmp4_init(void* handle, uint32_t track_slot, uint32_t* out_len);
OSV_EXPORT const uint8_t* osv_engine_build_fmp4_media(void* handle, uint32_t track_slot, uint32_t seq_num,
                                                      uint32_t start_sample, uint32_t count,
                                                      double src_file_offset, const uint8_t* src_ptr,
                                                      uint32_t src_len, uint32_t* out_len);

// Interactive 360 camera, stabilization, calibration & 10-bit color controls
OSV_EXPORT void osv_engine_pointer_drag(void* handle, float dx, float dy, float vp_w, float vp_h);
OSV_EXPORT void osv_engine_pointer_up(void* handle);
OSV_EXPORT void osv_engine_zoom_delta(void* handle, float delta_deg);
OSV_EXPORT void osv_engine_key_velocity(void* handle, float yaw_s, float pitch_s, float roll_s, float fov_s);
OSV_EXPORT void osv_engine_apply_preset(void* handle, uint32_t preset_id, uint32_t immediate);
OSV_EXPORT void osv_engine_set_camera_angles(void* handle, float yaw_deg, float pitch_deg, float roll_deg);
OSV_EXPORT void osv_engine_set_hfov(void* handle, float hfov_deg);
OSV_EXPORT void osv_engine_set_eye_offset(void* handle, float d);
OSV_EXPORT void osv_engine_set_projection(void* handle, uint32_t mode);

OSV_EXPORT void osv_engine_set_stab_mode(void* handle, uint32_t mode);
OSV_EXPORT void osv_engine_set_calibration_slot(void* handle, uint32_t slot);
OSV_EXPORT void osv_engine_set_lens_protector(void* handle, int32_t mode);
OSV_EXPORT void osv_engine_set_color_input(void* handle, int32_t mode);
OSV_EXPORT void osv_engine_set_color_output(void* handle, uint32_t mode);
OSV_EXPORT void osv_engine_set_exposure_ev(void* handle, float ev);
OSV_EXPORT void osv_engine_set_saturation(void* handle, float sat);
OSV_EXPORT void osv_engine_set_seam_feather(void* handle, float deg);
OSV_EXPORT void osv_engine_set_seam_bias(void* handle, float deg);
OSV_EXPORT void osv_engine_set_debug_flags(void* handle, uint32_t seam_overlay, uint32_t grid_overlay);

// Per-frame render uniform update (returns pointer to 100 float32 / 400 bytes in WASM memory)
OSV_EXPORT const float* osv_engine_update_uniforms(void* handle, float dt_sec, double video_time_us,
                                                   uint32_t vp_w, uint32_t vp_h);
OSV_EXPORT uint32_t osv_engine_get_camera_info(void* handle, OsvCameraInfo* out);

// Seek notification & 360° Focus-of-Expansion (Follow Travel) tracking
OSV_EXPORT void osv_engine_on_seek(void* handle, double target_us);
OSV_EXPORT const float* osv_engine_get_foe_uniforms(void* handle, double video_time_us,
                                                    uint32_t strip_w, uint32_t strip_h);
OSV_EXPORT uint32_t osv_engine_ingest_foe_strip(void* handle, double pts_us,
                                                const uint8_t* luma_ptr, uint32_t w, uint32_t h);
OSV_EXPORT uint32_t osv_engine_get_travel_info(void* handle, float* out_heading_deg,
                                               float* out_confidence, float* out_flow_amp);
