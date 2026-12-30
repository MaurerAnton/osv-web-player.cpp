// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Thin C ABI export layer bridging osv::PlayerEngine to WebAssembly / native hosts.

#include "osv/wasm_abi.hpp"
#include "osv/player_engine.hpp"

namespace {

osv::PlayerEngine* as_engine(void* h) noexcept {
    return static_cast<osv::PlayerEngine*>(h);
}

const osv::TrackInfo* resolve_track(const osv::PlayerEngine* eng, uint32_t slot) noexcept {
    if (!eng) return nullptr;
    const auto& d = eng->demuxer();
    switch (slot) {
        case 0: return d.track(d.video0_track_idx());
        case 1: return d.track(d.video1_track_idx());
        case 2: return d.track(d.audio_track_idx());
        case 3: return d.track(d.djmd_track_idx());
        default: return nullptr;
    }
}

} // namespace

OSV_EXPORT uint32_t osv_abi_version(void) {
    return 0x00010000u; // v1.0.0
}

OSV_EXPORT void* osv_wasm_alloc(uint32_t size) {
    return osv::mem_alloc(size);
}

OSV_EXPORT void osv_wasm_free(void* ptr) {
    osv::mem_free(ptr);
}

OSV_EXPORT void* osv_engine_create(double total_file_size) {
    void* mem = osv::mem_alloc(sizeof(osv::PlayerEngine));
    if (!mem) return nullptr;
    auto* eng = new (mem) osv::PlayerEngine();
    eng->reset(total_file_size > 0.0 ? static_cast<uint64_t>(total_file_size) : 0ull);
    return eng;
}

OSV_EXPORT void osv_engine_destroy(void* handle) {
    auto* eng = as_engine(handle);
    if (!eng) return;
    eng->~PlayerEngine();
    osv::mem_free(eng);
}

OSV_EXPORT uint32_t osv_engine_phase(void* handle) {
    auto* eng = as_engine(handle);
    return eng ? static_cast<uint32_t>(eng->phase()) : static_cast<uint32_t>(osv::DemuxPhase::Error);
}

OSV_EXPORT const char* osv_engine_error(void* handle) {
    auto* eng = as_engine(handle);
    return eng ? eng->error_message() : "Invalid engine handle";
}

OSV_EXPORT uint32_t osv_engine_next_init_request(void* handle, double* out_offset, double* out_length) {
    auto* eng = as_engine(handle);
    if (!eng || !out_offset || !out_length) return 0;
    osv::ByteRange r{};
    if (!eng->next_init_request(r)) return 0;
    *out_offset = static_cast<double>(r.offset);
    *out_length = static_cast<double>(r.length);
    return 1;
}

OSV_EXPORT uint32_t osv_engine_feed_init_chunk(void* handle, double file_offset,
                                               const uint8_t* data, uint32_t len) {
    auto* eng = as_engine(handle);
    if (!eng || !data || len == 0) return 0;
    return eng->feed_init_chunk(static_cast<uint64_t>(file_offset), osv::ByteSpan{data, len}) ? 1u : 0u;
}

OSV_EXPORT uint32_t osv_engine_load_full_buffer(void* handle, const uint8_t* data, uint32_t len) {
    auto* eng = as_engine(handle);
    if (!eng || !data || len == 0) return 0;
    return eng->load_full_buffer(osv::ByteSpan{data, len}) ? 1u : 0u;
}

OSV_EXPORT uint32_t osv_engine_get_clip_info(void* handle, OsvClipInfo* out) {
    auto* eng = as_engine(handle);
    if (!eng || !out || !eng->is_ready()) return 0;
    const auto& s          = eng->summary();
    out->video_width         = s.video_width;
    out->video_height        = s.video_height;
    out->bit_depth           = s.bit_depth;
    out->total_video_samples = s.total_video_samples;
    out->total_audio_samples = s.total_audio_samples;
    out->total_djmd_samples  = s.total_djmd_samples;
    out->audio_channels      = s.audio_channels;
    out->audio_sample_rate   = s.audio_sample_rate;
    out->dropped_frames      = s.dropped_frames;
    out->layout              = static_cast<uint32_t>(s.layout);
    out->schema              = static_cast<uint32_t>(s.schema);
    out->color_mode          = static_cast<int32_t>(s.color_mode);
    out->extri_lens_mode     = static_cast<int32_t>(s.extri_lens_mode);
    out->calibration_slot    = s.calibration_slot;
    out->has_calibration     = s.has_calibration ? 1u : 0u;
    out->has_camd            = s.has_camd ? 1u : 0u;
    out->duration_us         = static_cast<double>(s.duration_us);
    out->nominal_fps         = s.nominal_fps;
    return 1;
}

OSV_EXPORT const char* osv_engine_get_string(void* handle, uint32_t string_id) {
    auto* eng = as_engine(handle);
    if (!eng) return "";
    const auto& s = eng->summary();
    switch (string_id) {
        case 0: return s.product_name.c_str();
        case 1: return s.firmware_version.c_str();
        case 2: return s.proto_file_name.c_str();
        case 3: return s.video0_codec.c_str();
        case 4: return s.video1_codec.c_str();
        case 5: return s.audio_codec.c_str();
        default: return "";
    }
}

OSV_EXPORT const uint8_t* osv_engine_get_codec_config_ptr(void* handle, uint32_t track_slot) {
    const osv::TrackInfo* tr = resolve_track(as_engine(handle), track_slot);
    return (tr && !tr->codec_config.empty()) ? tr->codec_config.data() : nullptr;
}

OSV_EXPORT uint32_t osv_engine_get_codec_config_len(void* handle, uint32_t track_slot) {
    const osv::TrackInfo* tr = resolve_track(as_engine(handle), track_slot);
    return tr ? static_cast<uint32_t>(tr->codec_config.size()) : 0u;
}

OSV_EXPORT uint32_t osv_engine_sample_count(void* handle, uint32_t track_slot) {
    const osv::TrackInfo* tr = resolve_track(as_engine(handle), track_slot);
    return tr ? static_cast<uint32_t>(tr->samples.size()) : 0u;
}

OSV_EXPORT uint32_t osv_engine_get_sample(void* handle, uint32_t track_slot,
                                          uint32_t index, OsvSampleDesc* out) {
    const osv::TrackInfo* tr = resolve_track(as_engine(handle), track_slot);
    if (!tr || !out || index >= tr->samples.size()) return 0;
    const auto& se = tr->samples[index];
    out->offset    = static_cast<double>(se.offset);
    out->size      = se.size;
    out->is_sync   = se.is_sync ? 1u : 0u;
    out->pts_us    = static_cast<double>(tr->sample_pts_us(index));
    out->dur_us    = static_cast<double>(tr->sample_dur_us(index));
    return 1;
}

OSV_EXPORT uint32_t osv_engine_find_sample_at_us(void* handle, uint32_t track_slot, double pts_us) {
    const osv::TrackInfo* tr = resolve_track(as_engine(handle), track_slot);
    if (!tr) return 0;
    return tr->find_sample_at_us(pts_us > 0.0 ? static_cast<uint64_t>(pts_us) : 0ull);
}

OSV_EXPORT uint32_t osv_engine_find_sync_before(void* handle, uint32_t track_slot, uint32_t target_idx) {
    const osv::TrackInfo* tr = resolve_track(as_engine(handle), track_slot);
    if (!tr) return 0;
    return tr->find_sync_before(target_idx);
}

OSV_EXPORT uint32_t osv_engine_is_hevc_irap(void* handle, uint32_t track_slot,
                                            const uint8_t* sample_ptr, uint32_t sample_len) {
    const osv::TrackInfo* tr = resolve_track(as_engine(handle), track_slot);
    if (!tr || !sample_ptr || sample_len == 0) return 0;
    return osv::OsvDemuxer::is_hevc_irap_sample(osv::ByteSpan{sample_ptr, sample_len}, tr->nal_len_size) ? 1u : 0u;
}

OSV_EXPORT uint32_t osv_engine_plan_gop_range(void* handle, uint32_t start_video_sample,
                                              uint32_t count, OsvRangePlan* out_plan) {
    auto* eng = as_engine(handle);
    if (!eng || !out_plan) return 0;
    osv::ByteRange r{};
    uint32_t a0 = 0, ac = 0;
    if (!eng->demuxer().plan_gop_range(start_video_sample, count, r, &a0, &ac)) return 0;
    out_plan->offset      = static_cast<double>(r.offset);
    out_plan->length      = static_cast<double>(r.length);
    out_plan->audio_start = a0;
    out_plan->audio_count = ac;
    return 1;
}

OSV_EXPORT uint32_t osv_engine_ingest_djmd(void* handle, uint32_t sample_idx,
                                           const uint8_t* data, uint32_t len) {
    auto* eng = as_engine(handle);
    if (!eng || !data || len == 0) return 0;
    return eng->ingest_djmd_sample(sample_idx, osv::ByteSpan{data, len}) ? 1u : 0u;
}

OSV_EXPORT const uint8_t* osv_engine_build_fmp4_init(void* handle, uint32_t track_slot, uint32_t* out_len) {
    auto* eng = as_engine(handle);
    if (!eng || !out_len) return nullptr;
    auto span = eng->generate_fmp4_init(static_cast<int32_t>(track_slot));
    *out_len  = static_cast<uint32_t>(span.size());
    return span.data();
}

OSV_EXPORT const uint8_t* osv_engine_build_fmp4_media(void* handle, uint32_t track_slot, uint32_t seq_num,
                                                      uint32_t start_sample, uint32_t count,
                                                      double src_file_offset, const uint8_t* src_ptr,
                                                      uint32_t src_len, uint32_t* out_len) {
    auto* eng = as_engine(handle);
    if (!eng || !out_len || !src_ptr) return nullptr;
    auto span = eng->generate_fmp4_media(static_cast<int32_t>(track_slot), seq_num, start_sample, count,
                                         static_cast<uint64_t>(src_file_offset),
                                         osv::ByteSpan{src_ptr, src_len});
    *out_len  = static_cast<uint32_t>(span.size());
    return span.data();
}

OSV_EXPORT void osv_engine_pointer_drag(void* handle, float dx, float dy, float vp_w, float vp_h) {
    if (auto* eng = as_engine(handle)) eng->camera().on_pointer_drag(dx, dy, vp_w, vp_h);
}

OSV_EXPORT void osv_engine_pointer_up(void* handle) {
    if (auto* eng = as_engine(handle)) eng->camera().on_pointer_up();
}

OSV_EXPORT void osv_engine_zoom_delta(void* handle, float delta_deg) {
    if (auto* eng = as_engine(handle)) eng->camera().on_zoom_delta(delta_deg);
}

OSV_EXPORT void osv_engine_key_velocity(void* handle, float yaw_s, float pitch_s, float roll_s, float fov_s) {
    if (auto* eng = as_engine(handle)) eng->camera().set_key_velocity(yaw_s, pitch_s, roll_s, fov_s);
}

OSV_EXPORT void osv_engine_apply_preset(void* handle, uint32_t preset_id, uint32_t immediate) {
    if (auto* eng = as_engine(handle)) {
        eng->camera().apply_preset(static_cast<osv::ViewPreset>(preset_id), immediate != 0);
    }
}

OSV_EXPORT void osv_engine_set_camera_angles(void* handle, float yaw_deg, float pitch_deg, float roll_deg) {
    if (auto* eng = as_engine(handle)) eng->camera().set_yaw_pitch_roll(yaw_deg, pitch_deg, roll_deg);
}

OSV_EXPORT void osv_engine_set_hfov(void* handle, float hfov_deg) {
    if (auto* eng = as_engine(handle)) eng->camera().set_hfov(hfov_deg);
}

OSV_EXPORT void osv_engine_set_eye_offset(void* handle, float d) {
    if (auto* eng = as_engine(handle)) eng->camera().set_eye_offset(d);
}

OSV_EXPORT void osv_engine_set_projection(void* handle, uint32_t mode) {
    if (auto* eng = as_engine(handle)) eng->camera().set_projection(static_cast<osv::ProjectionMode>(mode));
}

OSV_EXPORT void osv_engine_set_stab_mode(void* handle, uint32_t mode) {
    if (auto* eng = as_engine(handle)) eng->set_stabilization_mode(static_cast<osv::StabMode>(mode));
}

OSV_EXPORT void osv_engine_set_calibration_slot(void* handle, uint32_t slot) {
    if (auto* eng = as_engine(handle)) eng->set_calibration_slot(static_cast<osv::CalibrationSlot>(slot));
}

OSV_EXPORT void osv_engine_set_lens_protector(void* handle, int32_t mode) {
    if (auto* eng = as_engine(handle)) eng->set_lens_protector_override(mode);
}

OSV_EXPORT void osv_engine_set_color_input(void* handle, int32_t mode) {
    if (auto* eng = as_engine(handle)) eng->set_color_input_override(mode);
}

OSV_EXPORT void osv_engine_set_color_output(void* handle, uint32_t mode) {
    if (auto* eng = as_engine(handle)) eng->set_color_output_mode(static_cast<osv::ColorOutputMode>(mode));
}

OSV_EXPORT void osv_engine_set_exposure_ev(void* handle, float ev) {
    if (auto* eng = as_engine(handle)) eng->set_exposure_ev(ev);
}

OSV_EXPORT void osv_engine_set_saturation(void* handle, float sat) {
    if (auto* eng = as_engine(handle)) eng->set_saturation(sat);
}

OSV_EXPORT void osv_engine_set_seam_feather(void* handle, float deg) {
    if (auto* eng = as_engine(handle)) eng->set_seam_feather_deg(deg);
}

OSV_EXPORT void osv_engine_set_seam_bias(void* handle, float deg) {
    if (auto* eng = as_engine(handle)) eng->set_seam_bias_deg(deg);
}

OSV_EXPORT void osv_engine_set_debug_flags(void* handle, uint32_t seam_overlay, uint32_t grid_overlay) {
    if (auto* eng = as_engine(handle)) eng->set_debug_flags(seam_overlay != 0, grid_overlay != 0);
}

OSV_EXPORT const float* osv_engine_update_uniforms(void* handle, float dt_sec, double video_time_us,
                                                   uint32_t vp_w, uint32_t vp_h) {
    auto* eng = as_engine(handle);
    if (!eng) return nullptr;
    uint64_t t_us = video_time_us > 0.0 ? static_cast<uint64_t>(video_time_us) : 0ull;
    return eng->update_render_uniforms(dt_sec, t_us, vp_w, vp_h).f;
}

OSV_EXPORT uint32_t osv_engine_get_camera_info(void* handle, OsvCameraInfo* out) {
    auto* eng = as_engine(handle);
    if (!eng || !out) return 0;
    const auto& cs   = eng->camera().state();
    out->yaw_deg     = static_cast<float>(cs.yaw_deg);
    out->pitch_deg   = static_cast<float>(cs.pitch_deg);
    out->roll_deg    = static_cast<float>(cs.roll_deg);
    out->hfov_deg    = static_cast<float>(cs.hfov_deg);
    out->eye_offset  = static_cast<float>(cs.eye_offset);
    out->projection  = static_cast<uint32_t>(cs.projection);
    out->imu_samples = static_cast<uint32_t>(eng->stabilizer().sample_count());
    out->iso         = eng->latest_frame_meta().iso;
    out->wb_kelvin   = eng->latest_frame_meta().white_balance_k;
    return 1;
}

OSV_EXPORT void osv_engine_on_seek(void* handle, double target_us) {
    if (auto* eng = as_engine(handle)) {
        eng->on_seek(target_us > 0.0 ? static_cast<uint64_t>(target_us) : 0ull);
    }
}

OSV_EXPORT const float* osv_engine_get_foe_uniforms(void* handle, double video_time_us,
                                                    uint32_t strip_w, uint32_t strip_h) {
    auto* eng = as_engine(handle);
    if (!eng) return nullptr;
    uint64_t t_us = video_time_us > 0.0 ? static_cast<uint64_t>(video_time_us) : 0ull;
    return eng->pack_foe_uniforms(t_us, strip_w, strip_h).f;
}

OSV_EXPORT uint32_t osv_engine_ingest_foe_strip(void* handle, double pts_us,
                                                const uint8_t* luma_ptr, uint32_t w, uint32_t h) {
    auto* eng = as_engine(handle);
    if (!eng || !luma_ptr) return 0;
    uint64_t t_us = pts_us > 0.0 ? static_cast<uint64_t>(pts_us) : 0ull;
    return eng->ingest_foe_strip(t_us, luma_ptr, w, h) ? 1u : 0u;
}

OSV_EXPORT uint32_t osv_engine_get_travel_info(void* handle, float* out_heading_deg,
                                               float* out_confidence, float* out_flow_amp) {
    auto* eng = as_engine(handle);
    if (!eng) return 0;
    const auto& s = eng->stabilizer();
    if (out_heading_deg) *out_heading_deg = static_cast<float>(s.travel_heading_deg());
    if (out_confidence)  *out_confidence  = s.travel_confidence();
    if (out_flow_amp)    *out_flow_amp    = s.travel_flow_amp();
    return s.has_travel_lock() ? 1u : 0u;
}
