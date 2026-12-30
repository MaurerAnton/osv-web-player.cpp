// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// DJI 'djmd' / 'camd' Protocol Buffer decoder with multi-camera schema detection.

#include "osv/djmd.hpp"

namespace osv {

namespace {

// Field-number schema table per DJI 360 camera family
struct SchemaMap {
    CameraSchema id;
    uint32_t clip_digital_focal;
    uint32_t clip_eis;
    uint32_t clip_imu_rate;
    uint32_t clip_sensor_fps;
    uint32_t clip_sensor_res;
    uint32_t stream_color_mode;
    uint32_t stream_camera_meta; // Avata 360 nests color_mode inside field 2.4
    uint32_t stream_video_meta;
    uint32_t stream_dewarp;
    uint32_t stream_extri_lens;
    uint32_t frame_cam_att;
    uint32_t frame_cam_acc;
};

constexpr SchemaMap kSchemaOsmo360 = {
    CameraSchema::Osmo360,
    8,  // digital_focal_length
    9,  // eis_status
    10, // imu_sampling_rate
    11, // sensor_fps
    14, // sensor_res
    4,  // color_mode
    0,  // unused
    3,  // video_stream_meta
    6,  // pano_dewarp_params
    7,  // extri_lens_mode
    9,  // camera_attitude
    10, // camera_acc
};

constexpr SchemaMap kSchemaOsmo360II = {
    CameraSchema::Osmo360II,
    6,  // digital_focal_length (verified on real dvtm_OQ102.proto)
    7,  // eis_status
    8,  // imu_sampling_rate
    9,  // sensor_fps
    12, // sensor_res
    0,  // color_mode nested inside stream_camera_meta.4
    2,  // camera_stream_meta
    3,  // video_stream_meta
    5,  // pano_dewarp_params
    6,  // extri_lens_mode
    22, // camera_attitude
    23, // camera_acc
};

constexpr SchemaMap kSchemaAvata360 = {
    CameraSchema::Avata360,
    6,  // digital_focal_length
    7,  // eis_status
    8,  // imu_sampling_rate
    9,  // sensor_fps
    12, // sensor_res
    0,  // nested inside stream_camera_meta.4
    2,  // camera_stream_meta
    3,  // video_stream_meta
    5,  // pano_dewarp_params
    6,  // extri_lens_mode
    22, // camera_attitude
    23, // camera_acc
};

const SchemaMap& map_for(CameraSchema s) noexcept {
    if (s == CameraSchema::Osmo360II) return kSchemaOsmo360II;
    if (s == CameraSchema::Avata360) return kSchemaAvata360;
    return kSchemaOsmo360;
}

bool decode_quat_msg(ByteSpan span, Quat& q) noexcept {
    pb::Reader r(span);
    pb::Field f;
    bool any = false;
    Quat tmp{0.0, 0.0, 0.0, 0.0};
    while (r.read_next(f)) {
        if (f.wire_type != pb::WireType::Fixed32) continue;
        switch (f.field_number) {
            case 1: tmp.w = f.as_float(); any = true; break;
            case 2: tmp.x = f.as_float(); any = true; break;
            case 3: tmp.y = f.as_float(); any = true; break;
            case 4: tmp.z = f.as_float(); any = true; break;
            default: break;
        }
    }
    if (any && tmp.is_valid()) {
        q = tmp;
        return true;
    }
    return false;
}

bool decode_scalar_float_msg(ByteSpan span, float& out) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.field_number == 1 && f.wire_type == pb::WireType::Fixed32) {
            out = f.as_float();
            return true;
        }
    }
    return false;
}

bool decode_scalar_u32_msg(ByteSpan span, uint32_t& out) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.field_number == 1 && f.wire_type == pb::WireType::Varint) {
            out = static_cast<uint32_t>(f.varint);
            return true;
        }
    }
    return false;
}

bool decode_scalar_i32_msg(ByteSpan span, int32_t& out) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.field_number == 1 && f.wire_type == pb::WireType::Varint) {
            out = f.as_i32();
            return true;
        }
    }
    return false;
}

bool decode_dewarp_params(ByteSpan span, DewarpParams& d) noexcept {
    d = DewarpParams{};
    pb::Reader r(span);
    pb::Field f;
    float q_packed[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    size_t q_packed_n = 0;
    size_t p_n        = 0;
    size_t occ_xn     = 0;
    size_t occ_yn     = 0;

    while (r.read_next(f)) {
        switch (f.field_number) {
            case 1: if (f.wire_type == pb::WireType::Fixed32) d.fx = f.as_float(); break;
            case 2: if (f.wire_type == pb::WireType::Fixed32) d.fy = f.as_float(); break;
            case 3: if (f.wire_type == pb::WireType::Fixed32) d.cx = f.as_float(); break;
            case 4: if (f.wire_type == pb::WireType::Fixed32) d.cy = f.as_float(); break;
            case 5: if (f.wire_type == pb::WireType::Fixed32) d.k[0] = f.as_float(); break;
            case 6: if (f.wire_type == pb::WireType::Fixed32) d.k[1] = f.as_float(); break;
            case 7: if (f.wire_type == pb::WireType::Fixed32) d.k[2] = f.as_float(); break;
            case 8: if (f.wire_type == pb::WireType::Fixed32) d.k[3] = f.as_float(); break;
            case 9: if (f.wire_type == pb::WireType::Fixed32) d.xi = f.as_float(); break;
            case 10: if (f.wire_type == pb::WireType::Fixed32) d.width = f.as_float(); break;
            case 11: if (f.wire_type == pb::WireType::Fixed32) d.height = f.as_float(); break;
            case 12:
                if (f.wire_type == pb::WireType::Fixed32) {
                    d.yaw_deg = f.as_float();
                    d.has_euler = true;
                }
                break;
            case 13:
                if (f.wire_type == pb::WireType::Fixed32) {
                    d.pitch_deg = f.as_float();
                    d.has_euler = true;
                }
                break;
            case 14:
                if (f.wire_type == pb::WireType::Fixed32) {
                    d.roll_deg = f.as_float();
                    d.has_euler = true;
                }
                break;
            case 15: if (f.wire_type == pb::WireType::Fixed32) d.k[4] = f.as_float(); break;
            case 20:
            case 27:
                if (f.wire_type == pb::WireType::Bytes) {
                    p_n = pb::Reader::decode_packed_floats(f.bytes, d.p, 2);
                } else if (f.wire_type == pb::WireType::Fixed32 && p_n < 2) {
                    d.p[p_n++] = f.as_float();
                }
                break;
            case 21:
                if (f.wire_type == pb::WireType::Bytes) {
                    q_packed_n = pb::Reader::decode_packed_floats(f.bytes, q_packed, 4);
                } else if (f.wire_type == pb::WireType::Fixed32 && q_packed_n < 4) {
                    q_packed[q_packed_n++] = f.as_float();
                }
                break;
            case 22:
                if (f.wire_type == pb::WireType::Bytes) {
                    occ_xn = pb::Reader::decode_packed_floats(f.bytes, d.occ_x, DewarpParams::kMaxOcclusionPts);
                } else if (f.wire_type == pb::WireType::Fixed32 && occ_xn < DewarpParams::kMaxOcclusionPts) {
                    d.occ_x[occ_xn++] = f.as_float();
                }
                break;
            case 23:
                if (f.wire_type == pb::WireType::Bytes) {
                    occ_yn = pb::Reader::decode_packed_floats(f.bytes, d.occ_y, DewarpParams::kMaxOcclusionPts);
                } else if (f.wire_type == pb::WireType::Fixed32 && occ_yn < DewarpParams::kMaxOcclusionPts) {
                    d.occ_y[occ_yn++] = f.as_float();
                }
                break;
            case 24: if (f.wire_type == pb::WireType::Fixed32) d.lens_model = f.as_float(); break;
            case 25: if (f.wire_type == pb::WireType::Fixed32) d.temperature = f.as_float(); break;
            case 28:
                if (f.wire_type == pb::WireType::Bytes) {
                    if (decode_quat_msg(f.bytes, d.cam_extri_q)) {
                        d.has_quat = true;
                    }
                }
                break;
            default: break;
        }
    }

    if (!d.has_quat && q_packed_n == 4) {
        Quat q{q_packed[0], q_packed[1], q_packed[2], q_packed[3]};
        if (q.is_valid()) {
            d.cam_extri_q = q;
            d.has_quat    = true;
        }
    }

    d.occ_count = math::min_val(occ_xn, occ_yn);
    d.valid     = math::isfinite_f32(d.fx) && math::isfinite_f32(d.fy) &&
                  d.fx > 100.0f && d.fy > 100.0f && d.width >= 256.0f && d.height >= 256.0f;
    return d.valid;
}

bool decode_pano_dewarp(ByteSpan span, PanoDewarpParams& out) noexcept {
    out = PanoDewarpParams{};
    pb::Reader r(span);
    pb::Field f;
    bool any_valid = false;
    while (r.read_next(f)) {
        if (f.wire_type == pb::WireType::Bytes &&
            f.field_number >= 1 && f.field_number <= PanoDewarpParams::kNumSlots) {
            if (decode_dewarp_params(f.bytes, out.slots[f.field_number - 1])) {
                any_valid = true;
            }
        }
    }
    return any_valid;
}

void decode_clip_header(ByteSpan span, ClipMeta& c) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        switch (f.field_number) {
            case 1:
                if (f.wire_type == pb::WireType::Bytes)
                    c.proto_file_name.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                break;
            case 2:
                if (f.wire_type == pb::WireType::Bytes)
                    c.library_version.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                break;
            case 3:
                if (f.wire_type == pb::WireType::Bytes)
                    c.product_version.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                break;
            case 5:
                if (f.wire_type == pb::WireType::Bytes)
                    c.serial_number.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                break;
            case 6:
                if (f.wire_type == pb::WireType::Bytes)
                    c.firmware_version.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                break;
            case 9:
                if (f.wire_type == pb::WireType::Varint)
                    c.clip_timestamp_us = f.varint;
                break;
            case 10:
                if (f.wire_type == pb::WireType::Bytes)
                    c.product_name.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                break;
            default: break;
        }
    }
}

void decode_clip_meta(ByteSpan span, const SchemaMap& sm, ClipMeta& c) noexcept {
    c = ClipMeta{};
    c.present = true;
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.field_number == 1 && f.wire_type == pb::WireType::Bytes) {
            decode_clip_header(f.bytes, c);
        } else if (f.field_number == 2 && f.wire_type == pb::WireType::Bytes) {
            pb::Reader sr(f.bytes);
            pb::Field sf;
            while (sr.read_next(sf)) {
                if (sf.field_number == 1 && sf.wire_type == pb::WireType::Varint)
                    c.video_stream_num = static_cast<uint32_t>(sf.varint);
                else if (sf.field_number == 2 && sf.wire_type == pb::WireType::Varint)
                    c.audio_stream_num = static_cast<uint32_t>(sf.varint);
            }
        } else if (f.field_number == sm.clip_digital_focal && f.wire_type == pb::WireType::Bytes) {
            decode_scalar_float_msg(f.bytes, c.digital_focal_length);
        } else if (f.field_number == sm.clip_eis && f.wire_type == pb::WireType::Bytes) {
            decode_scalar_i32_msg(f.bytes, c.eis_status);
        } else if (f.field_number == sm.clip_imu_rate && f.wire_type == pb::WireType::Bytes) {
            decode_scalar_u32_msg(f.bytes, c.imu_sampling_rate);
        } else if (f.field_number == sm.clip_sensor_fps && f.wire_type == pb::WireType::Bytes) {
            decode_scalar_float_msg(f.bytes, c.sensor_fps);
        } else if (f.field_number == sm.clip_sensor_res && f.wire_type == pb::WireType::Bytes) {
            pb::Reader rr(f.bytes);
            pb::Field rf;
            while (rr.read_next(rf)) {
                if (rf.field_number == 1 && rf.wire_type == pb::WireType::Varint)
                    c.sensor_width = static_cast<uint32_t>(rf.varint);
                else if (rf.field_number == 2 && rf.wire_type == pb::WireType::Varint)
                    c.sensor_height = static_cast<uint32_t>(rf.varint);
            }
        }
    }
}

void decode_video_stream_meta(ByteSpan span, StreamMeta& s) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        switch (f.field_number) {
            case 1: if (f.wire_type == pb::WireType::Varint) s.width = static_cast<uint32_t>(f.varint); break;
            case 2: if (f.wire_type == pb::WireType::Varint) s.height = static_cast<uint32_t>(f.varint); break;
            case 3: if (f.wire_type == pb::WireType::Fixed32) s.framerate = f.as_float(); break;
            case 5: if (f.wire_type == pb::WireType::Varint) s.bit_depth = static_cast<uint32_t>(f.varint); break;
            case 8: if (f.wire_type == pb::WireType::Varint) s.codec_type = static_cast<uint32_t>(f.varint); break;
            default: break;
        }
    }
}

void decode_stream_meta(ByteSpan span, const SchemaMap& sm, StreamMeta& s) noexcept {
    s = StreamMeta{};
    s.present = true;
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.wire_type != pb::WireType::Bytes) continue;
        if (f.field_number == sm.stream_video_meta) {
            decode_video_stream_meta(f.bytes, s);
        } else if (sm.stream_color_mode != 0 && f.field_number == sm.stream_color_mode) {
            int32_t cm = 0;
            if (decode_scalar_i32_msg(f.bytes, cm)) {
                s.color_mode     = static_cast<ColorMode>(cm);
                s.has_color_mode = true;
            }
        } else if (sm.stream_camera_meta != 0 && f.field_number == sm.stream_camera_meta) {
            pb::Reader cr(f.bytes);
            pb::Field cf;
            while (cr.read_next(cf)) {
                if (cf.field_number == 4 && cf.wire_type == pb::WireType::Bytes) {
                    int32_t cm = 0;
                    if (decode_scalar_i32_msg(cf.bytes, cm)) {
                        s.color_mode     = static_cast<ColorMode>(cm);
                        s.has_color_mode = true;
                    }
                }
            }
        } else if (f.field_number == sm.stream_dewarp) {
            s.has_dewarp = decode_pano_dewarp(f.bytes, s.dewarp);
        } else if (f.field_number == sm.stream_extri_lens) {
            int32_t mode = 0;
            if (decode_scalar_i32_msg(f.bytes, mode)) {
                s.extri_lens_mode = static_cast<ExtriLensMode>(mode);
            }
        }
    }

    // Structural fallback: if a newer camera firmware (e.g. Osmo 360 II revision)
    // moved PanoDewarpParams to another field number, scan every length-delimited
    // sub-message in StreamMeta to locate valid Kannala-Brandt calibration slots.
    if (!s.has_dewarp) {
        pb::Reader scan(span);
        pb::Field sf;
        while (scan.read_next(sf)) {
            if (sf.wire_type != pb::WireType::Bytes || sf.bytes.size() < 40) continue;
            PanoDewarpParams cand{};
            if (decode_pano_dewarp(sf.bytes, cand)) {
                s.dewarp     = cand;
                s.has_dewarp = true;
                break;
            }
        }
    }
}

void decode_device_attitude(ByteSpan span, AttitudeBatch& b) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        switch (f.field_number) {
            case 1: if (f.wire_type == pb::WireType::Varint) b.timestamp = static_cast<uint32_t>(f.varint); break;
            case 2: if (f.wire_type == pb::WireType::Varint) b.vsync = static_cast<uint32_t>(f.varint); break;
            case 3:
                if (f.wire_type == pb::WireType::Bytes && b.count < AttitudeBatch::kMaxSamples) {
                    Quat q;
                    if (decode_quat_msg(f.bytes, q)) {
                        b.samples[b.count++] = q;
                    }
                }
                break;
            case 4: if (f.wire_type == pb::WireType::Fixed32) b.offset = f.as_float(); break;
            default: break;
        }
    }
}

void decode_frame_camera(ByteSpan span, const SchemaMap& sm, FrameMeta& fm) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.wire_type != pb::WireType::Bytes) continue;
        if (f.field_number == 3) {
            decode_scalar_float_msg(f.bytes, fm.iso);
        } else if (f.field_number == 4) {
            pb::Reader er(f.bytes);
            pb::Field ef;
            uint64_t vals[2] = {0, 0};
            size_t cnt = 0;
            while (er.read_next(ef)) {
                if (ef.field_number == 1 && ef.wire_type == pb::WireType::Bytes) {
                    cnt = pb::Reader::decode_packed_varints(ef.bytes, vals, 2);
                } else if (ef.field_number == 1 && ef.wire_type == pb::WireType::Varint && cnt < 2) {
                    vals[cnt++] = ef.varint;
                }
            }
            if (cnt == 2) {
                fm.shutter_num = static_cast<int32_t>(vals[0]);
                fm.shutter_den = static_cast<int32_t>(vals[1]);
            }
        } else if (f.field_number == 6) {
            decode_scalar_u32_msg(f.bytes, fm.white_balance_k);
        } else if (f.field_number == sm.frame_cam_att) {
            if (decode_quat_msg(f.bytes, fm.camera_attitude)) {
                fm.has_attitude = true;
            }
        } else if (f.field_number == sm.frame_cam_acc) {
            pb::Reader ar(f.bytes);
            pb::Field af;
            bool any = false;
            while (ar.read_next(af)) {
                if (af.wire_type != pb::WireType::Fixed32) continue;
                if (af.field_number == 2) { fm.camera_acc.x = af.as_float(); any = true; }
                else if (af.field_number == 3) { fm.camera_acc.y = af.as_float(); any = true; }
                else if (af.field_number == 4) { fm.camera_acc.z = af.as_float(); any = true; }
            }
            fm.has_acc = any;
        } else if (f.field_number == 16) {
            decode_scalar_float_msg(f.bytes, fm.sensor_temp_c);
        }
    }
}

void decode_frame_imu(ByteSpan span, FrameMeta& fm) noexcept {
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.wire_type != pb::WireType::Bytes) continue;
        if (f.field_number == 2) {
            // ImuAttitudeAfterFusion { 1 current, 2 prev, 3 next }
            pb::Reader ir(f.bytes);
            pb::Field inf;
            while (ir.read_next(inf)) {
                if (inf.wire_type != pb::WireType::Bytes) continue;
                if (inf.field_number == 1) {
                    decode_device_attitude(inf.bytes, fm.imu_batch);
                } else if (inf.field_number == 2) {
                    decode_device_attitude(inf.bytes, fm.prev_imu_batch);
                }
            }
        } else if (f.field_number == 4 && fm.imu_batch.count == 0) {
            // Avata 360 single fused attitude batch fallback
            decode_device_attitude(f.bytes, fm.imu_batch);
        }
    }
}

void decode_frame_meta(ByteSpan span, const SchemaMap& sm, FrameMeta& fm) noexcept {
    fm = FrameMeta{};
    fm.present = true;
    pb::Reader r(span);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.wire_type != pb::WireType::Bytes) continue;
        if (f.field_number == 1) {
            pb::Reader hr(f.bytes);
            pb::Field hf;
            while (hr.read_next(hf)) {
                if (hf.wire_type != pb::WireType::Varint) continue;
                if (hf.field_number == 1) fm.frame_seq_num = hf.varint;
                else if (hf.field_number == 2) fm.frame_timestamp_us = hf.varint;
                else if (hf.field_number == 3) fm.stream_id = static_cast<uint32_t>(hf.varint);
            }
        } else if (f.field_number == 2) {
            decode_frame_camera(f.bytes, sm, fm);
        } else if (f.field_number == 3) {
            decode_frame_imu(f.bytes, fm);
        }
    }
}

CameraSchema classify_schema_name(const ClipMeta& c) noexcept {
    if (str_contains_ci(c.proto_file_name.c_str(), "avata360") ||
        str_contains_ci(c.product_name.c_str(), "avata 360")) {
        return CameraSchema::Avata360;
    }
    if (str_contains_ci(c.proto_file_name.c_str(), "oq102") ||
        str_contains_ci(c.product_name.c_str(), "osmo 360 ii") ||
        str_contains_ci(c.product_name.c_str(), "osmo 360 2")) {
        return CameraSchema::Osmo360II;
    }
    if (str_contains_ci(c.proto_file_name.c_str(), "oq101") ||
        str_contains_ci(c.product_name.c_str(), "osmo 360")) {
        return CameraSchema::Osmo360;
    }
    return CameraSchema::Unknown;
}

} // namespace

// ---------------------------------------------------------------------------
// DewarpParams & PanoDewarpParams helpers
// ---------------------------------------------------------------------------

Quat DewarpParams::resolved_extrinsic_q() const noexcept {
    if (has_quat && cam_extri_q.is_valid()) {
        return cam_extri_q.normalized();
    }
    if (has_euler) {
        // Matches DJI's Euler convention: qY(yaw) * qZ(roll) * qX(pitch)
        Quat qy = Quat::from_axis_angle({0.0, 1.0, 0.0}, yaw_deg * math::kDeg2Rad);
        Quat qz = Quat::from_axis_angle({0.0, 0.0, 1.0}, roll_deg * math::kDeg2Rad);
        Quat qx = Quat::from_axis_angle({1.0, 0.0, 0.0}, pitch_deg * math::kDeg2Rad);
        return (qy * qz * qx).normalized();
    }
    return Quat::identity();
}

bool PanoDewarpParams::has_pair(size_t odd_slot_1based) const noexcept {
    if (odd_slot_1based < 1 || odd_slot_1based + 1 > kNumSlots) return false;
    return slots[odd_slot_1based - 1].valid && slots[odd_slot_1based].valid;
}

bool PanoDewarpParams::select_pair(CalibrationSlot requested,
                                   DewarpParams& out_slave,
                                   DewarpParams& out_master,
                                   uint8_t* out_selected_slot) const noexcept {
    auto try_slot = [&](size_t s) -> bool {
        if (has_pair(s)) {
            out_slave  = slots[s - 1];
            out_master = slots[s];
            if (out_selected_slot) *out_selected_slot = static_cast<uint8_t>(s);
            return true;
        }
        return false;
    };

    if (requested != CalibrationSlot::Auto) {
        if (try_slot(static_cast<size_t>(requested))) return true;
    }

    // DJI priority fallback chain: native_refine (1/2) -> native_refine_far (3/4) ->
    // far_11 (17/18) -> native (11/12) -> any valid odd/even pair.
    static constexpr size_t kFallbackOrder[] = {1, 3, 17, 11, 13, 15, 19, 21, 23, 5, 7, 9};
    for (size_t s : kFallbackOrder) {
        if (try_slot(s)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Public decoders
// ---------------------------------------------------------------------------

bool decode_djmd_sample(ByteSpan payload, DjmdSample& out, CameraSchema schema_hint) noexcept {
    out = DjmdSample{};
    if (payload.empty()) return false;

    ByteSpan clip_span{};
    ByteSpan stream_span{};
    ByteSpan frame_span{};

    pb::Reader r(payload);
    pb::Field f;
    while (r.read_next(f)) {
        if (f.wire_type != pb::WireType::Bytes) continue;
        if (f.field_number == 1) clip_span = f.bytes;
        else if (f.field_number == 2) stream_span = f.bytes;
        else if (f.field_number == 3) frame_span = f.bytes;
    }

    if (clip_span.empty() && stream_span.empty() && frame_span.empty()) {
        return false;
    }

    CameraSchema schema = schema_hint;

    // First peek header inside ClipMeta to classify schema name
    if (!clip_span.empty()) {
        ClipMeta tmp_clip{};
        decode_clip_meta(clip_span, kSchemaOsmo360, tmp_clip);
        CameraSchema named = classify_schema_name(tmp_clip);
        if (named != CameraSchema::Unknown) schema = named;
    }
    if (schema == CameraSchema::Unknown) schema = CameraSchema::Osmo360;

    // Decode StreamMeta; if no calibration found under named schema, probe alternative layouts
    if (!stream_span.empty()) {
        decode_stream_meta(stream_span, map_for(schema), out.stream);
        if (!out.stream.has_dewarp) {
            CameraSchema alt = (schema == CameraSchema::Avata360)
                                   ? CameraSchema::Osmo360
                                   : CameraSchema::Avata360;
            StreamMeta alt_stream{};
            decode_stream_meta(stream_span, map_for(alt), alt_stream);
            if (alt_stream.has_dewarp) {
                schema                 = alt;
                out.stream             = alt_stream;
                out.detected_by_layout = true;
            }
        }
    }

    const SchemaMap& sm = map_for(schema);
    if (!clip_span.empty()) decode_clip_meta(clip_span, sm, out.clip);
    if (!frame_span.empty()) decode_frame_meta(frame_span, sm, out.frame);
    out.schema = schema;
    return true;
}

bool decode_camd_mdat(ByteSpan mdat_payload, ClipMeta& out_clip, StreamMeta& out_stream,
                      CameraSchema& out_schema) noexcept {
    // camd mdat holds a flat sequence of protobuf fields: 1 (ClipMeta), 2 (StreamMeta), 3 (FrameMeta)...
    // Parsing the leading prefix directly as a ProductMeta extracts sample 0's header & config.
    pb::Reader r(mdat_payload);
    pb::Field f;
    ByteSpan clip_span{};
    ByteSpan stream_span{};

    while (r.read_next(f)) {
        if (f.wire_type != pb::WireType::Bytes) continue;
        if (f.field_number == 1 && clip_span.empty()) {
            clip_span = f.bytes;
        } else if (f.field_number == 2 && stream_span.empty()) {
            stream_span = f.bytes;
        }
        if (!clip_span.empty() && !stream_span.empty()) break;
    }

    if (clip_span.empty() && stream_span.empty()) return false;

    // Re-wrap found spans via a tiny ProductMeta view by decoding each directly
    CameraSchema schema = CameraSchema::Osmo360;
    if (!clip_span.empty()) {
        ClipMeta tmp{};
        decode_clip_meta(clip_span, kSchemaOsmo360, tmp);
        CameraSchema named = classify_schema_name(tmp);
        if (named != CameraSchema::Unknown) schema = named;
    }

    if (!stream_span.empty()) {
        decode_stream_meta(stream_span, map_for(schema), out_stream);
        if (!out_stream.has_dewarp) {
            CameraSchema alt = (schema == CameraSchema::Avata360)
                                   ? CameraSchema::Osmo360
                                   : CameraSchema::Avata360;
            StreamMeta alt_s{};
            decode_stream_meta(stream_span, map_for(alt), alt_s);
            if (alt_s.has_dewarp) {
                schema     = alt;
                out_stream = alt_s;
            }
        }
    }

    if (!clip_span.empty()) {
        decode_clip_meta(clip_span, map_for(schema), out_clip);
    }
    out_schema = schema;
    return out_clip.present || out_stream.has_dewarp;
}

void nominal_osmo360_calibration(DewarpParams& out_slave, DewarpParams& out_master) noexcept {
    // Nominal 3840x3840 dual-fisheye Kannala-Brandt 5-term parameters for DJI Osmo 360 / Osmo 360 II
    // r(90 deg) ~= 1773 px in 3840 px sensor coordinates (fx ~= 1044, smooth monotonic to 100 deg).
    auto init_lens = [](DewarpParams& d, const Quat& q) {
        d             = DewarpParams{};
        d.valid       = true;
        d.fx          = 1044.0f;
        d.fy          = 1044.0f;
        d.cx          = 1920.0f;
        d.cy          = 1920.0f;
        d.k[0]        = 0.0485f;
        d.k[1]        = -0.0112f;
        d.k[2]        = 0.0021f;
        d.k[3]        = -0.00055f;
        d.k[4]        = 0.00008f;
        d.width       = 3840.0f;
        d.height      = 3840.0f;
        d.lens_model  = 8.0f;
        d.cam_extri_q = q.normalized();
        d.has_quat    = true;
    };

    // Body frame: +X right, +Y forward (master), +Z up.
    // Lens frame: +z optical axis, +x image right, +y image down.
    // Master (+Y optical axis, +X image right, -Z image down):
    //   R_master * (x, y, z)_body = (x, -z, y)_lens
    Mat3 r_master{{
         1.0,  0.0,  0.0,
         0.0,  0.0, -1.0,
         0.0,  1.0,  0.0,
    }};
    // Slave (-Y optical axis, -X image right, -Z image down):
    //   R_slave * (x, y, z)_body = (-x, -z, -y)_lens
    Mat3 r_slave{{
        -1.0,  0.0,  0.0,
         0.0,  0.0, -1.0,
         0.0, -1.0,  0.0,
    }};

    init_lens(out_slave, Quat::from_mat3(r_slave));
    init_lens(out_master, Quat::from_mat3(r_master));
}

// ---------------------------------------------------------------------------
// Protobuf encoder (for tests & synthetic .OSV generator)
// ---------------------------------------------------------------------------

namespace {

void write_quat_msg(uint32_t field, const Quat& q, pb::Writer& w) noexcept {
    pb::Writer qw;
    qw.write_float(1, static_cast<float>(q.w));
    qw.write_float(2, static_cast<float>(q.x));
    qw.write_float(3, static_cast<float>(q.y));
    qw.write_float(4, static_cast<float>(q.z));
    w.write_message(field, qw);
}

void write_dewarp_msg(uint32_t field, const DewarpParams& d, pb::Writer& w) noexcept {
    pb::Writer dw;
    dw.write_float(1, d.fx);
    dw.write_float(2, d.fy);
    dw.write_float(3, d.cx);
    dw.write_float(4, d.cy);
    dw.write_float(5, d.k[0]);
    dw.write_float(6, d.k[1]);
    dw.write_float(7, d.k[2]);
    dw.write_float(8, d.k[3]);
    dw.write_float(9, d.xi);
    dw.write_float(10, d.width);
    dw.write_float(11, d.height);
    if (d.has_euler) {
        dw.write_float(12, d.yaw_deg);
        dw.write_float(13, d.pitch_deg);
        dw.write_float(14, d.roll_deg);
    }
    dw.write_float(15, d.k[4]);
    dw.write_float(24, d.lens_model);
    if (d.has_quat) {
        write_quat_msg(28, d.cam_extri_q, dw);
    }
    w.write_message(field, dw);
}

} // namespace

void encode_djmd_sample(const DjmdSample& sample, pb::Writer& out) noexcept {
    out.clear();
    const SchemaMap& sm = map_for(sample.schema);

    if (sample.clip.present) {
        pb::Writer cw;
        pb::Writer hdr;
        if (!sample.clip.proto_file_name.empty()) hdr.write_string(1, sample.clip.proto_file_name.c_str());
        if (!sample.clip.library_version.empty()) hdr.write_string(2, sample.clip.library_version.c_str());
        if (!sample.clip.product_version.empty()) hdr.write_string(3, sample.clip.product_version.c_str());
        if (!sample.clip.serial_number.empty()) hdr.write_string(5, sample.clip.serial_number.c_str());
        if (!sample.clip.firmware_version.empty()) hdr.write_string(6, sample.clip.firmware_version.c_str());
        hdr.write_uint64(9, sample.clip.clip_timestamp_us);
        if (!sample.clip.product_name.empty()) hdr.write_string(10, sample.clip.product_name.c_str());
        cw.write_message(1, hdr);

        if (sample.clip.digital_focal_length > 0.0f) {
            pb::Writer df;
            df.write_float(1, sample.clip.digital_focal_length);
            cw.write_message(sm.clip_digital_focal, df);
        }
        if (sample.clip.imu_sampling_rate > 0) {
            pb::Writer ir;
            ir.write_uint64(1, sample.clip.imu_sampling_rate);
            cw.write_message(sm.clip_imu_rate, ir);
        }
        if (sample.clip.sensor_width > 0) {
            pb::Writer sr;
            sr.write_uint64(1, sample.clip.sensor_width);
            sr.write_uint64(2, sample.clip.sensor_height);
            cw.write_message(sm.clip_sensor_res, sr);
        }
        out.write_message(1, cw);
    }

    if (sample.stream.present) {
        pb::Writer sw;
        pb::Writer vm;
        vm.write_uint64(1, sample.stream.width);
        vm.write_uint64(2, sample.stream.height);
        vm.write_float(3, sample.stream.framerate);
        vm.write_uint64(4, 1);
        vm.write_uint64(5, sample.stream.bit_depth);
        vm.write_uint64(8, sample.stream.codec_type);
        sw.write_message(sm.stream_video_meta, vm);

        if (sample.stream.has_color_mode) {
            pb::Writer cm;
            cm.write_int32(1, static_cast<int32_t>(sample.stream.color_mode));
            if (sm.stream_color_mode != 0) {
                sw.write_message(sm.stream_color_mode, cm);
            } else if (sm.stream_camera_meta != 0) {
                pb::Writer csm;
                csm.write_message(4, cm);
                sw.write_message(sm.stream_camera_meta, csm);
            }
        }

        if (sample.stream.has_dewarp) {
            pb::Writer pw;
            for (size_t i = 0; i < PanoDewarpParams::kNumSlots; ++i) {
                if (sample.stream.dewarp.slots[i].valid) {
                    write_dewarp_msg(static_cast<uint32_t>(i + 1), sample.stream.dewarp.slots[i], pw);
                }
            }
            sw.write_message(sm.stream_dewarp, pw);
        }

        if (sample.stream.extri_lens_mode != ExtriLensMode::NativeRefine) {
            pb::Writer em;
            em.write_int32(1, static_cast<int32_t>(sample.stream.extri_lens_mode));
            sw.write_message(sm.stream_extri_lens, em);
        }
        out.write_message(2, sw);
    }

    if (sample.frame.present) {
        pb::Writer fw;
        pb::Writer fh;
        fh.write_uint64(1, sample.frame.frame_seq_num);
        fh.write_uint64(2, sample.frame.frame_timestamp_us);
        fh.write_uint64(3, sample.frame.stream_id);
        fw.write_message(1, fh);

        pb::Writer fc;
        if (sample.frame.iso > 0.0f) {
            pb::Writer iw;
            iw.write_float(1, sample.frame.iso);
            fc.write_message(3, iw);
        }
        if (sample.frame.white_balance_k > 0) {
            pb::Writer wb;
            wb.write_uint64(1, sample.frame.white_balance_k);
            fc.write_message(6, wb);
        }
        if (sample.frame.has_attitude) {
            write_quat_msg(sm.frame_cam_att, sample.frame.camera_attitude, fc);
        }
        fw.write_message(2, fc);

        if (sample.frame.imu_batch.count > 0) {
            pb::Writer fi;
            pb::Writer af;
            pb::Writer da;
            da.write_uint64(1, sample.frame.imu_batch.timestamp);
            da.write_uint64(2, sample.frame.imu_batch.vsync);
            for (size_t i = 0; i < sample.frame.imu_batch.count; ++i) {
                write_quat_msg(3, sample.frame.imu_batch.samples[i], da);
            }
            da.write_float(4, sample.frame.imu_batch.offset);
            af.write_message(1, da);
            fi.write_message(2, af);
            fw.write_message(3, fi);
        }
        out.write_message(3, fw);
    }
}

} // namespace osv
