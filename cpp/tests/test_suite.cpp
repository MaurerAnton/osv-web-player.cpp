// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Comprehensive native C++23 unit & integration test suite for osv-web-player.cpp.

#include "osv/camera.hpp"
#include "osv/color.hpp"
#include "osv/djmd.hpp"
#include "osv/fmp4.hpp"
#include "osv/geometry.hpp"
#include "osv/isobmff.hpp"
#include "osv/math.hpp"
#include "osv/player_engine.hpp"
#include "osv/protobuf.hpp"
#include "osv/stabilizer.hpp"
#include "osv/wasm_abi.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                            \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                       \
    do {                                                                             \
        double _va = static_cast<double>(a);                                         \
        double _vb = static_cast<double>(b);                                         \
        if (std::fabs(_va - _vb) > (tol)) {                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: |%.9f - %.9f| > %.9g\n",             \
                         __FILE__, __LINE__, _va, _vb, static_cast<double>(tol));    \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

void test_freestanding_math() {
    for (int i = -100; i <= 100; ++i) {
        double x = i * 0.17;
        EXPECT_NEAR(osv::math::sin(x), std::sin(x), 1e-9);
        EXPECT_NEAR(osv::math::cos(x), std::cos(x), 1e-9);
        EXPECT_NEAR(osv::math::atan(x), std::atan(x), 1e-9);
    }
    for (int i = -20; i <= 20; ++i) {
        double u = i * 0.049;
        EXPECT_NEAR(osv::math::asin(u), std::asin(u), 1e-9);
        EXPECT_NEAR(osv::math::acos(u), std::acos(u), 1e-9);
    }
    for (int i = -10; i <= 10; ++i) {
        double e = i * 0.73;
        EXPECT_NEAR(osv::math::exp2(e), std::exp2(e), 1e-8 * std::exp2(e) + 1e-10);
    }
    for (double v : {0.001, 0.18, 0.5, 1.0, 1.414, 2.718, 16.5, 1024.0}) {
        EXPECT_NEAR(osv::math::log2(v), std::log2(v), 1e-9);
        EXPECT_NEAR(osv::math::pow(v, 2.2), std::pow(v, 2.2), 1e-6 * std::pow(v, 2.2) + 1e-9);
    }
    std::printf("[PASS] test_freestanding_math\n");
}

void test_kannala_brandt_roundtrip() {
    osv::DewarpParams cal0{}, cal1{};
    osv::nominal_osmo360_calibration(cal0, cal1);
    auto m0 = osv::scale_lens_to_stream(cal0, 3840, 3840, 0.0f, false);
    auto m1 = osv::scale_lens_to_stream(cal1, 3840, 3840, 0.0f, false);

    // Check monotonicity & sub-1e-4 pixel round trip out to 97 degrees off-axis
    double prev_r = -1.0;
    for (int deg = 0; deg <= 97; deg += 5) {
        double th = deg * osv::math::kDeg2Rad;
        // Ray in body frame tilted from master axis (+Y) toward +X
        osv::Vec3 d_body{osv::math::sin(th), osv::math::cos(th), 0.0};
        osv::Vec2 px{};
        double out_th = 0.0;
        EXPECT_TRUE(osv::project_body_to_lens(m1, d_body, false, 1.8, px, out_th));
        EXPECT_NEAR(out_th, th, 1e-9);

        double r = osv::math::hypot(px.x - m1.cx, px.y - m1.cy);
        EXPECT_TRUE(r > prev_r);
        prev_r = r;

        // Round-trip unproject -> project must match < 1e-4 px!
        osv::Vec3 body_back{};
        double th_back = 0.0;
        EXPECT_TRUE(osv::unproject_lens_to_body(m1, px, body_back, th_back));
        EXPECT_NEAR(th_back, th, 1e-7);
        EXPECT_NEAR(body_back.x, d_body.x, 1e-7);
        EXPECT_NEAR(body_back.y, d_body.y, 1e-7);
        EXPECT_NEAR(body_back.z, d_body.z, 1e-7);
    }

    // Check slave lens (-Y) optical center maps to (cx, cy)
    osv::Vec2 p_slave{};
    double th_s = 0.0;
    EXPECT_TRUE(osv::project_body_to_lens(m0, {0.0, -1.0, 0.0}, false, 1.8, p_slave, th_s));
    EXPECT_NEAR(th_s, 0.0, 1e-9);
    EXPECT_NEAR(p_slave.x, 1920.0, 1e-5);
    EXPECT_NEAR(p_slave.y, 1920.0, 1e-5);

    // Check 6K digital_focal_length central crop scaling
    auto m6k = osv::scale_lens_to_stream(cal1, 3000, 3000, 829.3612f, false);
    EXPECT_NEAR(m6k.fx, 829.3612, 1e-3);
    EXPECT_NEAR(m6k.cx, 1500.0, 1e-3);

    // Check real Osmo 360 II (OQ102) master-camera-frame extrinsics (master = I, slave = 180 deg Y)
    osv::DewarpParams oq102_m = cal1;
    oq102_m.cam_extri_q = osv::Quat::identity();
    oq102_m.has_quat    = true;
    auto m_oq102        = osv::scale_lens_to_stream(oq102_m, 3840, 3840, 0.0f, false);
    // Master optical axis (+z_lens) must map to body -Y, and world +Z up must map to -y_lens (top of image)
    osv::Vec3 dl_fwd = m_oq102.r_lens * osv::Vec3{0.0, -1.0, 0.0};
    osv::Vec3 dl_up  = m_oq102.r_lens * osv::Vec3{0.0, 0.0, 1.0};
    EXPECT_NEAR(dl_fwd.z, 1.0, 1e-6);
    EXPECT_NEAR(dl_up.y, -1.0, 1e-6);

    std::printf("[PASS] test_kannala_brandt_roundtrip\n");
}

void test_eye_offset_projection() {
    const double W = 1920.0, H = 1080.0;
    for (double d : {0.0, 0.15, 0.4, 0.75, 1.0}) {
        double hfov = (d < 0.5) ? 110.0 : 220.0;
        double f    = osv::eye_offset_focal_px(W, hfov, d);
        // Right viewport edge (W, H/2) must correspond to exactly hfov/2 off-axis!
        osv::Vec3 edge_ray{};
        EXPECT_TRUE(osv::eye_offset_pixel_to_ray(W, H * 0.5, W, H, f, d, edge_ray));
        double edge_deg = osv::math::acos(edge_ray.y) * osv::math::kRad2Deg;
        EXPECT_NEAR(edge_deg, hfov * 0.5, 1e-5);

        // Round-trip pixel -> ray -> pixel across grid
        for (double py : {120.0, 540.0, 960.0}) {
            for (double px : {200.0, 960.0, 1720.0}) {
                osv::Vec3 ray{};
                osv::Vec2 back{};
                EXPECT_TRUE(osv::eye_offset_pixel_to_ray(px, py, W, H, f, d, ray));
                EXPECT_TRUE(osv::eye_offset_ray_to_pixel(ray, W, H, f, d, back));
                EXPECT_NEAR(back.x, px, 1e-4);
                EXPECT_NEAR(back.y, py, 1e-4);
            }
        }
    }
    std::printf("[PASS] test_eye_offset_projection\n");
}

void test_dlogm_color_science() {
    auto p = osv::dlogm_curve_for_schema(osv::CameraSchema::Osmo360II);
    // Black floor, 18% grey anchor (code 0.400 -> 0.180), and highlight peak
    EXPECT_NEAR(osv::dlogm_to_linear(0.0, p), 0.0, 1e-4);
    EXPECT_NEAR(osv::dlogm_to_linear(0.400, p), 0.180, 1e-4);
    EXPECT_TRUE(osv::dlogm_to_linear(1.0, p) > 3.5);

    // Exact forward/inverse roundtrip across full 10-bit code range
    for (int i = 0; i <= 1023; i += 17) {
        double code = static_cast<double>(i) / 1023.0;
        double lin  = osv::dlogm_to_linear(code, p);
        double back = osv::linear_to_dlogm(lin, p);
        EXPECT_NEAR(back, code, 1e-5);
    }

    // Check D65 neutral preservation of Rec.709 gamut matrix
    osv::Mat3 m = osv::color_gamut_matrix(osv::ColorInputMode::DLogM, osv::ColorOutputMode::Rec709Filmic);
    osv::Vec3 white = m * osv::Vec3{1.0, 1.0, 1.0};
    EXPECT_NEAR(white.x, 1.0, 1e-4);
    EXPECT_NEAR(white.y, 1.0, 1e-4);
    EXPECT_NEAR(white.z, 1.0, 1e-4);

    std::printf("[PASS] test_dlogm_color_science\n");
}

void test_djmd_protobuf_and_schemas() {
    osv::DewarpParams cal0{}, cal1{};
    osv::nominal_osmo360_calibration(cal0, cal1);

    // Test both Osmo 360 II (OQ102) and Avata 360 schema layouts
    for (auto schema : {osv::CameraSchema::Osmo360II, osv::CameraSchema::Avata360}) {
        osv::DjmdSample in{};
        in.schema = schema;
        in.clip.present = true;
        in.clip.proto_file_name.assign_cstr(schema == osv::CameraSchema::Avata360
                                                ? "dvtm_AVATA360.proto"
                                                : "dvtm_oq102.proto");
        in.clip.product_name.assign_cstr(schema == osv::CameraSchema::Avata360 ? "Avata 360" : "Osmo 360 II");
        in.clip.firmware_version.assign_cstr("01.02.03.04");
        in.clip.digital_focal_length = 829.3612f;
        in.clip.imu_sampling_rate    = 1000;
        in.clip.sensor_width         = 3840;
        in.clip.sensor_height        = 3840;

        in.stream.present         = true;
        in.stream.width           = 3840;
        in.stream.height          = 3840;
        in.stream.framerate       = 60.0f;
        in.stream.bit_depth       = 10;
        in.stream.has_color_mode  = true;
        in.stream.color_mode      = osv::ColorMode::DLogM;
        in.stream.has_dewarp      = true;
        in.stream.dewarp.slots[0] = cal0;
        in.stream.dewarp.slots[1] = cal1;

        in.frame.present            = true;
        in.frame.frame_seq_num      = 42;
        in.frame.frame_timestamp_us = 1000000;
        in.frame.iso                = 400.0f;
        in.frame.white_balance_k    = 5500;
        in.frame.has_attitude       = true;
        in.frame.camera_attitude    = {0.0, 0.0, 0.0, 1.0};
        in.frame.imu_batch.count    = 4;
        for (size_t k = 0; k < 4; ++k) in.frame.imu_batch.samples[k] = {0.0, 0.0, 0.0, 1.0};

        osv::pb::Writer pw;
        osv::encode_djmd_sample(in, pw);

        osv::DjmdSample out{};
        EXPECT_TRUE(osv::decode_djmd_sample(pw.span(), out));
        EXPECT_TRUE(out.schema == schema);
        EXPECT_TRUE(out.stream.has_dewarp);
        EXPECT_TRUE(out.stream.color_mode == osv::ColorMode::DLogM);
        EXPECT_NEAR(out.clip.digital_focal_length, 829.3612, 1e-3);
        EXPECT_NEAR(out.stream.dewarp.slots[0].fx, cal0.fx, 1e-3);
        EXPECT_NEAR(out.stream.dewarp.slots[1].k[4], cal1.k[4], 1e-6);
        EXPECT_TRUE(out.frame.imu_batch.count == 4);
        EXPECT_NEAR(out.frame.iso, 400.0, 1e-3);
    }

    std::printf("[PASS] test_djmd_protobuf_and_schemas\n");
}

void test_imu_horizon_lock() {
    osv::ImuStabilizer stab;
    stab.reset(osv::CameraSchema::Osmo360II);

    // Camera pitched +22 deg and rolled -31 deg at yaw +40 deg
    osv::Mat3 r_wb = osv::Mat3::rot_z(40.0 * osv::math::kDeg2Rad) *
                     osv::Mat3::rot_x(22.0 * osv::math::kDeg2Rad) *
                     osv::Mat3::rot_y(-31.0 * osv::math::kDeg2Rad);
    osv::Quat q_wb = osv::Quat::from_mat3(r_wb);

    osv::FrameMeta fm{};
    fm.present             = true;
    fm.has_attitude        = true;
    // Invert convert_dji_imu_quat: raw = (q_wb.z, -q_wb.x, q_wb.y, q_wb.w)
    fm.camera_attitude     = {q_wb.z, -q_wb.x, q_wb.y, q_wb.w};
    stab.ingest_frame_meta(0, 16667, fm);

    osv::Mat3 r_base = stab.compute_body_from_view_base(0, osv::StabMode::HorizonLock);
    // A horizontal view ray (0, 1, 0) transformed to body (d_body = r_base * d_view)
    // and then to world (d_world = r_wb * d_body) MUST have world Z == 0 (perfectly level horizon!)
    osv::Vec3 view_fwd_world = r_wb * (r_base * osv::Vec3{0.0, 1.0, 0.0});
    osv::Vec3 view_up_world  = r_wb * (r_base * osv::Vec3{0.0, 0.0, 1.0});
    EXPECT_NEAR(view_fwd_world.z, 0.0, 1e-6);
    EXPECT_NEAR(view_up_world.x, 0.0, 1e-6);
    EXPECT_NEAR(view_up_world.y, 0.0, 1e-6);
    EXPECT_NEAR(view_up_world.z, 1.0, 1e-6);

    std::printf("[PASS] test_imu_horizon_lock\n");
}

void test_stabilizer_exposure_smooth_and_foe() {
    // 1. Verify exposure-center alignment (+half batch) and 30fps LRF prev+curr gap filling
    osv::ImuStabilizer stab;
    stab.reset(osv::CameraSchema::Osmo360II);
    for (uint32_t f = 0; f < 30; ++f) {
        osv::FrameMeta fm{};
        fm.present = true;
        fm.imu_batch.count = 16;
        fm.prev_imu_batch.count = 16;
        uint64_t pts = static_cast<uint64_t>(f) * 33366ull;
        for (size_t i = 0; i < 16; ++i) {
            // Smooth linear yaw ramp + 6 Hz sinusoidal yaw jitter
            double t_cur = (static_cast<double>(pts) + static_cast<double>(i) * 1000.0) * 1e-6;
            double yaw_cur = 0.2 * t_cur + 0.08 * std::sin(2.0 * 3.14159265359 * 6.0 * t_cur);
            osv::Quat q_wb = osv::Quat::from_axis_angle({0.0, 0.0, 1.0}, yaw_cur);
            fm.imu_batch.samples[i] = {q_wb.z, -q_wb.x, q_wb.y, q_wb.w};

            double t_prev = (static_cast<double>(pts) - 16000.0 + static_cast<double>(i) * 1000.0) * 1e-6;
            double yaw_prev = 0.2 * t_prev + 0.08 * std::sin(2.0 * 3.14159265359 * 6.0 * t_prev);
            osv::Quat qp_wb = osv::Quat::from_axis_angle({0.0, 0.0, 1.0}, yaw_prev);
            fm.prev_imu_batch.samples[i] = {qp_wb.z, -qp_wb.x, qp_wb.y, qp_wb.w};
        }
        stab.ingest_frame_meta(pts, 33366ull, fm, 1000);
    }
    EXPECT_TRUE(stab.exposure_offset_us() == 8000ull);
    EXPECT_TRUE(stab.sample_count() >= 30 * 28); // Both prev & curr batches preserved without 33ms stretch!

    // Zero-phase SmoothFollow at mid-clip (t = 0.5s) should heavily attenuate 6 Hz jitter (0.08 rad -> < 0.01 rad)
    osv::Mat3 r_smooth = stab.compute_body_from_view_base(500000ull, osv::StabMode::SmoothFollow, 0.016);
    osv::Mat3 r_wb_mid = stab.sample_body_to_world(500000ull).to_mat3();
    osv::Vec3 fwd_world = r_wb_mid * (r_smooth * osv::Vec3{0.0, 1.0, 0.0});
    double smooth_yaw = std::atan2(-fwd_world.x, fwd_world.y);
    double true_trend = 0.2 * 0.508; // exact linear trend at t = 0.508s
    EXPECT_NEAR(smooth_yaw, true_trend, 0.02);

    // 2. Verify 360° Focus-of-Expansion (FollowTravel) recovers exact travel direction to < 1.5 deg!
    constexpr uint32_t W = 256, H = 32;
    auto build_strip = [&](double travel_psi_rad, double flow_amp_px, bool shifted) {
        std::vector<uint8_t> img(W * H, 0);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                double lon = (static_cast<double>(x) / W - 0.5) * osv::math::kTwoPi;
                // Inverse warp: pixel at lon in strip2 came from lon - u(lon) in strip1,
                // where u(lon) = flow_amp_rad * sin(lon - travel_psi_rad)
                double shift_rad = shifted
                    ? (flow_amp_px / W) * osv::math::kTwoPi * std::sin(lon - travel_psi_rad)
                    : 0.0;
                double src_lon = lon - shift_rad;
                // Rich multi-frequency vertical texture mimicking buildings/trees around the 360° horizon
                double val = 128.0
                    + 45.0 * std::sin(src_lon * 7.0 + 0.3 * y)
                    + 35.0 * std::cos(src_lon * 19.0 - 0.15 * y)
                    + 25.0 * std::sin(src_lon * 37.0 + 1.1);
                img[y * W + x] = static_cast<uint8_t>(osv::math::clamp(val, 0.0, 255.0));
            }
        }
        return img;
    };

    const double target_psi = -135.0 * osv::math::kDeg2Rad; // World travel azimuth = -135 deg
    auto s1 = build_strip(target_psi, 2.8, false);
    auto s2 = build_strip(target_psi, 2.8, true);
    stab.on_seek(1000000ull);
    EXPECT_TRUE(!stab.ingest_foe_strip(1000000ull, s1.data(), W, H)); // Reference frame stored
    EXPECT_TRUE(stab.ingest_foe_strip(1180000ull, s2.data(), W, H));  // Valid lock on 180ms pair!
    EXPECT_TRUE(stab.has_travel_lock());

    // Verify FollowTravel points view forward (0,1,0) strictly along world (sin(psi), cos(psi), 0)!
    osv::Mat3 r_travel = stab.compute_body_from_view_base(500000ull, osv::StabMode::FollowTravel, 0.016);
    osv::Vec3 travel_fwd_world = r_wb_mid * (r_travel * osv::Vec3{0.0, 1.0, 0.0});
    double got_psi_deg = std::atan2(travel_fwd_world.x, travel_fwd_world.y) * osv::math::kRad2Deg;
    EXPECT_NEAR(got_psi_deg, -135.0, 2.0);
    EXPECT_NEAR(travel_fwd_world.z, 0.0, 1e-6);

    // Stopped frame (identical strip) must NOT overwrite travel heading
    double locked_deg_before = stab.travel_heading_deg();
    EXPECT_TRUE(!stab.ingest_foe_strip(1360000ull, s2.data(), W, H));
    EXPECT_NEAR(stab.travel_heading_deg(), locked_deg_before, 1e-6);

    std::printf("[PASS] test_stabilizer_exposure_smooth_and_foe (got %.2f deg vs -135.00 deg)\n", got_psi_deg);
}

void test_hevc_codec_string_and_irap() {
    // Realistic 10-bit HEVC Main 10 Level 5.2 (156) hvcC record (23 bytes)
    uint8_t hvcc[23]{};
    hvcc[0]  = 1;
    hvcc[1]  = 2;           // profile_space=0, tier=0 (L), profile_idc=2 (Main 10)
    hvcc[2]  = 0x20;        // compat bit 2 set -> bit-reversed = 0x00000004 ("4")
    hvcc[6]  = 0xB0;        // constraint flags byte 0
    hvcc[12] = 156;         // level 5.2 (L156)
    hvcc[17] = 0xFA;        // bitDepthLumaMinus8 = 2 -> 10-bit
    hvcc[21] = 0xFF;        // lengthSizeMinusOne = 3 -> 4-byte NAL length

    osv::FixedStr<64> codec{};
    uint8_t bd = 0, prof = 0, lvl = 0, nlen = 0;
    osv::OsvDemuxer::format_hevc_codec_string({hvcc, 23}, osv::fourcc('h', 'v', 'c', '1'),
                                              codec, bd, prof, lvl, nlen);
    EXPECT_TRUE(std::strcmp(codec.c_str(), "hvc1.2.4.L156.B0") == 0);
    EXPECT_TRUE(bd == 10);
    EXPECT_TRUE(prof == 2);
    EXPECT_TRUE(lvl == 156);
    EXPECT_TRUE(nlen == 4);

    // Check IRAP NAL inspection: IDR_W_RADL (19 -> header byte = 19 << 1 = 38) vs TRAIL_R (1 -> 2)
    uint8_t idr_sample[10]   = {0, 0, 0, 6, 38, 1, 0, 0, 0, 0};
    uint8_t trail_sample[10] = {0, 0, 0, 6, 2, 1, 0, 0, 0, 0};
    EXPECT_TRUE(osv::OsvDemuxer::is_hevc_irap_sample({idr_sample, 10}, 4));
    EXPECT_TRUE(!osv::OsvDemuxer::is_hevc_irap_sample({trail_sample, 10}, 4));

    std::printf("[PASS] test_hevc_codec_string_and_irap\n");
}

void test_fmp4_and_wasm_abi_e2e() {
    // Build a minimal in-memory TrackInfo and test fMP4 init + media muxing & re-demuxing
    osv::TrackInfo tr{};
    tr.track_id     = 1;
    tr.kind         = osv::TrackKind::Video;
    tr.codec_fourcc = osv::fourcc('h', 'v', 'c', '1');
    tr.timescale    = 60000;
    tr.width        = 3840;
    tr.height       = 3840;
    uint8_t hvcc[23]{};
    hvcc[0] = 1; hvcc[1] = 2; hvcc[2] = 0x20; hvcc[6] = 0xB0; hvcc[12] = 180; hvcc[17] = 0xFA; hvcc[21] = 0xFF;
    tr.codec_config.append_bytes(hvcc, 23);

    uint8_t fake_mdat[16] = {0, 0, 0, 12, 38, 1, 0xAA, 0xBB, 0xCC, 0xDD, 1, 2, 3, 4, 5, 6};
    tr.samples.push_back({100, 16, 0, 0, 1000, true});

    osv::Vec<uint8_t> init_seg, media_seg;
    EXPECT_TRUE(osv::build_fmp4_init_segment(tr, init_seg));
    EXPECT_TRUE(init_seg.size() > 100);
    EXPECT_TRUE(osv::read_be32(init_seg.data() + 4) == osv::fourcc('f', 't', 'y', 'p'));

    EXPECT_TRUE(osv::build_fmp4_media_segment(tr, 1, 0, 1, 100, {fake_mdat, 16}, media_seg));
    EXPECT_TRUE(media_seg.size() > 80);
    EXPECT_TRUE(osv::read_be32(media_seg.data() + 4) == osv::fourcc('m', 'o', 'o', 'f'));

    // Test WASM C ABI directly
    EXPECT_TRUE(osv_abi_version() == 0x00010000u);
    void* eng = osv_engine_create(1024.0);
    EXPECT_TRUE(eng != nullptr);
    osv_engine_apply_preset(eng, static_cast<uint32_t>(osv::ViewPreset::TinyPlanet), 1);
    const float* u = osv_engine_update_uniforms(eng, 0.016f, 0.0, 1920, 1080);
    EXPECT_TRUE(u != nullptr);
    EXPECT_NEAR(u[0], 1920.0f, 1e-3);
    EXPECT_NEAR(u[1], 1080.0f, 1e-3);
    EXPECT_NEAR(u[3], 1.0f, 1e-3); // eye_offset = 1.0 for TinyPlanet
    OsvCameraInfo ci{};
    EXPECT_TRUE(osv_engine_get_camera_info(eng, &ci) == 1);
    EXPECT_NEAR(ci.pitch_deg, -89.5f, 0.1);
    osv_engine_destroy(eng);

    std::printf("[PASS] test_fmp4_and_wasm_abi_e2e\n");
}

} // namespace

int main() {
    test_freestanding_math();
    test_kannala_brandt_roundtrip();
    test_eye_offset_projection();
    test_dlogm_color_science();
    test_djmd_protobuf_and_schemas();
    test_imu_horizon_lock();
    test_stabilizer_exposure_smooth_and_foe();
    test_hevc_codec_string_and_irap();
    test_fmp4_and_wasm_abi_e2e();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d assertions failed.\n", g_failures);
        return 1;
    }
    std::printf("ALL C++ UNIT TESTS PASSED!\n");
    return 0;
}
