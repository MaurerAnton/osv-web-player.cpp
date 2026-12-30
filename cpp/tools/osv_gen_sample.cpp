// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Synthetic 10-bit DJI Osmo 360 II .OSV generator for testing and live demos.
//
// Mode 1 (--render-raw): Renders dual-fisheye yuv420p10le streams through the
//   exact 5-term Kannala-Brandt lens model, simulated rolling/pitching camera
//   motion, and 10-bit D-Log M transfer encoding.
// Mode 2 (--mux): Combines two HEVC Main 10 .mp4 lens streams + AAC .mp4 audio
//   into a spec-compliant .OSV file with ftyp, free DJI index table, interleaved
//   mdat, moov (hvc1 x2 + mp4a + djmd), and nested camd box.

#include "osv/color.hpp"
#include "osv/djmd.hpp"
#include "osv/geometry.hpp"
#include "osv/isobmff.hpp"
#include "osv/math.hpp"
#include "osv/protobuf.hpp"
#include "osv/stabilizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Simulated handheld camera motion (body -> world) so Horizon Lock can be verified visually
osv::Quat simulated_body_to_world(double t_sec) {
    // Gentle 14 deg roll sway + 8 deg pitch nod + 12 deg slow yaw pan
    double roll  = 14.0 * osv::math::sin(t_sec * 1.8) * osv::math::kDeg2Rad;
    double pitch = 8.0 * osv::math::sin(t_sec * 1.2 + 0.7) * osv::math::kDeg2Rad;
    double yaw   = 12.0 * osv::math::sin(t_sec * 0.65) * osv::math::kDeg2Rad;
    osv::Mat3 r  = osv::Mat3::rot_z(yaw) * osv::Mat3::rot_x(pitch) * osv::Mat3::rot_y(roll);
    return osv::Quat::from_mat3(r);
}

// Invert ImuStabilizer::convert_dji_imu_quat so stored protobuf floats decode back identically
osv::Quat encode_dji_imu_quat(const osv::Quat& q_wb) {
    // Forward was: q_wb = (w = raw.z, x = -raw.x, y = raw.y, z = raw.w)
    return {q_wb.z, -q_wb.x, q_wb.y, q_wb.w};
}

// Procedural 360 spherical scene in linear RGB (HDR-ready values up to ~3.2 for sun glow)
// World frame: +X East (seam!), +Y North (master), -X West (seam!), -Y South (slave), +Z Up
void sample_world_linear(const osv::Vec3& dir, double t_sec, double& r, double& g, double& b) {
    osv::Vec3 d = dir.normalized();
    double az   = osv::math::atan2(d.x, d.y); // 0 = +Y North, +pi/2 = +X East, pi = -Y South
    double el   = osv::math::asin(osv::math::clamp(d.z, -1.0, 1.0));

    // Sky / Ground base
    if (d.z >= 0.0) {
        double h = osv::math::pow(osv::math::clamp(d.z, 0.0, 1.0), 0.55);
        // Alpine twilight-blue zenith to warm golden horizon
        r = 0.75 * (1.0 - h) + 0.03 * h;
        g = 0.42 * (1.0 - h) + 0.11 * h;
        b = 0.24 * (1.0 - h) + 0.42 * h;

        // Glowing sun at azimuth +35 deg, elevation +22 deg (HDR peak > 2.2 linear!)
        osv::Vec3 sun_dir{0.531, 0.759, 0.375};
        double sun_dot = osv::math::max_val(0.0, d.dot(sun_dir));
        double sun_halo = osv::math::pow(sun_dot, 18.0) * 0.95;
        double sun_disc = osv::math::pow(sun_dot, 320.0) * 2.8;
        r += sun_halo * 1.15 + sun_disc * 1.15;
        g += sun_halo * 0.65 + sun_disc * 0.95;
        b += sun_halo * 0.25 + sun_disc * 0.65;

        // Distant mountain silhouette band near horizon
        double mtn = 0.055 + 0.045 * osv::math::sin(az * 3.0 + 0.4) +
                     0.025 * osv::math::sin(az * 7.0 - 1.1) +
                     0.014 * osv::math::cos(az * 13.0 + 2.0);
        if (el < mtn) {
            double shade = 0.06 + 0.04 * (el / osv::math::max_val(mtn, 0.01));
            r = shade * 0.75;
            g = shade * 0.90;
            b = shade * 1.35;
        }
    } else {
        // Architectural ground plane with perspective checkerboard
        double inv_z = 1.0 / osv::math::max_val(-d.z, 0.02);
        double gx    = d.x * inv_z;
        double gy    = d.y * inv_z;
        double dist  = osv::math::hypot(gx, gy);
        int    ix    = static_cast<int>(osv::math::floor(gx * 0.65));
        int    iy    = static_cast<int>(osv::math::floor(gy * 0.65));
        bool   chk   = ((ix + iy) & 1) == 0;
        double fade  = 1.0 / (1.0 + dist * 0.14);
        double base  = chk ? 0.22 : 0.08;
        r = base * fade + 0.12 * (1.0 - fade);
        g = base * fade + 0.11 * (1.0 - fade);
        b = (base * 1.15) * fade + 0.14 * (1.0 - fade);
    }

    // Crisp 30-degree meridian & 15-degree latitude calibration lines (crosses the 90 deg stitch seam!)
    double az_deg = az * osv::math::kRad2Deg;
    double el_deg = el * osv::math::kRad2Deg;
    double az_mod = osv::math::abs(az_deg - osv::math::floor((az_deg + 15.0) / 30.0) * 30.0);
    double el_mod = osv::math::abs(el_deg - osv::math::floor((el_deg + 7.5) / 15.0) * 15.0);

    // Highlight exact horizon line (el == 0) in luminous cyan
    if (osv::math::abs(el_deg) < 0.48) {
        r = 0.08; g = 0.92; b = 1.05;
    } else if (az_mod < 0.38 || el_mod < 0.35) {
        r = r * 0.45 + 0.32;
        g = g * 0.45 + 0.42;
        b = b * 0.45 + 0.50;
    }

    // Four cardinal vertical light beacons (East & West sit RIGHT on the dual-lens stitch seam!)
    struct Beacon { double az_d; double cr; double cg; double cb; };
    static constexpr Beacon kBeacons[4] = {
        {   0.0, 1.40, 0.28, 0.24 }, // North (+Y master center) - coral red
        {  90.0, 0.22, 1.35, 0.48 }, // East  (+X seam!)         - emerald green
        { 180.0, 0.24, 0.72, 1.45 }, // South (-Y slave center)  - electric blue
        { -90.0, 1.45, 1.05, 0.18 }, // West  (-X seam!)         - gold amber
    };
    for (const auto& bc : kBeacons) {
        double da = az_deg - bc.az_d;
        while (da > 180.0) da -= 360.0;
        while (da < -180.0) da += 360.0;
        if (osv::math::abs(da) < 2.2 && el_deg > -6.0 && el_deg < 24.0) {
            double pulse = 0.85 + 0.15 * osv::math::sin(t_sec * 4.0 + bc.az_d * 0.05);
            double edge  = 1.0 - osv::math::smoothstep(1.2, 2.2, osv::math::abs(da));
            r = r * (1.0 - edge) + bc.cr * pulse * edge;
            g = g * (1.0 - edge) + bc.cg * pulse * edge;
            b = b * (1.0 - edge) + bc.cb * pulse * edge;
        }
    }

    // Animated orbiting luminous ring passing continuously across both lenses & seams
    double ring_az = (t_sec * 60.0) * osv::math::kDeg2Rad;
    double ring_el = 14.0 * osv::math::kDeg2Rad;
    osv::Vec3 orb{
        osv::math::sin(ring_az) * osv::math::cos(ring_el),
        osv::math::cos(ring_az) * osv::math::cos(ring_el),
        osv::math::sin(ring_el),
    };
    double orb_ang = osv::math::acos(osv::math::clamp(d.dot(orb), -1.0, 1.0)) * osv::math::kRad2Deg;
    if (orb_ang < 4.5) {
        double glow = 1.0 - osv::math::smoothstep(1.8, 4.5, orb_ang);
        r += glow * 1.6;
        g += glow * 1.4;
        b += glow * 1.1;
    }
}

uint16_t clamp10(double v) {
    int iv = static_cast<int>(v + 0.5);
    if (iv < 64) return 64;
    if (iv > 960) return 960;
    return static_cast<uint16_t>(iv);
}

uint16_t clamp10_y(double v) {
    int iv = static_cast<int>(v + 0.5);
    if (iv < 64) return 64;
    if (iv > 940) return 940;
    return static_cast<uint16_t>(iv);
}

// Render dual-fisheye 10-bit yuv420p10le raw streams
int run_render_raw(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: osv_gen_sample --render-raw <lens0.yuv> <lens1.yuv> [--size N] [--frames N] [--fps F] [--dlogm 0|1]\n");
        return 1;
    }
    const char* path0 = argv[2];
    const char* path1 = argv[3];
    int size          = 1024;
    int frames        = 120;
    double fps        = 30.0;
    bool use_dlogm    = true;

    for (int i = 4; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--size") == 0) size = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--frames") == 0) frames = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--fps") == 0) fps = std::atof(argv[i + 1]);
        else if (std::strcmp(argv[i], "--dlogm") == 0) use_dlogm = std::atoi(argv[i + 1]) != 0;
    }

    FILE* f0 = std::fopen(path0, "wb");
    FILE* f1 = std::fopen(path1, "wb");
    if (!f0 || !f1) {
        std::fprintf(stderr, "Error opening output YUV files\n");
        return 1;
    }

    osv::DewarpParams cal0{}, cal1{};
    osv::nominal_osmo360_calibration(cal0, cal1);
    osv::ScaledLensModel lens[2] = {
        osv::scale_lens_to_stream(cal0, static_cast<uint32_t>(size), static_cast<uint32_t>(size), 0.0f, false),
        osv::scale_lens_to_stream(cal1, static_cast<uint32_t>(size), static_cast<uint32_t>(size), 0.0f, false),
    };
    osv::DLogMCurveParams dlog = osv::dlogm_curve_for_schema(osv::CameraSchema::Osmo360II);

    // Precompute per-pixel body-frame ray & valid mask for both lenses (makes rendering 20x faster!)
    struct PixelRay {
        float x, y, z;
        float mask;
    };
    const size_t npix = static_cast<size_t>(size) * static_cast<size_t>(size);
    std::vector<PixelRay> rays[2];
    for (int l = 0; l < 2; ++l) {
        rays[l].resize(npix);
        for (int py = 0; py < size; ++py) {
            for (int px = 0; px < size; ++px) {
                osv::Vec3 body{};
                double theta = 0.0;
                osv::unproject_lens_to_body(lens[l], {px + 0.5, py + 0.5}, body, theta);
                double m = 1.0 - osv::math::smoothstep(osv::kDefaultThetaMaxRad,
                                                       osv::kDefaultThetaMaxRad + 0.04, theta);
                rays[l][static_cast<size_t>(py) * size + px] = {
                    static_cast<float>(body.x),
                    static_cast<float>(body.y),
                    static_cast<float>(body.z),
                    static_cast<float>(m),
                };
            }
        }
    }

    const int half = size / 2;
    std::vector<uint16_t> y_plane(npix);
    std::vector<uint16_t> u_plane(static_cast<size_t>(half) * half);
    std::vector<uint16_t> v_plane(static_cast<size_t>(half) * half);
    std::vector<float>    cb_full(npix);
    std::vector<float>    cr_full(npix);

    FILE* outs[2] = {f0, f1};
    for (int fr = 0; fr < frames; ++fr) {
        double t_sec  = static_cast<double>(fr) / fps;
        osv::Mat3 rwb = simulated_body_to_world(t_sec).to_mat3();

        for (int l = 0; l < 2; ++l) {
            for (size_t idx = 0; idx < npix; ++idx) {
                const auto& pr = rays[l][idx];
                double cr = 0.0, cg = 0.0, cb = 0.0;
                if (pr.mask > 0.001f) {
                    osv::Vec3 wdir = rwb * osv::Vec3{pr.x, pr.y, pr.z};
                    sample_world_linear(wdir, t_sec, cr, cg, cb);
                    cr *= pr.mask;
                    cg *= pr.mask;
                    cb *= pr.mask;
                }

                // Encode linear light -> D-Log M (or sRGB/Rec.709) normalized [0, 1]
                double er, eg, eb;
                if (use_dlogm) {
                    er = osv::linear_to_dlogm(cr, dlog);
                    eg = osv::linear_to_dlogm(cg, dlog);
                    eb = osv::linear_to_dlogm(cb, dlog);
                } else {
                    auto tm = [](double x) {
                        double m = x / (1.0 + x);
                        return osv::math::pow(osv::math::clamp(m, 0.0, 1.0), 1.0 / 2.2);
                    };
                    er = tm(cr);
                    eg = tm(cg);
                    eb = tm(cb);
                }

                // Narrow-range 10-bit BT.709 YCbCr (Y: 64..940, Cb/Cr: 64..960)
                double yv = 0.2126 * er + 0.7152 * eg + 0.0722 * eb;
                double bv = (eb - yv) / 1.8556;
                double rv = (er - yv) / 1.5748;
                y_plane[idx] = clamp10_y(64.0 + yv * 876.0);
                cb_full[idx] = static_cast<float>(512.0 + bv * 896.0);
                cr_full[idx] = static_cast<float>(512.0 + rv * 896.0);
            }

            // 4:2:0 box-average chroma subsampling
            for (int cy = 0; cy < half; ++cy) {
                for (int cx = 0; cx < half; ++cx) {
                    size_t i00 = static_cast<size_t>(cy * 2) * size + (cx * 2);
                    size_t i01 = i00 + 1;
                    size_t i10 = i00 + size;
                    size_t i11 = i10 + 1;
                    double avg_cb = 0.25 * (cb_full[i00] + cb_full[i01] + cb_full[i10] + cb_full[i11]);
                    double avg_cr = 0.25 * (cr_full[i00] + cr_full[i01] + cr_full[i10] + cr_full[i11]);
                    u_plane[static_cast<size_t>(cy) * half + cx] = clamp10(avg_cb);
                    v_plane[static_cast<size_t>(cy) * half + cx] = clamp10(avg_cr);
                }
            }

            std::fwrite(y_plane.data(), 2, y_plane.size(), outs[l]);
            std::fwrite(u_plane.data(), 2, u_plane.size(), outs[l]);
            std::fwrite(v_plane.data(), 2, v_plane.size(), outs[l]);
        }
    }

    std::fclose(f0);
    std::fclose(f1);
    std::printf("[osv_gen_sample] Rendered %d dual-fisheye 10-bit frames (%dx%d @ %.2f fps, %s)\n",
                frames, size, size, fps, use_dlogm ? "D-Log M" : "Normal");
    return 0;
}

// Minimal ISOBMFF writer for muxing authentic DJI .OSV container
class OsvWriter {
public:
    std::vector<uint8_t> buf;

    size_t begin_box(uint32_t tag) {
        size_t pos = buf.size();
        u32(0);
        u32(tag);
        return pos;
    }
    size_t begin_fullbox(uint32_t tag, uint8_t ver, uint32_t flags) {
        size_t pos = begin_box(tag);
        u32((uint32_t(ver) << 24) | (flags & 0x00FFFFFFu));
        return pos;
    }
    void end_box(size_t pos) {
        uint32_t sz = static_cast<uint32_t>(buf.size() - pos);
        osv::write_be32(buf.data() + pos, sz);
    }
    void u8(uint8_t v) { buf.push_back(v); }
    void u16(uint16_t v) { uint8_t b[2]; osv::write_be16(b, v); bytes(b, 2); }
    void u32(uint32_t v) { uint8_t b[4]; osv::write_be32(b, v); bytes(b, 4); }
    void u64(uint64_t v) { uint8_t b[8]; osv::write_be64(b, v); bytes(b, 8); }
    void zeros(size_t n) { buf.insert(buf.end(), n, 0); }
    void bytes(const uint8_t* p, size_t n) { buf.insert(buf.end(), p, p + n); }
    void cstr(const char* s) { bytes(reinterpret_cast<const uint8_t*>(s), std::strlen(s) + 1); }
};

std::vector<uint8_t> read_file_all(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    if (sz > 0) {
        size_t got = std::fread(data.data(), 1, data.size(), f);
        data.resize(got);
    }
    std::fclose(f);
    return data;
}

void write_id_matrix(OsvWriter& w) {
    w.u32(0x00010000u); w.u32(0); w.u32(0);
    w.u32(0); w.u32(0x00010000u); w.u32(0);
    w.u32(0); w.u32(0); w.u32(0x40000000u);
}

struct MuxTrackSpec {
    uint32_t track_id;
    uint32_t handler_type;
    const char* handler_name;
    uint32_t codec_fourcc;
    uint32_t timescale;
    uint64_t duration;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t sample_rate;
    std::vector<uint8_t> codec_config;
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> sizes;
    std::vector<uint32_t> durations;
    std::vector<uint32_t> sync_1based;
};

void write_trak(OsvWriter& w, const MuxTrackSpec& t, uint32_t movie_ts, uint64_t movie_dur) {
    size_t trak = w.begin_box(osv::fourcc('t', 'r', 'a', 'k'));

    size_t tkhd = w.begin_fullbox(osv::fourcc('t', 'k', 'h', 'd'), 0, 3);
    w.u32(0); w.u32(0);
    w.u32(t.track_id);
    w.u32(0);
    w.u32(static_cast<uint32_t>(movie_dur));
    w.zeros(8);
    w.u16(0); w.u16(0);
    w.u16(t.handler_type == osv::fourcc('s', 'o', 'u', 'n') ? 0x0100u : 0);
    w.u16(0);
    write_id_matrix(w);
    w.u32(t.width << 16);
    w.u32(t.height << 16);
    w.end_box(tkhd);

    size_t mdia = w.begin_box(osv::fourcc('m', 'd', 'i', 'a'));
    size_t mdhd = w.begin_fullbox(osv::fourcc('m', 'd', 'h', 'd'), 0, 0);
    w.u32(0); w.u32(0);
    w.u32(t.timescale);
    w.u32(static_cast<uint32_t>(t.duration));
    w.u16(0x55C4u); w.u16(0);
    w.end_box(mdhd);

    size_t hdlr = w.begin_fullbox(osv::fourcc('h', 'd', 'l', 'r'), 0, 0);
    w.u32(0);
    w.u32(t.handler_type);
    w.zeros(12);
    w.cstr(t.handler_name);
    w.end_box(hdlr);

    size_t minf = w.begin_box(osv::fourcc('m', 'i', 'n', 'f'));
    if (t.handler_type == osv::fourcc('v', 'i', 'd', 'e')) {
        size_t vmhd = w.begin_fullbox(osv::fourcc('v', 'm', 'h', 'd'), 0, 1);
        w.zeros(8);
        w.end_box(vmhd);
    } else if (t.handler_type == osv::fourcc('s', 'o', 'u', 'n')) {
        size_t smhd = w.begin_fullbox(osv::fourcc('s', 'm', 'h', 'd'), 0, 0);
        w.zeros(4);
        w.end_box(smhd);
    } else {
        size_t nmhd = w.begin_fullbox(osv::fourcc('n', 'm', 'h', 'd'), 0, 0);
        w.end_box(nmhd);
    }

    size_t dinf = w.begin_box(osv::fourcc('d', 'i', 'n', 'f'));
    size_t dref = w.begin_fullbox(osv::fourcc('d', 'r', 'e', 'f'), 0, 0);
    w.u32(1);
    size_t url = w.begin_fullbox(osv::fourcc('u', 'r', 'l', ' '), 0, 1);
    w.end_box(url);
    w.end_box(dref);
    w.end_box(dinf);

    size_t stbl = w.begin_box(osv::fourcc('s', 't', 'b', 'l'));

    // stsd
    size_t stsd = w.begin_fullbox(osv::fourcc('s', 't', 's', 'd'), 0, 0);
    w.u32(1);
    if (t.handler_type == osv::fourcc('v', 'i', 'd', 'e')) {
        size_t entry = w.begin_box(t.codec_fourcc);
        w.zeros(6);
        w.u16(1);
        w.zeros(16);
        w.u16(static_cast<uint16_t>(t.width));
        w.u16(static_cast<uint16_t>(t.height));
        w.u32(0x00480000u); w.u32(0x00480000u);
        w.u32(0); w.u16(1); w.zeros(32);
        w.u16(0x0018u); w.u16(0xFFFFu);
        uint32_t cfg_tag = (t.codec_fourcc == osv::fourcc('a', 'v', 'c', '1'))
                               ? osv::fourcc('a', 'v', 'c', 'C')
                               : osv::fourcc('h', 'v', 'c', 'C');
        size_t cfg = w.begin_box(cfg_tag);
        w.bytes(t.codec_config.data(), t.codec_config.size());
        w.end_box(cfg);
        w.end_box(entry);
    } else if (t.handler_type == osv::fourcc('s', 'o', 'u', 'n')) {
        size_t mp4a = w.begin_box(osv::fourcc('m', 'p', '4', 'a'));
        w.zeros(6); w.u16(1); w.zeros(8);
        w.u16(static_cast<uint16_t>(t.channels ? t.channels : 2));
        w.u16(16); w.u16(0); w.u16(0);
        w.u32((t.sample_rate ? t.sample_rate : 48000u) << 16);
        size_t esds = w.begin_fullbox(osv::fourcc('e', 's', 'd', 's'), 0, 0);
        uint8_t asc_len = static_cast<uint8_t>(t.codec_config.size());
        uint8_t dec_len = static_cast<uint8_t>(13 + 2 + asc_len);
        uint8_t es_len  = static_cast<uint8_t>(3 + 2 + dec_len + 3);
        w.u8(0x03); w.u8(es_len); w.u16(1); w.u8(0);
        w.u8(0x04); w.u8(dec_len); w.u8(0x40); w.u8(0x15); w.u8(0); w.u16(0);
        w.u32(192000); w.u32(128000);
        w.u8(0x05); w.u8(asc_len); w.bytes(t.codec_config.data(), t.codec_config.size());
        w.u8(0x06); w.u8(0x01); w.u8(0x02);
        w.end_box(esds);
        w.end_box(mp4a);
    } else {
        size_t dj = w.begin_box(osv::fourcc('d', 'j', 'm', 'd'));
        w.zeros(6); w.u16(1);
        w.end_box(dj);
    }
    w.end_box(stsd);

    // stts (run-length encoded)
    size_t stts = w.begin_fullbox(osv::fourcc('s', 't', 't', 's'), 0, 0);
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    for (uint32_t d : t.durations) {
        if (!runs.empty() && runs.back().second == d) runs.back().first++;
        else runs.push_back({1, d});
    }
    w.u32(static_cast<uint32_t>(runs.size()));
    for (const auto& r : runs) {
        w.u32(r.first);
        w.u32(r.second);
    }
    w.end_box(stts);

    // stsc: 1 sample per chunk (matches interleaved DJI .OSV layout!)
    size_t stsc = w.begin_fullbox(osv::fourcc('s', 't', 's', 'c'), 0, 0);
    w.u32(1);
    w.u32(1); w.u32(1); w.u32(1);
    w.end_box(stsc);

    // stsz
    size_t stsz = w.begin_fullbox(osv::fourcc('s', 't', 's', 'z'), 0, 0);
    w.u32(0);
    w.u32(static_cast<uint32_t>(t.sizes.size()));
    for (uint32_t sz : t.sizes) w.u32(sz);
    w.end_box(stsz);

    // co64 (64-bit offsets ready for >4 GB 8K60 files)
    size_t co64 = w.begin_fullbox(osv::fourcc('c', 'o', '6', '4'), 0, 0);
    w.u32(static_cast<uint32_t>(t.offsets.size()));
    for (uint64_t off : t.offsets) w.u64(off);
    w.end_box(co64);

    if (!t.sync_1based.empty()) {
        size_t stss = w.begin_fullbox(osv::fourcc('s', 't', 's', 's'), 0, 0);
        w.u32(static_cast<uint32_t>(t.sync_1based.size()));
        for (uint32_t idx : t.sync_1based) w.u32(idx);
        w.end_box(stss);
    }

    w.end_box(stbl);
    w.end_box(minf);
    w.end_box(mdia);
    w.end_box(trak);
    (void)movie_ts;
}

int run_mux(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: osv_gen_sample --mux <lens0.mp4> <lens1.mp4> <audio.mp4|none> <out.osv> [--fps F] [--dlogm 0|1]\n");
        return 1;
    }
    const char* path0   = argv[2];
    const char* path1   = argv[3];
    const char* audio_p = argv[4];
    const char* out_p   = argv[5];
    double fps          = 30.0;
    bool use_dlogm      = true;

    for (int i = 6; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--fps") == 0) fps = std::atof(argv[i + 1]);
        else if (std::strcmp(argv[i], "--dlogm") == 0) use_dlogm = std::atoi(argv[i + 1]) != 0;
    }

    auto b0 = read_file_all(path0);
    auto b1 = read_file_all(path1);
    if (b0.empty() || b1.empty()) {
        std::fprintf(stderr, "Error reading lens MP4 inputs\n");
        return 1;
    }

    osv::OsvDemuxer d0, d1, da;
    if (!d0.parse_full_buffer({b0.data(), b0.size()}) ||
        !d1.parse_full_buffer({b1.data(), b1.size()})) {
        std::fprintf(stderr, "Error demuxing lens MP4 inputs\n");
        return 1;
    }
    const auto* tr0 = d0.track(d0.video0_track_idx());
    const auto* tr1 = d1.track(d1.video0_track_idx());
    if (!tr0 || !tr1 || tr0->samples.empty() || tr1->samples.empty()) {
        std::fprintf(stderr, "Missing video samples in lens MP4 inputs\n");
        return 1;
    }

    std::vector<uint8_t> ba;
    const osv::TrackInfo* tra = nullptr;
    if (std::strcmp(audio_p, "none") != 0) {
        ba = read_file_all(audio_p);
        if (!ba.empty() && da.parse_full_buffer({ba.data(), ba.size()})) {
            tra = da.track(da.audio_track_idx());
        }
    }

    const size_t nframes = osv::math::min_val(tr0->samples.size(), tr1->samples.size());
    osv::DewarpParams cal0{}, cal1{};
    osv::nominal_osmo360_calibration(cal0, cal1);

    // Pre-encode per-frame djmd protobuf payloads
    std::vector<std::vector<uint8_t>> djmd_payloads(nframes);
    for (size_t i = 0; i < nframes; ++i) {
        osv::DjmdSample s{};
        s.schema = osv::CameraSchema::Osmo360II;
        if (i == 0) {
            s.clip.present = true;
            s.clip.proto_file_name.assign_cstr("dvtm_oq102.proto");
            s.clip.library_version.assign_cstr("02.02.10");
            s.clip.product_version.assign_cstr("3.0.1");
            s.clip.serial_number.assign_cstr("OSMO360II-SYNTH-001");
            s.clip.firmware_version.assign_cstr("01.02.00.10");
            s.clip.product_name.assign_cstr("Osmo 360 II");
            s.clip.imu_sampling_rate = 1000;
            s.clip.sensor_fps        = static_cast<float>(fps);
            s.clip.sensor_width      = 3840;
            s.clip.sensor_height     = 3840;

            s.stream.present         = true;
            s.stream.width           = tr0->width;
            s.stream.height          = tr0->height;
            s.stream.framerate       = static_cast<float>(fps);
            s.stream.bit_depth       = tr0->bit_depth;
            s.stream.codec_type      = 1; // H.265
            s.stream.has_color_mode  = true;
            s.stream.color_mode      = use_dlogm ? osv::ColorMode::DLogM : osv::ColorMode::Normal;
            s.stream.has_dewarp      = true;
            s.stream.dewarp.slots[0] = cal0; // native_refine_slave
            s.stream.dewarp.slots[1] = cal1; // native_refine_master
            s.stream.dewarp.slots[10] = cal0; // native_slave
            s.stream.dewarp.slots[11] = cal1; // native_master
        }

        double t0 = static_cast<double>(i) / fps;
        double dt = 1.0 / fps;
        s.frame.present            = true;
        s.frame.frame_seq_num      = static_cast<uint64_t>(i * 2);
        s.frame.frame_timestamp_us = static_cast<uint64_t>(t0 * 1000000.0);
        s.frame.iso                = 100.0f;
        s.frame.white_balance_k    = 5600;
        s.frame.has_attitude       = true;
        s.frame.camera_attitude    = encode_dji_imu_quat(simulated_body_to_world(t0));
        s.frame.imu_batch.vsync    = static_cast<uint32_t>(i);
        s.frame.imu_batch.count    = 16;
        for (size_t k = 0; k < 16; ++k) {
            double tk = t0 + (dt * static_cast<double>(k)) / 16.0;
            s.frame.imu_batch.samples[k] = encode_dji_imu_quat(simulated_body_to_world(tk));
        }

        osv::pb::Writer pw;
        osv::encode_djmd_sample(s, pw);
        djmd_payloads[i].assign(pw.data(), pw.data() + pw.size());
    }

    // Build output .OSV file: ftyp -> free(8) -> free(4052 DJI index) -> mdat -> moov -> camd
    OsvWriter w;

    // 1. ftyp
    size_t ftyp = w.begin_box(osv::fourcc('f', 't', 'y', 'p'));
    w.u32(osv::fourcc('i', 's', 'o', 'm'));
    w.u32(512);
    w.u32(osv::fourcc('i', 's', 'o', 'm'));
    w.u32(osv::fourcc('i', 's', 'o', '2'));
    w.u32(osv::fourcc('m', 'p', '4', '1'));
    w.end_box(ftyp);

    // 2. free(8) + free(4052) DJI index table (patched after camd offset is known)
    size_t free1 = w.begin_box(osv::fourcc('f', 'r', 'e', 'e'));
    w.end_box(free1);
    size_t free2 = w.begin_box(osv::fourcc('f', 'r', 'e', 'e'));
    size_t idx_table_pos = w.buf.size();
    w.zeros(4044);
    w.end_box(free2);

    // 3. mdat (interleaved djmd, video0, video1 per frame; audio packets interleaved by timestamp)
    size_t mdat = w.begin_box(osv::fourcc('m', 'd', 'a', 't'));

    MuxTrackSpec mt0{}, mt1{}, mta{}, mtd{};
    mt0.track_id = 1; mt0.handler_type = osv::fourcc('v', 'i', 'd', 'e'); mt0.handler_name = "VideoHandler";
    mt0.codec_fourcc = tr0->codec_fourcc; mt0.timescale = tr0->timescale; mt0.duration = tr0->duration;
    mt0.width = tr0->width; mt0.height = tr0->height;
    mt0.codec_config.assign(tr0->codec_config.data(), tr0->codec_config.data() + tr0->codec_config.size());

    mt1.track_id = 2; mt1.handler_type = osv::fourcc('v', 'i', 'd', 'e'); mt1.handler_name = "VideoHandler";
    mt1.codec_fourcc = tr1->codec_fourcc; mt1.timescale = tr1->timescale; mt1.duration = tr1->duration;
    mt1.width = tr1->width; mt1.height = tr1->height;
    mt1.codec_config.assign(tr1->codec_config.data(), tr1->codec_config.data() + tr1->codec_config.size());

    if (tra && !tra->samples.empty()) {
        mta.track_id = 3; mta.handler_type = osv::fourcc('s', 'o', 'u', 'n'); mta.handler_name = "SoundHandler";
        mta.codec_fourcc = osv::fourcc('m', 'p', '4', 'a'); mta.timescale = tra->timescale;
        mta.duration = tra->duration; mta.channels = tra->channel_count; mta.sample_rate = tra->sample_rate;
        mta.codec_config.assign(tra->codec_config.data(), tra->codec_config.data() + tra->codec_config.size());
    }

    mtd.track_id = tra ? 4 : 3;
    mtd.handler_type = osv::fourcc('m', 'e', 't', 'a'); mtd.handler_name = "CAM meta";
    mtd.codec_fourcc = osv::fourcc('d', 'j', 'm', 'd');
    mtd.timescale    = tr0->timescale;
    mtd.duration     = tr0->duration;

    size_t audio_cursor = 0;
    for (size_t i = 0; i < nframes; ++i) {
        // djmd sample
        mtd.offsets.push_back(w.buf.size());
        mtd.sizes.push_back(static_cast<uint32_t>(djmd_payloads[i].size()));
        mtd.durations.push_back(tr0->samples[i].duration);
        w.bytes(djmd_payloads[i].data(), djmd_payloads[i].size());

        // video 0 (slave)
        const auto& s0 = tr0->samples[i];
        mt0.offsets.push_back(w.buf.size());
        mt0.sizes.push_back(s0.size);
        mt0.durations.push_back(s0.duration);
        if (s0.is_sync) mt0.sync_1based.push_back(static_cast<uint32_t>(i + 1));
        w.bytes(b0.data() + s0.offset, s0.size);

        // video 1 (master)
        const auto& s1 = tr1->samples[i];
        mt1.offsets.push_back(w.buf.size());
        mt1.sizes.push_back(s1.size);
        mt1.durations.push_back(s1.duration);
        if (s1.is_sync) mt1.sync_1based.push_back(static_cast<uint32_t>(i + 1));
        w.bytes(b1.data() + s1.offset, s1.size);

        // Interleave audio packets up to this video frame's timestamp
        if (tra) {
            uint64_t frame_end_us = tr0->sample_pts_us(static_cast<uint32_t>(i)) +
                                    tr0->sample_dur_us(static_cast<uint32_t>(i));
            while (audio_cursor < tra->samples.size() &&
                   tra->sample_pts_us(static_cast<uint32_t>(audio_cursor)) <= frame_end_us) {
                const auto& sa = tra->samples[audio_cursor];
                mta.offsets.push_back(w.buf.size());
                mta.sizes.push_back(sa.size);
                mta.durations.push_back(sa.duration);
                w.bytes(ba.data() + sa.offset, sa.size);
                ++audio_cursor;
            }
        }
    }
    w.end_box(mdat);

    // 4. moov
    uint32_t movie_ts  = tr0->timescale;
    uint64_t movie_dur = tr0->duration;
    size_t moov = w.begin_box(osv::fourcc('m', 'o', 'o', 'v'));
    size_t mvhd = w.begin_fullbox(osv::fourcc('m', 'v', 'h', 'd'), 0, 0);
    w.u32(0); w.u32(0);
    w.u32(movie_ts);
    w.u32(static_cast<uint32_t>(movie_dur));
    w.u32(0x00010000u); w.u16(0x0100u); w.zeros(10);
    write_id_matrix(w); w.zeros(24);
    w.u32(tra ? 5 : 4);
    w.end_box(mvhd);

    write_trak(w, mt0, movie_ts, movie_dur);
    write_trak(w, mt1, movie_ts, movie_dur);
    if (tra && !mta.sizes.empty()) write_trak(w, mta, movie_ts, movie_dur);
    write_trak(w, mtd, movie_ts, movie_dur);
    w.end_box(moov);

    // 5. Trailing top-level 'camd' box (nested MP4 containing sample 0 + initial frames)
    uint64_t camd_off = w.buf.size();
    size_t camd       = w.begin_box(osv::fourcc('c', 'a', 'm', 'd'));
    size_t c_ftyp     = w.begin_box(osv::fourcc('f', 't', 'y', 'p'));
    w.u32(osv::fourcc('i', 's', 'o', 'm')); w.u32(512);
    w.u32(osv::fourcc('i', 's', 'o', 'm'));
    w.end_box(c_ftyp);
    size_t c_mdat = w.begin_box(osv::fourcc('m', 'd', 'a', 't'));
    size_t camd_n = nframes < 60 ? nframes : 60;
    for (size_t i = 0; i < camd_n; ++i) {
        w.bytes(djmd_payloads[i].data(), djmd_payloads[i].size());
    }
    w.end_box(c_mdat);
    w.end_box(camd);

    // Patch DJI index table entry for 'camd' inside the second 'free' box
    uint32_t camd_sz = static_cast<uint32_t>(w.buf.size() - camd_off);
    osv::write_be32(w.buf.data() + idx_table_pos + 0, osv::fourcc('c', 'a', 'm', 'd'));
    osv::write_be64(w.buf.data() + idx_table_pos + 4, camd_off + 8);
    osv::write_be32(w.buf.data() + idx_table_pos + 12, camd_sz - 8);

    FILE* fout = std::fopen(out_p, "wb");
    if (!fout) {
        std::fprintf(stderr, "Error writing '%s'\n", out_p);
        return 1;
    }
    std::fwrite(w.buf.data(), 1, w.buf.size(), fout);
    std::fclose(fout);
    std::printf("[osv_gen_sample] Muxed %s (%.2f MiB, %zu frames, dual %s + %s + djmd + camd)\n",
                out_p, double(w.buf.size()) / (1024.0 * 1024.0), nframes,
                tr0->codec_string.c_str(), tra ? "AAC" : "no-audio");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--render-raw") == 0) {
        return run_render_raw(argc, argv);
    }
    if (argc >= 2 && std::strcmp(argv[1], "--mux") == 0) {
        return run_mux(argc, argv);
    }
    std::fprintf(stderr,
                 "osv_gen_sample: synthetic 10-bit DJI Osmo 360 II .OSV generator\n"
                 "  --render-raw <lens0.yuv> <lens1.yuv> [--size 1024] [--frames 120] [--fps 30] [--dlogm 1]\n"
                 "  --mux <lens0.mp4> <lens1.mp4> <audio.mp4|none> <out.osv> [--fps 30] [--dlogm 1]\n");
    return 1;
}
