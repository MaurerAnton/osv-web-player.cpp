// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Native C++ CLI tool to inspect DJI .OSV / .LRF containers, HEVC Main 10 codec
// strings, calibration slots, IMU telemetry, and streaming HTTP Range layout.

#include "osv/player_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

const char* layout_name(osv::VideoLayout l) {
    switch (l) {
        case osv::VideoLayout::DualTrackOsv:   return "Dual-Track .OSV (Slave + Master Fisheye)";
        case osv::VideoLayout::SideBySideLrf:  return "Side-by-Side .LRF Proxy";
        case osv::VideoLayout::SingleEquirect: return "Single-Track Equirectangular";
        default:                               return "Unknown";
    }
}

const char* schema_name(osv::CameraSchema s) {
    switch (s) {
        case osv::CameraSchema::Osmo360:   return "Osmo 360 (OQ101)";
        case osv::CameraSchema::Osmo360II: return "Osmo 360 II (OQ102)";
        case osv::CameraSchema::Avata360:  return "Avata 360";
        default:                           return "Unknown";
    }
}

const char* color_name(osv::ColorMode cm) {
    switch (cm) {
        case osv::ColorMode::Normal:    return "Normal (Rec.709)";
        case osv::ColorMode::DCinelike: return "D-Cinelike";
        case osv::ColorMode::DLog:      return "D-Log";
        case osv::ColorMode::HLG:       return "HLG (Rec.2100)";
        case osv::ColorMode::Vivid:     return "Vivid";
        case osv::ColorMode::DLogM:     return "D-Log M (10-bit)";
        case osv::ColorMode::DLog2:     return "D-Log 2";
        default:                        return "Custom/Unknown";
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: osv_probe <file.osv | file.lrf>\n");
        return 1;
    }

    FILE* f = std::fopen(argv[1], "rb");
    if (!f) {
        std::fprintf(stderr, "Error: cannot open '%s'\n", argv[1]);
        return 1;
    }
    std::fseek(f, 0, SEEK_END);
    long fsize = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (fsize <= 0) {
        std::fclose(f);
        std::fprintf(stderr, "Error: empty file\n");
        return 1;
    }

    osv::PlayerEngine engine;
    engine.reset(static_cast<uint64_t>(fsize));

    // Demonstrate genuine range-request initialization (never reading mdat!)
    uint64_t init_bytes_read = 0;
    uint32_t init_requests   = 0;
    osv::ByteRange req{};
    std::vector<uint8_t> chunk;
    while (engine.next_init_request(req)) {
        chunk.resize(static_cast<size_t>(req.length));
        std::fseek(f, static_cast<long>(req.offset), SEEK_SET);
        size_t got = std::fread(chunk.data(), 1, chunk.size(), f);
        if (got == 0) break;
        init_bytes_read += got;
        ++init_requests;
        if (!engine.feed_init_chunk(req.offset, osv::ByteSpan{chunk.data(), got})) {
            std::fprintf(stderr, "Demux error: %s\n", engine.error_message());
            std::fclose(f);
            return 2;
        }
    }

    if (!engine.is_ready()) {
        std::fprintf(stderr, "Error: file did not reach Ready phase (%s)\n", engine.error_message());
        std::fclose(f);
        return 2;
    }

    // Ingest first 10 djmd samples to verify IMU metadata
    const auto* dj = engine.demuxer().track(engine.demuxer().djmd_track_idx());
    if (dj) {
        size_t probe_n = dj->samples.size() < 10 ? dj->samples.size() : 10;
        for (size_t i = 0; i < probe_n; ++i) {
            const auto& se = dj->samples[i];
            chunk.resize(se.size);
            std::fseek(f, static_cast<long>(se.offset), SEEK_SET);
            if (std::fread(chunk.data(), 1, se.size, f) == se.size) {
                engine.ingest_djmd_sample(static_cast<uint32_t>(i), osv::ByteSpan{chunk.data(), se.size});
            }
        }
    }
    std::fclose(f);

    const auto& s = engine.summary();
    std::printf("=== osv_probe report: %s ===\n", argv[1]);
    std::printf("File size      : %.2f MiB (%ld bytes)\n", double(fsize) / (1024.0 * 1024.0), fsize);
    std::printf("Init Range I/O : %u requests, %.1f KiB read (%.2f%% of file)\n",
                init_requests, double(init_bytes_read) / 1024.0,
                100.0 * double(init_bytes_read) / double(fsize));
    std::printf("Layout         : %s\n", layout_name(s.layout));
    std::printf("Camera         : %s [%s] fw=%s proto=%s\n",
                s.product_name.empty() ? "(unknown)" : s.product_name.c_str(),
                schema_name(s.schema),
                s.firmware_version.empty() ? "-" : s.firmware_version.c_str(),
                s.proto_file_name.empty() ? "-" : s.proto_file_name.c_str());
    std::printf("Video          : %ux%u per lens, %u-bit, %.3f fps, %.3f s (%u frames, %u dropped)\n",
                s.video_width, s.video_height, s.bit_depth, s.nominal_fps,
                static_cast<double>(s.duration_us) * 1e-6,
                s.total_video_samples, s.dropped_frames);
    std::printf("Codec Track 0  : %s\n", s.video0_codec.c_str());
    if (!s.video1_codec.empty()) {
        std::printf("Codec Track 1  : %s\n", s.video1_codec.c_str());
    }
    if (!s.audio_codec.empty()) {
        std::printf("Audio          : %s, %u ch @ %u Hz (%u samples)\n",
                    s.audio_codec.c_str(), s.audio_channels, s.audio_sample_rate, s.total_audio_samples);
    }
    std::printf("Color Mode     : %s\n", color_name(s.color_mode));
    std::printf("Calibration    : %s (slot %u, camd=%s)\n",
                s.has_calibration ? "Embedded Kannala-Brandt 5-term" : "Nominal Fallback",
                s.calibration_slot, s.has_camd ? "yes" : "no");
    std::printf("Lens 0 (Slave) : fx=%.2f fy=%.2f cx=%.2f cy=%.2f k=[%.5f, %.5f, %.5f, %.5f, %.5f]\n",
                engine.lens0().fx, engine.lens0().fy, engine.lens0().cx, engine.lens0().cy,
                engine.lens0().k[0], engine.lens0().k[1], engine.lens0().k[2],
                engine.lens0().k[3], engine.lens0().k[4]);
    std::printf("Lens 1 (Master): fx=%.2f fy=%.2f cx=%.2f cy=%.2f k=[%.5f, %.5f, %.5f, %.5f, %.5f]\n",
                engine.lens1().fx, engine.lens1().fy, engine.lens1().cx, engine.lens1().cy,
                engine.lens1().k[0], engine.lens1().k[1], engine.lens1().k[2],
                engine.lens1().k[3], engine.lens1().k[4]);
    std::printf("IMU Samples    : %zu quaternions ingested from probe\n", engine.stabilizer().sample_count());
    return 0;
}
