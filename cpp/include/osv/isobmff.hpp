// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 64-bit streaming ISOBMFF (.OSV / .LRF / .MP4) container parser & demuxer.
// Designed for HTTP Range-request playback of multi-gigabyte 8K60 10-bit files.

#pragma once

#include "osv/platform.hpp"

namespace osv {

enum class TrackKind : uint8_t {
    Unknown = 0,
    Video   = 1,
    Audio   = 2,
    Djmd    = 3,
    Dbgi    = 4,
};

enum class VideoLayout : uint8_t {
    Unknown         = 0,
    DualTrackOsv    = 1, // Two separate frame-locked fisheye tracks (Track 1 slave, Track 2 master)
    SideBySideLrf   = 2, // Single 2:1 side-by-side fisheye proxy track (.LRF)
    SingleEquirect  = 3, // Fallback: single standard equirectangular track
};

struct SampleEntry {
    uint64_t offset       = 0;
    uint32_t size         = 0;
    uint64_t dts          = 0; // in track timescale units
    uint64_t pts          = 0; // dts + ctts
    uint32_t duration     = 0;
    bool     is_sync      = false;
};

struct SttsEntry {
    uint32_t sample_count = 0;
    uint32_t sample_delta = 0;
};

struct CttsEntry {
    uint32_t sample_count  = 0;
    int32_t  sample_offset = 0;
};

struct StscEntry {
    uint32_t first_chunk      = 0;
    uint32_t samples_per_chunk = 0;
    uint32_t desc_index       = 0;
};

struct TrackInfo {
    uint32_t    track_id       = 0;
    TrackKind   kind           = TrackKind::Unknown;
    uint32_t    handler_type   = 0;
    uint32_t    codec_fourcc   = 0; // 'hvc1', 'hev1', 'avc1', 'mp4a', 'djmd'
    uint32_t    timescale      = 0;
    uint64_t    duration       = 0;
    uint32_t    width          = 0;
    uint32_t    height         = 0;
    uint32_t    channel_count  = 0;
    uint32_t    sample_rate    = 0;
    uint8_t     nal_len_size   = 4;
    uint8_t     bit_depth      = 8;
    uint8_t     hevc_profile   = 0; // 1 = Main, 2 = Main 10
    uint8_t     hevc_level_idc = 0;
    bool        is_spherical   = false;
    FixedStr<64> codec_string{};    // RFC 6381 codec string (e.g. "hvc1.2.4.L156.B0", "mp4a.40.2")
    FixedStr<64> handler_name{};

    // Raw decoder configuration record: hvcC, avcC, or AAC AudioSpecificConfig (from esds)
    Vec<uint8_t> codec_config{};

    // Expanded sample index for O(1) seek & byte-range planning
    Vec<SampleEntry> samples{};
    Vec<uint32_t>    sync_samples{}; // 0-based sample indices

    double duration_sec() const noexcept {
        return timescale > 0 ? static_cast<double>(duration) / static_cast<double>(timescale) : 0.0;
    }

    uint64_t sample_pts_us(uint32_t idx) const noexcept {
        if (idx >= samples.size() || timescale == 0) return 0;
        return (samples[idx].pts * 1000000ull) / timescale;
    }

    uint64_t sample_dur_us(uint32_t idx) const noexcept {
        if (idx >= samples.size() || timescale == 0) return 0;
        return (uint64_t(samples[idx].duration) * 1000000ull) / timescale;
    }

    // Binary search nearest sample index at or before pts_us
    uint32_t find_sample_at_us(uint64_t pts_us) const noexcept;
    // Find nearest sync sample index <= target_idx
    uint32_t find_sync_before(uint32_t target_idx) const noexcept;
};

struct DjiIndexEntry {
    uint32_t tag    = 0;
    uint64_t offset = 0;
    uint32_t size   = 0;
};

struct ByteRange {
    uint64_t offset = 0;
    uint64_t length = 0;
};

enum class DemuxPhase : uint8_t {
    NeedProbe   = 0, // Requesting initial bytes / top-level boxes
    NeedMoov    = 1, // Fetching moov (+ optional camd)
    NeedCamd    = 2, // Fetching camd payload if outside moov range
    NeedDjmd0   = 3, // Fetching first djmd sample if camd lacked calibration
    Ready       = 4, // All sample tables parsed, ready to stream playback
    Error       = 5,
};

// Streaming ISOBMFF / .OSV demuxer driven by pull-based byte ranges.
class OsvDemuxer {
public:
    void reset(uint64_t total_file_size) noexcept;

    // Ask the demuxer what byte range it needs next during initialization.
    // Returns false once phase == Ready or Error.
    bool next_init_request(ByteRange& out_range) const noexcept;

    // Feed a fetched byte range [file_offset, file_offset + data.size()) during init.
    // Returns true if accepted without fatal error.
    bool feed_init_chunk(uint64_t file_offset, ByteSpan data) noexcept;

    // Direct parse from a complete in-memory file (used by CLI & unit tests).
    bool parse_full_buffer(ByteSpan full_file) noexcept;

    DemuxPhase phase() const noexcept { return phase_; }
    const char* error_message() const noexcept { return error_.c_str(); }

    uint64_t file_size() const noexcept { return file_size_; }
    uint32_t movie_timescale() const noexcept { return movie_timescale_; }
    uint64_t movie_duration() const noexcept { return movie_duration_; }
    double   duration_sec() const noexcept {
        return movie_timescale_ > 0
                   ? static_cast<double>(movie_duration_) / static_cast<double>(movie_timescale_)
                   : 0.0;
    }

    VideoLayout layout() const noexcept { return layout_; }
    int32_t     video0_track_idx() const noexcept { return video0_idx_; }
    int32_t     video1_track_idx() const noexcept { return video1_idx_; }
    int32_t     audio_track_idx() const noexcept { return audio_idx_; }
    int32_t     djmd_track_idx() const noexcept { return djmd_idx_; }

    const Vec<TrackInfo>& tracks() const noexcept { return tracks_; }
    const TrackInfo* track(int32_t idx) const noexcept {
        return (idx >= 0 && static_cast<size_t>(idx) < tracks_.size()) ? &tracks_[static_cast<size_t>(idx)] : nullptr;
    }

    const Vec<DjiIndexEntry>& dji_index() const noexcept { return dji_index_; }
    bool     has_camd() const noexcept { return camd_size_ > 0; }
    uint64_t camd_offset() const noexcept { return camd_offset_; }
    uint64_t camd_size() const noexcept { return camd_size_; }
    ByteSpan camd_mdat_bytes() const noexcept { return {camd_mdat_.data(), camd_mdat_.size()}; }
    ByteSpan djmd0_bytes() const noexcept { return {djmd0_payload_.data(), djmd0_payload_.size()}; }

    // Plan a coalesced HTTP Range fetch covering [start_sample .. end_sample]
    // for video0, video1, aligned djmd, and aligned audio.
    bool plan_gop_range(uint32_t start_video_sample, uint32_t sample_count,
                        ByteRange& out_range,
                        uint32_t* out_audio_start = nullptr,
                        uint32_t* out_audio_count = nullptr) const noexcept;

    // Inspect an HVCC length-prefixed HEVC sample to check whether it actually starts
    // with an IRAP (IDR/CRA/BLA) picture (protects against Track 2 stss drift after drops).
    static bool is_hevc_irap_sample(ByteSpan sample_bytes, uint8_t nal_len_size) noexcept;

    // Format RFC 6381 codec string from raw hvcC or avcC payload
    static void format_hevc_codec_string(ByteSpan hvcc, uint32_t fourcc_tag,
                                         FixedStr<64>& out, uint8_t& out_bit_depth,
                                         uint8_t& out_profile, uint8_t& out_level,
                                         uint8_t& out_nal_len_size) noexcept;
    static void format_avc_codec_string(ByteSpan avcc, FixedStr<64>& out,
                                        uint8_t& out_nal_len_size) noexcept;

private:
    bool parse_moov(ByteSpan moov_payload) noexcept;
    bool parse_trak(ByteSpan trak_payload) noexcept;
    bool parse_stsd(ByteSpan stsd_payload, TrackInfo& tr) noexcept;
    bool parse_camd_box(ByteSpan camd_payload) noexcept;
    void parse_free_index_table(ByteSpan free_payload) noexcept;
    void classify_tracks() noexcept;
    void set_error(const char* msg) noexcept;

    DemuxPhase     phase_           = DemuxPhase::NeedProbe;
    FixedStr<128>  error_{};
    uint64_t       file_size_       = 0;
    uint64_t       probe_cursor_    = 0;
    uint64_t       moov_offset_     = 0;
    uint64_t       moov_size_       = 0;
    uint64_t       camd_offset_     = 0;
    uint64_t       camd_size_       = 0;
    bool           moov_parsed_     = false;
    bool           camd_parsed_     = false;

    uint32_t       movie_timescale_ = 0;
    uint64_t       movie_duration_  = 0;

    VideoLayout    layout_          = VideoLayout::Unknown;
    int32_t        video0_idx_      = -1;
    int32_t        video1_idx_      = -1;
    int32_t        audio_idx_       = -1;
    int32_t        djmd_idx_        = -1;

    Vec<TrackInfo>     tracks_{};
    Vec<DjiIndexEntry> dji_index_{};
    Vec<uint8_t>       camd_mdat_{};
    Vec<uint8_t>       djmd0_payload_{};
};

} // namespace osv
