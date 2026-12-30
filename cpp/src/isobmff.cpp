// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 64-bit streaming ISOBMFF (.OSV / .LRF / .MP4) container parser & demuxer.

#include "osv/isobmff.hpp"

namespace osv {

namespace {

struct BoxHeader {
    uint32_t type        = 0;
    uint64_t size        = 0;
    uint64_t header_size = 0;
};

bool read_box_header(ByteSpan data, size_t offset, BoxHeader& out) noexcept {
    if (offset + 8 > data.size()) return false;
    uint32_t size32 = read_be32(data.data() + offset);
    uint32_t type   = read_be32(data.data() + offset + 4);
    uint64_t sz     = size32;
    uint64_t hsz    = 8;
    if (size32 == 1) {
        if (offset + 16 > data.size()) return false;
        sz  = read_be64(data.data() + offset + 8);
        hsz = 16;
    } else if (size32 == 0) {
        sz = data.size() - offset;
    }
    if (sz < hsz) return false;
    out.type        = type;
    out.size        = sz;
    out.header_size = hsz;
    return true;
}

uint32_t bit_reverse_u32(uint32_t v) noexcept {
    uint32_t r = 0;
    for (int i = 0; i < 32; ++i) {
        r = (r << 1) | (v & 1u);
        v >>= 1;
    }
    return r;
}

// Parse MPEG-4 ESDS box to extract AAC AudioSpecificConfig (DecoderSpecificInfo tag 0x05)
bool parse_esds_audio_config(ByteSpan payload, Vec<uint8_t>& out_asc, uint8_t& out_aot) noexcept {
    if (payload.size() < 4) return false;
    size_t pos = 4; // skip FullBox version + flags
    while (pos + 2 < payload.size()) {
        uint8_t tag = payload[pos++];
        // Expandable size encoding (1..4 bytes)
        uint32_t len = 0;
        for (int i = 0; i < 4 && pos < payload.size(); ++i) {
            uint8_t b = payload[pos++];
            len = (len << 7) | (b & 0x7Fu);
            if ((b & 0x80u) == 0) break;
        }
        if (tag == 0x03) {
            // ES_Descriptor: ES_ID (2) + flags (1)
            if (pos + 3 > payload.size()) return false;
            uint8_t flags = payload[pos + 2];
            pos += 3;
            if (flags & 0x80u) pos += 2;
            if (flags & 0x40u) {
                if (pos < payload.size()) pos += 1 + payload[pos];
            }
            if (flags & 0x20u) pos += 2;
        } else if (tag == 0x04) {
            // DecoderConfigDescriptor: objectTypeIndication(1) + streamType(1) + buf(3) + max(4) + avg(4) = 13
            if (pos + 13 > payload.size()) return false;
            pos += 13;
        } else if (tag == 0x05) {
            // DecoderSpecificInfo = AudioSpecificConfig
            if (pos + len > payload.size() || len == 0) return false;
            out_asc.clear();
            out_asc.append_bytes(payload.data() + pos, len);
            out_aot = static_cast<uint8_t>((payload[pos] >> 3) & 0x1Fu);
            if (out_aot == 0) out_aot = 2; // AAC-LC fallback
            return true;
        } else {
            if (pos + len > payload.size()) return false;
            pos += len;
        }
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// TrackInfo search helpers
// ---------------------------------------------------------------------------

uint32_t TrackInfo::find_sample_at_us(uint64_t pts_us) const noexcept {
    if (samples.empty() || timescale == 0) return 0;
    uint64_t target_ticks = (pts_us * timescale) / 1000000ull;
    size_t lo = 0;
    size_t hi = samples.size();
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (samples[mid].pts <= target_ticks) lo = mid;
        else hi = mid;
    }
    return static_cast<uint32_t>(lo);
}

uint32_t TrackInfo::find_sync_before(uint32_t target_idx) const noexcept {
    if (sync_samples.empty()) return 0;
    size_t lo = 0;
    size_t hi = sync_samples.size();
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (sync_samples[mid] <= target_idx) lo = mid;
        else hi = mid;
    }
    return sync_samples[lo] <= target_idx ? sync_samples[lo] : 0;
}

// ---------------------------------------------------------------------------
// RFC 6381 Codec string formatters & HEVC NAL IRAP inspector
// ---------------------------------------------------------------------------

void OsvDemuxer::format_hevc_codec_string(ByteSpan hvcc, uint32_t fourcc_tag,
                                          FixedStr<64>& out, uint8_t& out_bit_depth,
                                          uint8_t& out_profile, uint8_t& out_level,
                                          uint8_t& out_nal_len_size) noexcept {
    out.clear();
    if (hvcc.size() < 23) {
        out.assign_cstr("hvc1.2.4.L153.B0");
        out_bit_depth    = 10;
        out_profile      = 2;
        out_level        = 153;
        out_nal_len_size = 4;
        return;
    }

    uint8_t b1            = hvcc[1];
    uint8_t profile_space = (b1 >> 6) & 0x03u;
    uint8_t tier_flag     = (b1 >> 5) & 0x01u;
    uint8_t profile_idc   = b1 & 0x1Fu;
    uint32_t compat_flags = read_be32(hvcc.data() + 2);
    uint8_t level_idc     = hvcc[12];
    uint8_t bit_luma      = static_cast<uint8_t>((hvcc[17] & 0x07u) + 8);
    uint8_t nal_len       = static_cast<uint8_t>((hvcc[21] & 0x03u) + 1);

    out_bit_depth    = bit_luma;
    out_profile      = profile_idc;
    out_level        = level_idc;
    out_nal_len_size = nal_len;

    out.append_cstr(fourcc_tag == fourcc('h', 'e', 'v', '1') ? "hev1." : "hvc1.");
    if (profile_space == 1) out.append_char('A');
    else if (profile_space == 2) out.append_char('B');
    else if (profile_space == 3) out.append_char('C');
    out.append_uint(profile_idc);

    // ISO/IEC 14496-15 Annex E.3: bit-reversed 32-bit compatibility mask in hex
    out.append_char('.');
    out.append_hex_upper(bit_reverse_u32(compat_flags), false);

    out.append_char('.');
    out.append_char(tier_flag ? 'H' : 'L');
    out.append_uint(level_idc);

    // Trailing zero constraint bytes omitted per RFC 6381 / ISO 14496-15;
    // keep a single ".0" if all 6 constraint bytes are zero (e.g. Osmo 360 II H186)
    // so strict WebCodecs / MSE parsers always accept the codec string.
    int last_nz = 0;
    for (int i = 5; i >= 0; --i) {
        if (hvcc[6 + i] != 0) {
            last_nz = i;
            break;
        }
    }
    for (int i = 0; i <= last_nz; ++i) {
        out.append_char('.');
        out.append_hex_upper(hvcc[6 + i], false);
    }
}

void OsvDemuxer::format_avc_codec_string(ByteSpan avcc, FixedStr<64>& out,
                                         uint8_t& out_nal_len_size) noexcept {
    out.clear();
    if (avcc.size() < 5) {
        out.assign_cstr("avc1.64002A");
        out_nal_len_size = 4;
        return;
    }
    out_nal_len_size = static_cast<uint8_t>((avcc[4] & 0x03u) + 1);
    out.append_cstr("avc1.");
    out.append_hex_upper(avcc[1], true);
    out.append_hex_upper(avcc[2], true);
    out.append_hex_upper(avcc[3], true);
}

bool OsvDemuxer::is_hevc_irap_sample(ByteSpan sample_bytes, uint8_t nal_len_size) noexcept {
    if (nal_len_size < 1 || nal_len_size > 4) nal_len_size = 4;
    size_t pos = 0;
    while (pos + nal_len_size + 2 <= sample_bytes.size()) {
        uint32_t nlen = 0;
        for (uint8_t i = 0; i < nal_len_size; ++i) {
            nlen = (nlen << 8) | sample_bytes[pos + i];
        }
        pos += nal_len_size;
        if (nlen < 2) break;
        uint8_t nal_type = static_cast<uint8_t>((sample_bytes[pos] >> 1) & 0x3Fu);
        // HEVC IRAP pictures: BLA_W_LP(16) .. CRA_NUT(21) (IDR_W_RADL=19, IDR_N_LP=20, CRA=21)
        if (nal_type >= 16 && nal_type <= 21) return true;
        // Stop at the first non-IRAP VCL slice NAL (0..15, 22..31)
        if (nal_type < 32) return false;
        if (pos + nlen > sample_bytes.size()) break;
        pos += nlen;
    }
    return false;
}

// ---------------------------------------------------------------------------
// OsvDemuxer lifecycle & streaming init state machine
// ---------------------------------------------------------------------------

void OsvDemuxer::reset(uint64_t total_file_size) noexcept {
    phase_           = DemuxPhase::NeedProbe;
    error_.clear();
    file_size_       = total_file_size;
    probe_cursor_    = 0;
    moov_offset_     = 0;
    moov_size_       = 0;
    camd_offset_     = 0;
    camd_size_       = 0;
    moov_parsed_     = false;
    camd_parsed_     = false;
    movie_timescale_ = 0;
    movie_duration_  = 0;
    layout_          = VideoLayout::Unknown;
    video0_idx_      = -1;
    video1_idx_      = -1;
    audio_idx_       = -1;
    djmd_idx_        = -1;
    tracks_.clear();
    dji_index_.clear();
    camd_mdat_.clear();
    djmd0_payload_.clear();
}

void OsvDemuxer::set_error(const char* msg) noexcept {
    phase_ = DemuxPhase::Error;
    error_.assign_cstr(msg);
}

bool OsvDemuxer::next_init_request(ByteRange& out_range) const noexcept {
    constexpr uint64_t kProbeChunk = 65536; // 64 KiB
    switch (phase_) {
        case DemuxPhase::NeedProbe: {
            if (probe_cursor_ >= file_size_) return false;
            uint64_t rem = file_size_ - probe_cursor_;
            // After skipping 'mdat' on a large recording (e.g. 50 GB 8K60 clip), the remaining
            // tail holds 'moov' (+ optional 'camd'). If <= 32 MiB, fetch it in one Range request
            // to eliminate an extra round-trip and avoid re-downloading the first 64 KiB.
            if (probe_cursor_ > 0 && rem <= (32ull * 1024ull * 1024ull)) {
                out_range = {probe_cursor_, rem};
            } else {
                out_range = {probe_cursor_, rem < kProbeChunk ? rem : kProbeChunk};
            }
            return true;
        }
        case DemuxPhase::NeedMoov: {
            if (moov_size_ == 0 || moov_offset_ >= file_size_) return false;
            // Coalesce moov + camd into one HTTP Range fetch if camd follows immediately
            // and combined size is reasonable (<= 32 MiB)
            uint64_t end = moov_offset_ + moov_size_;
            if (camd_size_ > 0 && camd_offset_ == end &&
                (moov_size_ + camd_size_) <= (32ull * 1024ull * 1024ull)) {
                end = camd_offset_ + camd_size_;
            } else if (camd_size_ == 0 && end < file_size_ &&
                       (file_size_ - moov_offset_) <= (8ull * 1024ull * 1024ull)) {
                // Grab trailing camd along with moov in one round-trip
                end = file_size_;
            }
            if (end > file_size_) end = file_size_;
            out_range = {moov_offset_, end - moov_offset_};
            return true;
        }
        case DemuxPhase::NeedCamd: {
            if (camd_size_ == 0 || camd_offset_ >= file_size_) return false;
            // First 512 KiB of camd always covers ftyp + mdat header + sample 0 ClipMeta + StreamMeta
            uint64_t cap = math::min_val<uint64_t>(camd_size_, 512ull * 1024ull);
            out_range = {camd_offset_, cap};
            return true;
        }
        case DemuxPhase::NeedDjmd0: {
            const TrackInfo* dj = track(djmd_idx_);
            if (!dj || dj->samples.empty()) return false;
            out_range = {dj->samples[0].offset, dj->samples[0].size};
            return true;
        }
        case DemuxPhase::Ready:
        case DemuxPhase::Error:
            return false;
    }
    return false;
}

void OsvDemuxer::parse_free_index_table(ByteSpan free_payload) noexcept {
    // DJI places a 16-byte entry index table inside the second top-level 'free' box:
    //   [tag:4][offset:u64_be][size:u32_be] for covr, snal, camd.
    if (free_payload.size() < 16) return;
    size_t max_entries = math::min_val<size_t>(free_payload.size() / 16, 16);
    for (size_t i = 0; i < max_entries; ++i) {
        const uint8_t* p = free_payload.data() + i * 16;
        uint32_t tag = read_be32(p);
        uint64_t off = read_be64(p + 4);
        uint32_t sz  = read_be32(p + 12);
        if (tag == fourcc('c', 'o', 'v', 'r') ||
            tag == fourcc('s', 'n', 'a', 'l') ||
            tag == fourcc('c', 'a', 'm', 'd')) {
            if (off < file_size_ && sz > 0) {
                dji_index_.push_back({tag, off, sz});
            }
        }
    }
}

bool OsvDemuxer::feed_init_chunk(uint64_t file_offset, ByteSpan data) noexcept {
    if (phase_ == DemuxPhase::Ready || phase_ == DemuxPhase::Error) return phase_ == DemuxPhase::Ready;
    if (data.empty()) {
        set_error("Empty chunk delivered to ISOBMFF demuxer");
        return false;
    }

    auto contains = [&](uint64_t off, uint64_t sz) -> bool {
        return off >= file_offset && (off + sz) <= (file_offset + data.size());
    };

    if (phase_ == DemuxPhase::NeedProbe) {
        // Walk top-level boxes inside the delivered probe buffer
        uint64_t cursor = probe_cursor_;
        while (cursor >= file_offset && cursor + 8 <= file_offset + data.size()) {
            size_t rel = static_cast<size_t>(cursor - file_offset);
            BoxHeader bh{};
            if (!read_box_header(data, rel, bh)) {
                set_error("Corrupt top-level ISOBMFF box header");
                return false;
            }
            if (bh.size == 0) bh.size = file_size_ - cursor;
            if (cursor + bh.size > file_size_) {
                bh.size = file_size_ - cursor;
            }

            if (bh.type == fourcc('f', 'r', 'e', 'e') && bh.size >= 32 && bh.size <= 16384) {
                if (contains(cursor + bh.header_size, bh.size - bh.header_size)) {
                    size_t p_rel = static_cast<size_t>(cursor + bh.header_size - file_offset);
                    parse_free_index_table(data.subspan(p_rel, static_cast<size_t>(bh.size - bh.header_size)));
                }
            } else if (bh.type == fourcc('m', 'o', 'o', 'v')) {
                moov_offset_ = cursor;
                moov_size_   = bh.size;
                if (contains(cursor, bh.size)) {
                    size_t p_rel = static_cast<size_t>(cursor + bh.header_size - file_offset);
                    if (!parse_moov(data.subspan(p_rel, static_cast<size_t>(bh.size - bh.header_size)))) {
                        return false;
                    }
                    moov_parsed_ = true;
                }
            } else if (bh.type == fourcc('c', 'a', 'm', 'd')) {
                camd_offset_ = cursor;
                camd_size_   = bh.size;
                if (contains(cursor + bh.header_size, math::min_val<uint64_t>(bh.size - bh.header_size, 512 * 1024))) {
                    size_t p_rel = static_cast<size_t>(cursor + bh.header_size - file_offset);
                    size_t avail = static_cast<size_t>(
                        math::min_val<uint64_t>(bh.size - bh.header_size,
                                                (file_offset + data.size()) - (cursor + bh.header_size)));
                    parse_camd_box(data.subspan(p_rel, avail));
                    camd_parsed_ = true;
                }
            }

            cursor += bh.size;
            if (bh.size == 0) break;
        }
        probe_cursor_ = cursor;

        if (moov_offset_ > 0 && !moov_parsed_) {
            phase_ = DemuxPhase::NeedMoov;
            return true;
        }
        if (moov_parsed_) {
            if (camd_size_ > 0 && !camd_parsed_) {
                phase_ = DemuxPhase::NeedCamd;
            } else if (!camd_parsed_ && djmd_idx_ >= 0 && track(djmd_idx_) && !track(djmd_idx_)->samples.empty()) {
                phase_ = DemuxPhase::NeedDjmd0;
            } else {
                phase_ = DemuxPhase::Ready;
            }
            return true;
        }
        if (probe_cursor_ >= file_size_) {
            set_error("No 'moov' atom found in OSV/MP4 container");
            return false;
        }
        return true;
    }

    if (phase_ == DemuxPhase::NeedMoov) {
        if (!contains(moov_offset_, moov_size_)) {
            set_error("Fetched chunk did not cover complete 'moov' box");
            return false;
        }
        size_t rel = static_cast<size_t>(moov_offset_ - file_offset);
        BoxHeader bh{};
        if (!read_box_header(data, rel, bh) || bh.type != fourcc('m', 'o', 'o', 'v')) {
            set_error("Expected 'moov' box at computed offset");
            return false;
        }
        if (!parse_moov(data.subspan(rel + static_cast<size_t>(bh.header_size),
                                     static_cast<size_t>(bh.size - bh.header_size)))) {
            return false;
        }
        moov_parsed_ = true;

        // Check if 'camd' immediately follows 'moov' inside this same buffer!
        uint64_t after_moov = moov_offset_ + moov_size_;
        if (after_moov + 8 <= file_offset + data.size()) {
            size_t c_rel = static_cast<size_t>(after_moov - file_offset);
            BoxHeader cbh{};
            if (read_box_header(data, c_rel, cbh) && cbh.type == fourcc('c', 'a', 'm', 'd')) {
                camd_offset_ = after_moov;
                camd_size_   = cbh.size;
                size_t avail = static_cast<size_t>(
                    math::min_val<uint64_t>(cbh.size - cbh.header_size,
                                            (file_offset + data.size()) - (after_moov + cbh.header_size)));
                if (parse_camd_box(data.subspan(c_rel + static_cast<size_t>(cbh.header_size), avail))) {
                    camd_parsed_ = true;
                }
            }
        }

        if (camd_parsed_) {
            phase_ = DemuxPhase::Ready;
        } else if (camd_size_ > 0) {
            phase_ = DemuxPhase::NeedCamd;
        } else if (djmd_idx_ >= 0 && track(djmd_idx_) && !track(djmd_idx_)->samples.empty()) {
            phase_ = DemuxPhase::NeedDjmd0;
        } else {
            phase_ = DemuxPhase::Ready;
        }
        return true;
    }

    if (phase_ == DemuxPhase::NeedCamd) {
        if (file_offset <= camd_offset_ && file_offset + data.size() >= camd_offset_ + 16) {
            size_t rel = static_cast<size_t>(camd_offset_ - file_offset);
            BoxHeader cbh{};
            if (read_box_header(data, rel, cbh) && cbh.type == fourcc('c', 'a', 'm', 'd')) {
                size_t avail = data.size() - rel - static_cast<size_t>(cbh.header_size);
                parse_camd_box(data.subspan(rel + static_cast<size_t>(cbh.header_size), avail));
            }
        }
        camd_parsed_ = true;
        if (camd_mdat_.empty() && djmd_idx_ >= 0 && track(djmd_idx_) && !track(djmd_idx_)->samples.empty()) {
            phase_ = DemuxPhase::NeedDjmd0;
        } else {
            phase_ = DemuxPhase::Ready;
        }
        return true;
    }

    if (phase_ == DemuxPhase::NeedDjmd0) {
        const TrackInfo* dj = track(djmd_idx_);
        if (dj && !dj->samples.empty() && contains(dj->samples[0].offset, dj->samples[0].size)) {
            size_t rel = static_cast<size_t>(dj->samples[0].offset - file_offset);
            djmd0_payload_.clear();
            djmd0_payload_.append_bytes(data.data() + rel, dj->samples[0].size);
        }
        phase_ = DemuxPhase::Ready;
        return true;
    }

    return true;
}

bool OsvDemuxer::parse_full_buffer(ByteSpan full_file) noexcept {
    reset(full_file.size());
    int guard = 0;
    while (phase_ != DemuxPhase::Ready && phase_ != DemuxPhase::Error && guard++ < 32) {
        ByteRange req{};
        if (!next_init_request(req)) break;
        if (req.offset >= full_file.size()) {
            set_error("Init request out of bounds");
            return false;
        }
        size_t avail = static_cast<size_t>(
            math::min_val<uint64_t>(req.length, full_file.size() - req.offset));
        if (!feed_init_chunk(req.offset, full_file.subspan(static_cast<size_t>(req.offset), avail))) {
            return false;
        }
    }
    return phase_ == DemuxPhase::Ready;
}

// ---------------------------------------------------------------------------
// Nested box parsers: moov, trak, stsd, camd
// ---------------------------------------------------------------------------

bool OsvDemuxer::parse_camd_box(ByteSpan camd_payload) noexcept {
    // camd is a nested MP4 (ftyp, free, mdat, moov). Locate its 'mdat' payload.
    size_t pos = 0;
    while (pos + 8 <= camd_payload.size()) {
        BoxHeader bh{};
        if (!read_box_header(camd_payload, pos, bh)) break;
        if (bh.type == fourcc('m', 'd', 'a', 't')) {
            size_t p_off = pos + static_cast<size_t>(bh.header_size);
            size_t p_len = static_cast<size_t>(
                math::min_val<uint64_t>(bh.size - bh.header_size, camd_payload.size() - p_off));
            // Keep up to 256 KiB (first header + config + calibration fit in < 16 KiB)
            size_t keep = math::min_val<size_t>(p_len, 256 * 1024);
            camd_mdat_.clear();
            camd_mdat_.append_bytes(camd_payload.data() + p_off, keep);
            return !camd_mdat_.empty();
        }
        if (pos + bh.size > camd_payload.size()) break;
        pos += static_cast<size_t>(bh.size);
    }
    return false;
}

bool OsvDemuxer::parse_moov(ByteSpan moov_payload) noexcept {
    size_t pos = 0;
    while (pos + 8 <= moov_payload.size()) {
        BoxHeader bh{};
        if (!read_box_header(moov_payload, pos, bh)) break;
        if (pos + bh.size > moov_payload.size()) break;
        ByteSpan body = moov_payload.subspan(pos + static_cast<size_t>(bh.header_size),
                                             static_cast<size_t>(bh.size - bh.header_size));

        if (bh.type == fourcc('m', 'v', 'h', 'd')) {
            if (body.size() >= 20) {
                uint8_t ver = body[0];
                if (ver == 0 && body.size() >= 20) {
                    movie_timescale_ = read_be32(body.data() + 12);
                    movie_duration_  = read_be32(body.data() + 16);
                } else if (ver == 1 && body.size() >= 32) {
                    movie_timescale_ = read_be32(body.data() + 20);
                    movie_duration_  = read_be64(body.data() + 24);
                }
            }
        } else if (bh.type == fourcc('t', 'r', 'a', 'k')) {
            parse_trak(body);
        }

        pos += static_cast<size_t>(bh.size);
    }

    classify_tracks();
    if (video0_idx_ < 0 && audio_idx_ < 0) {
        set_error("No playable video or audio track found in container");
        return false;
    }
    return true;
}

bool OsvDemuxer::parse_stsd(ByteSpan stsd_payload, TrackInfo& tr) noexcept {
    if (stsd_payload.size() < 8) return false;
    uint32_t entry_count = read_be32(stsd_payload.data() + 4);
    if (entry_count == 0) return false;

    size_t pos = 8;
    BoxHeader eh{};
    if (!read_box_header(stsd_payload, pos, eh) || pos + eh.size > stsd_payload.size()) return false;
    tr.codec_fourcc = eh.type;
    ByteSpan entry  = stsd_payload.subspan(pos + static_cast<size_t>(eh.header_size),
                                           static_cast<size_t>(eh.size - eh.header_size));

    if (eh.type == fourcc('h', 'v', 'c', '1') || eh.type == fourcc('h', 'e', 'v', '1') ||
        eh.type == fourcc('a', 'v', 'c', '1') || eh.type == fourcc('a', 'v', 'c', '3')) {
        // VisualSampleEntry fixed payload is 78 bytes (6 reserved + 2 data_ref + 16 + width(2) + height(2) + 50)
        if (entry.size() >= 78) {
            uint16_t w = read_be16(entry.data() + 24);
            uint16_t h = read_be16(entry.data() + 26);
            if (w > 0) tr.width = w;
            if (h > 0) tr.height = h;

            size_t sub = 78;
            while (sub + 8 <= entry.size()) {
                BoxHeader sh{};
                if (!read_box_header(entry, sub, sh) || sub + sh.size > entry.size()) break;
                ByteSpan sbody = entry.subspan(sub + static_cast<size_t>(sh.header_size),
                                               static_cast<size_t>(sh.size - sh.header_size));
                if (sh.type == fourcc('h', 'v', 'c', 'C')) {
                    tr.codec_config.clear();
                    tr.codec_config.append_bytes(sbody.data(), sbody.size());
                    format_hevc_codec_string(sbody, eh.type, tr.codec_string, tr.bit_depth,
                                             tr.hevc_profile, tr.hevc_level_idc, tr.nal_len_size);
                } else if (sh.type == fourcc('a', 'v', 'c', 'C')) {
                    tr.codec_config.clear();
                    tr.codec_config.append_bytes(sbody.data(), sbody.size());
                    format_avc_codec_string(sbody, tr.codec_string, tr.nal_len_size);
                    tr.bit_depth = 8;
                } else if (sh.type == fourcc('s', 'v', '3', 'd') || sh.type == fourcc('s', 't', '3', 'd')) {
                    tr.is_spherical = true;
                }
                sub += static_cast<size_t>(sh.size);
            }
        }
    } else if (eh.type == fourcc('m', 'p', '4', 'a')) {
        // AudioSampleEntry fixed payload is 28 bytes (or more for QuickTime v1/v2)
        if (entry.size() >= 28) {
            uint16_t version = read_be16(entry.data() + 8);
            tr.channel_count = read_be16(entry.data() + 16);
            tr.sample_rate   = read_be32(entry.data() + 24) >> 16;
            size_t sub       = 28;
            if (version == 1) sub = 44;
            else if (version == 2) sub = 64;

            uint8_t aot = 2; // AAC-LC default
            while (sub + 8 <= entry.size()) {
                BoxHeader sh{};
                if (!read_box_header(entry, sub, sh) || sub + sh.size > entry.size()) break;
                ByteSpan sbody = entry.subspan(sub + static_cast<size_t>(sh.header_size),
                                               static_cast<size_t>(sh.size - sh.header_size));
                if (sh.type == fourcc('e', 's', 'd', 's')) {
                    parse_esds_audio_config(sbody, tr.codec_config, aot);
                }
                sub += static_cast<size_t>(sh.size);
            }
            tr.codec_string.clear();
            tr.codec_string.append_cstr("mp4a.40.");
            tr.codec_string.append_uint(aot);
        }
    }
    return true;
}

bool OsvDemuxer::parse_trak(ByteSpan trak_payload) noexcept {
    TrackInfo tr{};
    Vec<SttsEntry> stts;
    Vec<CttsEntry> ctts;
    Vec<StscEntry> stsc;
    Vec<uint32_t>  stsz;
    Vec<uint64_t>  chunk_offsets;
    uint32_t       uniform_sample_size = 0;
    uint32_t       sample_count        = 0;

    auto walk_boxes = [&](auto& self, ByteSpan container) -> void {
        size_t pos = 0;
        while (pos + 8 <= container.size()) {
            BoxHeader bh{};
            if (!read_box_header(container, pos, bh) || pos + bh.size > container.size()) break;
            ByteSpan body = container.subspan(pos + static_cast<size_t>(bh.header_size),
                                              static_cast<size_t>(bh.size - bh.header_size));

            switch (bh.type) {
                case fourcc('t', 'k', 'h', 'd'): {
                    if (body.size() >= 84) {
                        uint8_t ver = body[0];
                        if (ver == 0 && body.size() >= 84) {
                            tr.track_id = read_be32(body.data() + 12);
                            uint32_t w  = read_be32(body.data() + 76) >> 16;
                            uint32_t h  = read_be32(body.data() + 80) >> 16;
                            if (tr.width == 0 && w > 0) tr.width = w;
                            if (tr.height == 0 && h > 0) tr.height = h;
                        } else if (ver == 1 && body.size() >= 96) {
                            tr.track_id = read_be32(body.data() + 20);
                            uint32_t w  = read_be32(body.data() + 88) >> 16;
                            uint32_t h  = read_be32(body.data() + 92) >> 16;
                            if (tr.width == 0 && w > 0) tr.width = w;
                            if (tr.height == 0 && h > 0) tr.height = h;
                        }
                    }
                    break;
                }
                case fourcc('m', 'd', 'i', 'a'):
                case fourcc('m', 'i', 'n', 'f'):
                case fourcc('s', 't', 'b', 'l'):
                    self(self, body);
                    break;
                case fourcc('m', 'd', 'h', 'd'): {
                    if (body.size() >= 20) {
                        uint8_t ver = body[0];
                        if (ver == 0) {
                            tr.timescale = read_be32(body.data() + 12);
                            tr.duration  = read_be32(body.data() + 16);
                        } else if (ver == 1 && body.size() >= 32) {
                            tr.timescale = read_be32(body.data() + 20);
                            tr.duration  = read_be64(body.data() + 24);
                        }
                    }
                    break;
                }
                case fourcc('h', 'd', 'l', 'r'): {
                    if (body.size() >= 24) {
                        tr.handler_type = read_be32(body.data() + 8);
                        if (body.size() > 24) {
                            const char* name_p = reinterpret_cast<const char*>(body.data() + 24);
                            size_t max_n       = body.size() - 24;
                            size_t n           = 0;
                            while (n < max_n && name_p[n] != '\0') ++n;
                            tr.handler_name.assign(name_p, n);
                        }
                    }
                    break;
                }
                case fourcc('s', 't', 's', 'd'):
                    parse_stsd(body, tr);
                    break;
                case fourcc('s', 't', 't', 's'): {
                    if (body.size() >= 8) {
                        uint32_t cnt = read_be32(body.data() + 4);
                        size_t avail = (body.size() - 8) / 8;
                        if (cnt > avail) cnt = static_cast<uint32_t>(avail);
                        stts.reserve(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint8_t* p = body.data() + 8 + i * 8;
                            stts.push_back({read_be32(p), read_be32(p + 4)});
                        }
                    }
                    break;
                }
                case fourcc('c', 't', 't', 's'): {
                    if (body.size() >= 8) {
                        uint32_t cnt = read_be32(body.data() + 4);
                        size_t avail = (body.size() - 8) / 8;
                        if (cnt > avail) cnt = static_cast<uint32_t>(avail);
                        ctts.reserve(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint8_t* p = body.data() + 8 + i * 8;
                            ctts.push_back({read_be32(p), read_be_i32(p + 4)});
                        }
                    }
                    break;
                }
                case fourcc('s', 't', 's', 'c'): {
                    if (body.size() >= 8) {
                        uint32_t cnt = read_be32(body.data() + 4);
                        size_t avail = (body.size() - 8) / 12;
                        if (cnt > avail) cnt = static_cast<uint32_t>(avail);
                        stsc.reserve(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint8_t* p = body.data() + 8 + i * 12;
                            stsc.push_back({read_be32(p), read_be32(p + 4), read_be32(p + 8)});
                        }
                    }
                    break;
                }
                case fourcc('s', 't', 's', 'z'): {
                    if (body.size() >= 12) {
                        uniform_sample_size = read_be32(body.data() + 4);
                        sample_count        = read_be32(body.data() + 8);
                        if (uniform_sample_size == 0) {
                            size_t avail = (body.size() - 12) / 4;
                            if (sample_count > avail) sample_count = static_cast<uint32_t>(avail);
                            stsz.reserve(sample_count);
                            for (uint32_t i = 0; i < sample_count; ++i) {
                                stsz.push_back(read_be32(body.data() + 12 + i * 4));
                            }
                        }
                    }
                    break;
                }
                case fourcc('s', 't', 'c', 'o'): {
                    if (body.size() >= 8) {
                        uint32_t cnt = read_be32(body.data() + 4);
                        size_t avail = (body.size() - 8) / 4;
                        if (cnt > avail) cnt = static_cast<uint32_t>(avail);
                        chunk_offsets.reserve(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            chunk_offsets.push_back(read_be32(body.data() + 8 + i * 4));
                        }
                    }
                    break;
                }
                case fourcc('c', 'o', '6', '4'): {
                    if (body.size() >= 8) {
                        uint32_t cnt = read_be32(body.data() + 4);
                        size_t avail = (body.size() - 8) / 8;
                        if (cnt > avail) cnt = static_cast<uint32_t>(avail);
                        chunk_offsets.reserve(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            chunk_offsets.push_back(read_be64(body.data() + 8 + i * 8));
                        }
                    }
                    break;
                }
                case fourcc('s', 't', 's', 's'): {
                    if (body.size() >= 8) {
                        uint32_t cnt = read_be32(body.data() + 4);
                        size_t avail = (body.size() - 8) / 4;
                        if (cnt > avail) cnt = static_cast<uint32_t>(avail);
                        tr.sync_samples.reserve(cnt);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            uint32_t one_based = read_be32(body.data() + 8 + i * 4);
                            if (one_based > 0) tr.sync_samples.push_back(one_based - 1);
                        }
                    }
                    break;
                }
                case fourcc('u', 'u', 'i', 'd'): {
                    // Google GSpherical V1 UUID: ffcc8263-f855-4a93-8814-587a02521fdd
                    if (body.size() >= 16 && body[0] == 0xFF && body[1] == 0xCC &&
                        body[2] == 0x82 && body[3] == 0x63) {
                        tr.is_spherical = true;
                    }
                    break;
                }
                default:
                    break;
            }
            pos += static_cast<size_t>(bh.size);
        }
    };

    walk_boxes(walk_boxes, trak_payload);

    // Classify track kind
    if (tr.handler_type == fourcc('v', 'i', 'd', 'e')) {
        tr.kind = TrackKind::Video;
    } else if (tr.handler_type == fourcc('s', 'o', 'u', 'n')) {
        tr.kind = TrackKind::Audio;
    } else if (tr.codec_fourcc == fourcc('d', 'j', 'm', 'd') ||
               str_contains_ci(tr.handler_name.c_str(), "CAM meta")) {
        tr.kind = TrackKind::Djmd;
    } else if (tr.codec_fourcc == fourcc('d', 'b', 'g', 'i') ||
               str_contains_ci(tr.handler_name.c_str(), "CAM dbgi")) {
        tr.kind = TrackKind::Dbgi;
    }

    // Ignore ISP debug tracks to save RAM on multi-hour clips
    if (tr.kind == TrackKind::Dbgi) {
        tracks_.push_back(static_cast<TrackInfo&&>(tr));
        return true;
    }

    // Build flat sample table (offset, size, dts, pts, duration, is_sync)
    if (sample_count > 0 && !chunk_offsets.empty() && !stsc.empty()) {
        tr.samples.resize(sample_count);

        // 1. Offsets & sizes via stsc + stco/co64 + stsz
        uint32_t s_idx = 0;
        for (size_t c = 0; c < chunk_offsets.size() && s_idx < sample_count; ++c) {
            uint32_t chunk_1based = static_cast<uint32_t>(c + 1);
            // Active stsc entry for this chunk
            uint32_t spc = stsc[0].samples_per_chunk;
            for (size_t e = 0; e < stsc.size(); ++e) {
                if (stsc[e].first_chunk <= chunk_1based) spc = stsc[e].samples_per_chunk;
                else break;
            }
            uint64_t off = chunk_offsets[c];
            for (uint32_t k = 0; k < spc && s_idx < sample_count; ++k, ++s_idx) {
                uint32_t sz = (uniform_sample_size > 0) ? uniform_sample_size : stsz[s_idx];
                tr.samples[s_idx].offset = off;
                tr.samples[s_idx].size   = sz;
                off += sz;
            }
        }

        // 2. Decoding timestamps & durations via stts
        uint64_t cur_dts = 0;
        uint32_t t_idx   = 0;
        for (size_t i = 0; i < stts.size() && t_idx < sample_count; ++i) {
            for (uint32_t k = 0; k < stts[i].sample_count && t_idx < sample_count; ++k, ++t_idx) {
                tr.samples[t_idx].dts      = cur_dts;
                tr.samples[t_idx].pts      = cur_dts;
                tr.samples[t_idx].duration = stts[i].sample_delta;
                cur_dts += stts[i].sample_delta;
            }
        }

        // 3. Presentation timestamps via ctts (if present)
        if (!ctts.empty()) {
            uint32_t c_idx = 0;
            for (size_t i = 0; i < ctts.size() && c_idx < sample_count; ++i) {
                for (uint32_t k = 0; k < ctts[i].sample_count && c_idx < sample_count; ++k, ++c_idx) {
                    int64_t pts = static_cast<int64_t>(tr.samples[c_idx].dts) + ctts[i].sample_offset;
                    tr.samples[c_idx].pts = pts > 0 ? static_cast<uint64_t>(pts) : 0;
                }
            }
        }

        // 4. Sync flags
        if (tr.sync_samples.empty()) {
            for (uint32_t i = 0; i < sample_count; ++i) tr.samples[i].is_sync = true;
        } else {
            for (size_t i = 0; i < tr.sync_samples.size(); ++i) {
                uint32_t idx = tr.sync_samples[i];
                if (idx < sample_count) tr.samples[idx].is_sync = true;
            }
        }
    }

    tracks_.push_back(static_cast<TrackInfo&&>(tr));
    return true;
}

void OsvDemuxer::classify_tracks() noexcept {
    video0_idx_ = -1;
    video1_idx_ = -1;
    audio_idx_  = -1;
    djmd_idx_   = -1;

    uint64_t best_djmd_bytes = 0;

    for (size_t i = 0; i < tracks_.size(); ++i) {
        const TrackInfo& tr = tracks_[i];
        if (tr.kind == TrackKind::Video && !tr.samples.empty()) {
            // Skip MJPEG attached_pic thumbnails (1 sample)
            if (tr.samples.size() <= 1 &&
                (tr.codec_fourcc == fourcc('j', 'p', 'e', 'g') || tr.codec_fourcc == fourcc('m', 'j', 'p', 'a'))) {
                continue;
            }
            if (video0_idx_ < 0) video0_idx_ = static_cast<int32_t>(i);
            else if (video1_idx_ < 0) video1_idx_ = static_cast<int32_t>(i);
        } else if (tr.kind == TrackKind::Audio && !tr.samples.empty()) {
            if (audio_idx_ < 0) audio_idx_ = static_cast<int32_t>(i);
        } else if (tr.kind == TrackKind::Djmd && !tr.samples.empty()) {
            // DJI writes TWO djmd tracks: the primary track carries full calibration + 1 kHz IMU
            // (larger sample 0 and larger total payload), the second is a stripped copy.
            uint64_t sz0 = tr.samples[0].size;
            if (djmd_idx_ < 0 || sz0 > best_djmd_bytes) {
                djmd_idx_       = static_cast<int32_t>(i);
                best_djmd_bytes = sz0;
            }
        }
    }

    if (video0_idx_ >= 0 && video1_idx_ >= 0) {
        layout_ = VideoLayout::DualTrackOsv;
    } else if (video0_idx_ >= 0) {
        const TrackInfo& v0 = tracks_[static_cast<size_t>(video0_idx_)];
        // DJI .LRF proxy files have a 2:1 side-by-side dual-fisheye track (e.g. 2048x1024) + djmd or camd
        if ((djmd_idx_ >= 0 || camd_size_ > 0) && v0.width == v0.height * 2 && !v0.is_spherical) {
            layout_ = VideoLayout::SideBySideLrf;
        } else {
            layout_ = VideoLayout::SingleEquirect;
        }
    }
}

bool OsvDemuxer::plan_gop_range(uint32_t start_video_sample, uint32_t sample_count,
                                ByteRange& out_range,
                                uint32_t* out_audio_start,
                                uint32_t* out_audio_count) const noexcept {
    const TrackInfo* v0 = track(video0_idx_);
    if (!v0 || v0->samples.empty() || start_video_sample >= v0->samples.size()) return false;

    uint32_t end_excl = start_video_sample + sample_count;
    if (end_excl > v0->samples.size()) end_excl = static_cast<uint32_t>(v0->samples.size());
    if (end_excl <= start_video_sample) return false;

    uint64_t min_off = UINT64_MAX;
    uint64_t max_end = 0;

    auto expand_track = [&](const TrackInfo* tr, uint32_t s0, uint32_t s1) {
        if (!tr || tr->samples.empty() || s0 >= tr->samples.size()) return;
        if (s1 > tr->samples.size()) s1 = static_cast<uint32_t>(tr->samples.size());
        for (uint32_t i = s0; i < s1; ++i) {
            const SampleEntry& se = tr->samples[i];
            if (se.size == 0) continue;
            if (se.offset < min_off) min_off = se.offset;
            if (se.offset + se.size > max_end) max_end = se.offset + se.size;
        }
    };

    expand_track(v0, start_video_sample, end_excl);
    expand_track(track(video1_idx_), start_video_sample, end_excl);
    expand_track(track(djmd_idx_), start_video_sample, end_excl);

    const TrackInfo* au = track(audio_idx_);
    if (au && !au->samples.empty()) {
        uint64_t t0_us = v0->sample_pts_us(start_video_sample);
        uint64_t t1_us = v0->sample_pts_us(end_excl - 1) + v0->sample_dur_us(end_excl - 1);
        uint32_t a0    = au->find_sample_at_us(t0_us);
        uint32_t a1    = au->find_sample_at_us(t1_us) + 1;
        if (a1 > au->samples.size()) a1 = static_cast<uint32_t>(au->samples.size());
        if (out_audio_start) *out_audio_start = a0;
        if (out_audio_count) *out_audio_count = (a1 > a0) ? (a1 - a0) : 0;
        // Include audio in the coalesced range only if interleaved near the video chunks (within 8 MiB)
        if (a1 > a0) {
            uint64_t a_min = au->samples[a0].offset;
            uint64_t a_max = au->samples[a1 - 1].offset + au->samples[a1 - 1].size;
            if (a_max <= max_end + (8ull * 1024ull * 1024ull) &&
                a_min + (8ull * 1024ull * 1024ull) >= min_off) {
                if (a_min < min_off) min_off = a_min;
                if (a_max > max_end) max_end = a_max;
            }
        }
    } else {
        if (out_audio_start) *out_audio_start = 0;
        if (out_audio_count) *out_audio_count = 0;
    }

    if (min_off >= max_end) return false;
    out_range = {min_off, max_end - min_off};
    return true;
}

} // namespace osv
