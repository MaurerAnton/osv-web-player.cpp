// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// On-the-fly ISO BMFF Fragmented MP4 (fMP4) muxer for MSE fallback.

#include "osv/fmp4.hpp"

namespace osv {

namespace {

class BoxBuilder {
public:
    void clear() noexcept { buf_.clear(); }
    const Vec<uint8_t>& data() const noexcept { return buf_; }
    Vec<uint8_t> take() noexcept { return static_cast<Vec<uint8_t>&&>(buf_); }

    size_t begin_box(uint32_t type) noexcept {
        size_t pos = buf_.size();
        u32(0);
        u32(type);
        return pos;
    }

    size_t begin_fullbox(uint32_t type, uint8_t version, uint32_t flags) noexcept {
        size_t pos = begin_box(type);
        u32((uint32_t(version) << 24) | (flags & 0x00FFFFFFu));
        return pos;
    }

    void end_box(size_t start_pos) noexcept {
        uint32_t sz = static_cast<uint32_t>(buf_.size() - start_pos);
        write_be32(buf_.data() + start_pos, sz);
    }

    void u8(uint8_t v) noexcept { buf_.push_back(v); }
    void u16(uint16_t v) noexcept {
        uint8_t b[2];
        write_be16(b, v);
        buf_.append_bytes(b, 2);
    }
    void u32(uint32_t v) noexcept {
        uint8_t b[4];
        write_be32(b, v);
        buf_.append_bytes(b, 4);
    }
    void i32(int32_t v) noexcept { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) noexcept {
        uint8_t b[8];
        write_be64(b, v);
        buf_.append_bytes(b, 8);
    }
    void zeros(size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) buf_.push_back(0);
    }
    void bytes(const uint8_t* p, size_t n) noexcept { buf_.append_bytes(p, n); }
    void cstr_fixed(const char* s, size_t n) noexcept {
        size_t len = str_len(s);
        for (size_t i = 0; i < n; ++i) {
            buf_.push_back(i < len ? static_cast<uint8_t>(s[i]) : 0);
        }
    }

    uint8_t* raw_data() noexcept { return buf_.data(); }
    size_t   size() const noexcept { return buf_.size(); }

private:
    Vec<uint8_t> buf_;
};

void write_identity_matrix(BoxBuilder& b) noexcept {
    b.u32(0x00010000u); b.u32(0); b.u32(0);
    b.u32(0); b.u32(0x00010000u); b.u32(0);
    b.u32(0); b.u32(0); b.u32(0x40000000u);
}

void write_esds_box(BoxBuilder& b, ByteSpan asc) noexcept {
    size_t esds = b.begin_fullbox(fourcc('e', 's', 'd', 's'), 0, 0);
    // ES_Descriptor (tag 0x03)
    uint32_t dsi_len = static_cast<uint32_t>(asc.size());
    uint32_t dec_len = 13 + 2 + dsi_len;
    uint32_t es_len  = 3 + 2 + dec_len + 3;
    b.u8(0x03); b.u8(static_cast<uint8_t>(es_len));
    b.u16(1); b.u8(0);
    // DecoderConfigDescriptor (tag 0x04)
    b.u8(0x04); b.u8(static_cast<uint8_t>(dec_len));
    b.u8(0x40); // MPEG-4 Audio
    b.u8(0x15); // AudioStream
    b.u8(0); b.u16(0); // bufferSizeDB
    b.u32(256000);     // maxBitrate
    b.u32(192000);     // avgBitrate
    // DecoderSpecificInfo (tag 0x05)
    b.u8(0x05); b.u8(static_cast<uint8_t>(dsi_len));
    b.bytes(asc.data(), asc.size());
    // SLConfigDescriptor (tag 0x06)
    b.u8(0x06); b.u8(0x01); b.u8(0x02);
    b.end_box(esds);
}

} // namespace

bool build_fmp4_init_segment(const TrackInfo& track, Vec<uint8_t>& out_bytes) noexcept {
    if (track.timescale == 0 || track.codec_config.empty()) return false;
    BoxBuilder b;

    // ftyp: iso5 / iso6 / mp41
    size_t ftyp = b.begin_box(fourcc('f', 't', 'y', 'p'));
    b.u32(fourcc('i', 's', 'o', '5'));
    b.u32(512);
    b.u32(fourcc('i', 's', 'o', '6'));
    b.u32(fourcc('m', 'p', '4', '1'));
    b.u32(fourcc('d', 'a', 's', 'h'));
    b.end_box(ftyp);

    // moov
    size_t moov = b.begin_box(fourcc('m', 'o', 'o', 'v'));

    // mvhd (v0)
    size_t mvhd = b.begin_fullbox(fourcc('m', 'v', 'h', 'd'), 0, 0);
    b.u32(0); b.u32(0);
    b.u32(track.timescale);
    b.u32(0); // fragmented movie duration lives in mehd/fragments
    b.u32(0x00010000u); // rate 1.0
    b.u16(0x0100u);     // volume 1.0
    b.zeros(10);
    write_identity_matrix(b);
    b.zeros(24);
    b.u32(2); // next_track_ID
    b.end_box(mvhd);

    // trak
    size_t trak = b.begin_box(fourcc('t', 'r', 'a', 'k'));

    // tkhd (v0, flags=3: enabled | in_movie)
    size_t tkhd = b.begin_fullbox(fourcc('t', 'k', 'h', 'd'), 0, 3);
    b.u32(0); b.u32(0);
    b.u32(1); // track_ID = 1 in remuxed single-track fMP4
    b.u32(0);
    b.u32(0); // duration = 0
    b.zeros(8);
    b.u16(0); b.u16(0);
    b.u16(track.kind == TrackKind::Audio ? 0x0100u : 0);
    b.u16(0);
    write_identity_matrix(b);
    b.u32(track.width << 16);
    b.u32(track.height << 16);
    b.end_box(tkhd);

    // mdia
    size_t mdia = b.begin_box(fourcc('m', 'd', 'i', 'a'));

    size_t mdhd = b.begin_fullbox(fourcc('m', 'd', 'h', 'd'), 0, 0);
    b.u32(0); b.u32(0);
    b.u32(track.timescale);
    b.u32(0);
    b.u16(0x55C4u); // 'und'
    b.u16(0);
    b.end_box(mdhd);

    size_t hdlr = b.begin_fullbox(fourcc('h', 'd', 'l', 'r'), 0, 0);
    b.u32(0);
    if (track.kind == TrackKind::Audio) {
        b.u32(fourcc('s', 'o', 'u', 'n'));
        b.zeros(12);
        b.cstr_fixed("SoundHandler", 13);
    } else {
        b.u32(fourcc('v', 'i', 'd', 'e'));
        b.zeros(12);
        b.cstr_fixed("VideoHandler", 13);
    }
    b.end_box(hdlr);

    // minf
    size_t minf = b.begin_box(fourcc('m', 'i', 'n', 'f'));
    if (track.kind == TrackKind::Audio) {
        size_t smhd = b.begin_fullbox(fourcc('s', 'm', 'h', 'd'), 0, 0);
        b.u16(0); b.u16(0);
        b.end_box(smhd);
    } else {
        size_t vmhd = b.begin_fullbox(fourcc('v', 'm', 'h', 'd'), 0, 1);
        b.u16(0); b.u16(0); b.u16(0); b.u16(0);
        b.end_box(vmhd);
    }

    size_t dinf = b.begin_box(fourcc('d', 'i', 'n', 'f'));
    size_t dref = b.begin_fullbox(fourcc('d', 'r', 'e', 'f'), 0, 0);
    b.u32(1);
    size_t url = b.begin_fullbox(fourcc('u', 'r', 'l', ' '), 0, 1);
    b.end_box(url);
    b.end_box(dref);
    b.end_box(dinf);

    // stbl (empty sample tables required for fMP4 init segment)
    size_t stbl = b.begin_box(fourcc('s', 't', 'b', 'l'));

    size_t stsd = b.begin_fullbox(fourcc('s', 't', 's', 'd'), 0, 0);
    b.u32(1);
    if (track.kind == TrackKind::Audio) {
        size_t mp4a = b.begin_box(fourcc('m', 'p', '4', 'a'));
        b.zeros(6);
        b.u16(1); // data_reference_index
        b.zeros(8);
        b.u16(static_cast<uint16_t>(track.channel_count ? track.channel_count : 2));
        b.u16(16);
        b.u16(0); b.u16(0);
        b.u32((track.sample_rate ? track.sample_rate : 48000u) << 16);
        write_esds_box(b, ByteSpan{track.codec_config.data(), track.codec_config.size()});
        b.end_box(mp4a);
    } else {
        uint32_t sample_tag = track.codec_fourcc ? track.codec_fourcc : fourcc('h', 'v', 'c', '1');
        size_t vse = b.begin_box(sample_tag);
        b.zeros(6);
        b.u16(1); // data_reference_index
        b.zeros(16);
        b.u16(static_cast<uint16_t>(track.width));
        b.u16(static_cast<uint16_t>(track.height));
        b.u32(0x00480000u); // 72 dpi
        b.u32(0x00480000u);
        b.u32(0);
        b.u16(1);
        b.zeros(32); // compressorname
        b.u16(0x0018u);
        b.u16(0xFFFFu);

        uint32_t cfg_tag = (sample_tag == fourcc('a', 'v', 'c', '1') || sample_tag == fourcc('a', 'v', 'c', '3'))
                               ? fourcc('a', 'v', 'c', 'C')
                               : fourcc('h', 'v', 'c', 'C');
        size_t cfg = b.begin_box(cfg_tag);
        b.bytes(track.codec_config.data(), track.codec_config.size());
        b.end_box(cfg);
        b.end_box(vse);
    }
    b.end_box(stsd);

    auto write_empty_full = [&](uint32_t tag, bool with_sample_size = false) {
        size_t pos = b.begin_fullbox(tag, 0, 0);
        if (with_sample_size) b.u32(0);
        b.u32(0);
        b.end_box(pos);
    };
    write_empty_full(fourcc('s', 't', 't', 's'));
    write_empty_full(fourcc('s', 't', 's', 'c'));
    write_empty_full(fourcc('s', 't', 's', 'z'), true);
    write_empty_full(fourcc('s', 't', 'c', 'o'));

    b.end_box(stbl);
    b.end_box(minf);
    b.end_box(mdia);
    b.end_box(trak);

    // mvex / trex
    size_t mvex = b.begin_box(fourcc('m', 'v', 'e', 'x'));
    size_t trex = b.begin_fullbox(fourcc('t', 'r', 'e', 'x'), 0, 0);
    b.u32(1); // track_ID
    b.u32(1); // default_sample_description_index
    b.u32(0); // default_sample_duration
    b.u32(0); // default_sample_size
    b.u32(0); // default_sample_flags
    b.end_box(trex);
    b.end_box(mvex);

    b.end_box(moov);
    out_bytes = b.take();
    return true;
}

bool build_fmp4_media_segment(const TrackInfo& track,
                              uint32_t seq_number,
                              uint32_t start_sample,
                              uint32_t sample_count,
                              uint64_t source_file_offset,
                              ByteSpan source_buf,
                              Vec<uint8_t>& out_bytes) noexcept {
    if (sample_count == 0 || start_sample >= track.samples.size()) return false;
    uint32_t end_excl = start_sample + sample_count;
    if (end_excl > track.samples.size()) end_excl = static_cast<uint32_t>(track.samples.size());
    uint32_t count = end_excl - start_sample;

    // Validate all requested samples lie inside source_buf
    uint64_t total_payload = 0;
    for (uint32_t i = start_sample; i < end_excl; ++i) {
        const SampleEntry& se = track.samples[i];
        if (se.offset < source_file_offset ||
            (se.offset - source_file_offset) + se.size > source_buf.size()) {
            return false;
        }
        total_payload += se.size;
    }

    BoxBuilder b;

    // moof
    size_t moof = b.begin_box(fourcc('m', 'o', 'o', 'f'));

    size_t mfhd = b.begin_fullbox(fourcc('m', 'f', 'h', 'd'), 0, 0);
    b.u32(seq_number);
    b.end_box(mfhd);

    size_t traf = b.begin_box(fourcc('t', 'r', 'a', 'f'));

    // tfhd: flags = default-base-is-moof (0x020000)
    size_t tfhd = b.begin_fullbox(fourcc('t', 'f', 'h', 'd'), 0, 0x020000u);
    b.u32(1); // track_ID = 1
    b.end_box(tfhd);

    // tfdt v1 (64-bit baseMediaDecodeTime)
    size_t tfdt = b.begin_fullbox(fourcc('t', 'f', 'd', 't'), 1, 0);
    b.u64(track.samples[start_sample].dts);
    b.end_box(tfdt);

    // trun v1: flags = data_offset (0x001) | duration (0x100) | size (0x200) | flags (0x400) | cts (0x800)
    uint32_t trun_flags = 0x000F01u;
    size_t trun = b.begin_fullbox(fourcc('t', 'r', 'u', 'n'), 1, trun_flags);
    b.u32(count);
    size_t data_offset_pos = b.size();
    b.i32(0); // patched once moof size is known

    for (uint32_t i = start_sample; i < end_excl; ++i) {
        const SampleEntry& se = track.samples[i];
        b.u32(se.duration);
        b.u32(se.size);
        // ISO 14496-12 sample_flags: sync = 0x02000000, non-sync = 0x01010000
        uint32_t sflags = se.is_sync ? 0x02000000u : 0x01010000u;
        b.u32(sflags);
        int32_t cts = static_cast<int32_t>(static_cast<int64_t>(se.pts) - static_cast<int64_t>(se.dts));
        b.i32(cts);
    }
    b.end_box(trun);
    b.end_box(traf);
    b.end_box(moof);

    // Patch trun data_offset = moof_size + 8 (start of mdat payload)
    uint32_t moof_size = static_cast<uint32_t>(b.size());
    write_be32(b.raw_data() + data_offset_pos, moof_size + 8);

    // mdat
    size_t mdat = b.begin_box(fourcc('m', 'd', 'a', 't'));
    for (uint32_t i = start_sample; i < end_excl; ++i) {
        const SampleEntry& se = track.samples[i];
        size_t rel = static_cast<size_t>(se.offset - source_file_offset);
        b.bytes(source_buf.data() + rel, se.size);
    }
    b.end_box(mdat);
    (void)total_payload;

    out_bytes = b.take();
    return true;
}

} // namespace osv
