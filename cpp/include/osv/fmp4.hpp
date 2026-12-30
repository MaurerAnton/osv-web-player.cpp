// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// On-the-fly ISO BMFF Fragmented MP4 (fMP4) muxer in C++ for MSE fallback
// when WebCodecs hardware HEVC Main 10 decoding is unavailable.

#pragma once

#include "osv/isobmff.hpp"
#include "osv/platform.hpp"

namespace osv {

// Synthesize an ISO BMFF fMP4 initialization segment (ftyp + moov/mvex/trex)
// for a single track (video HEVC/AVC or audio AAC) extracted from an .OSV file.
bool build_fmp4_init_segment(const TrackInfo& track, Vec<uint8_t>& out_bytes) noexcept;

// Synthesize an ISO BMFF fMP4 media segment (moof/mfhd/traf/tfhd/tfdt/trun + mdat)
// from a contiguous slice of sample entries and their raw payloads inside `source_buf`
// starting at file byte offset `source_file_offset`.
bool build_fmp4_media_segment(const TrackInfo& track,
                              uint32_t seq_number,
                              uint32_t start_sample,
                              uint32_t sample_count,
                              uint64_t source_file_offset,
                              ByteSpan source_buf,
                              Vec<uint8_t>& out_bytes) noexcept;

} // namespace osv
