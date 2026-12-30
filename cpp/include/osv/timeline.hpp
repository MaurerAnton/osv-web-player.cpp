// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Nominal-FPS timeline engine for DJI .OSV clips with dropped-frame (VFR) resilience.

#pragma once

#include "osv/isobmff.hpp"
#include "osv/platform.hpp"

namespace osv {

struct TimelineInfo {
    double   nominal_fps       = 60.0;
    uint64_t frame_duration_us = 16667;
    uint64_t duration_us       = 0;
    uint32_t total_samples     = 0;
    uint32_t dropped_frames    = 0;
    bool     is_vfr            = false;
};

class ClipTimeline {
public:
    void build(const TrackInfo& video0) noexcept;

    const TimelineInfo& info() const noexcept { return info_; }

    // Map playback time in microseconds to the corresponding video/djmd sample index.
    uint32_t sample_at_time_us(uint64_t time_us) const noexcept;
    // Map sample index back to presentation timestamp in microseconds.
    uint64_t time_us_for_sample(uint32_t sample_idx) const noexcept;

private:
    TimelineInfo  info_{};
    Vec<uint64_t> sample_pts_us_{};
};

} // namespace osv
