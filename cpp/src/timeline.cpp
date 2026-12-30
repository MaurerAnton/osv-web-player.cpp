// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Nominal-FPS timeline engine handling variable-frame-rate / dropped-frame OSV clips.

#include "osv/timeline.hpp"

namespace osv {

void ClipTimeline::build(const TrackInfo& video0) noexcept {
    info_ = TimelineInfo{};
    sample_pts_us_.clear();

    if (video0.samples.empty() || video0.timescale == 0) return;

    size_t n = video0.samples.size();
    info_.total_samples = static_cast<uint32_t>(n);
    sample_pts_us_.resize(n);

    // Find the modal (most common) sample duration rather than sample 0's duration,
    // matching DJI's VFR dropped-frame behavior where gaps appear as 2x/3x deltas.
    struct Bucket {
        uint32_t delta = 0;
        uint32_t count = 0;
    };
    Bucket buckets[16]{};
    size_t bucket_n = 0;

    for (size_t i = 0; i < n; ++i) {
        uint32_t d = video0.samples[i].duration;
        sample_pts_us_[i] = video0.sample_pts_us(static_cast<uint32_t>(i));

        bool found = false;
        for (size_t b = 0; b < bucket_n; ++b) {
            if (buckets[b].delta == d) {
                buckets[b].count++;
                found = true;
                break;
            }
        }
        if (!found && bucket_n < 16) {
            buckets[bucket_n++] = {d, 1};
        }
    }

    uint32_t modal_delta = video0.samples[0].duration;
    uint32_t best_count  = 0;
    for (size_t b = 0; b < bucket_n; ++b) {
        if (buckets[b].delta > 0 && buckets[b].count > best_count) {
            best_count  = buckets[b].count;
            modal_delta = buckets[b].delta;
        }
    }

    if (modal_delta > 0) {
        info_.nominal_fps       = static_cast<double>(video0.timescale) / static_cast<double>(modal_delta);
        info_.frame_duration_us = (uint64_t(modal_delta) * 1000000ull) / video0.timescale;
    }

    // Count dropped frames where sample delta > 1.5 * modal_delta
    uint32_t drops = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t d = video0.samples[i].duration;
        if (modal_delta > 0 && d > modal_delta + (modal_delta / 2)) {
            uint32_t held = (d + modal_delta / 2) / modal_delta;
            if (held > 1) drops += (held - 1);
        }
    }
    info_.dropped_frames = drops;
    info_.is_vfr         = drops > 0;

    const SampleEntry& last = video0.samples[n - 1];
    info_.duration_us       = ((last.pts + last.duration) * 1000000ull) / video0.timescale;
}

uint32_t ClipTimeline::sample_at_time_us(uint64_t time_us) const noexcept {
    if (sample_pts_us_.empty()) return 0;
    size_t lo = 0;
    size_t hi = sample_pts_us_.size();
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (sample_pts_us_[mid] <= time_us) lo = mid;
        else hi = mid;
    }
    return static_cast<uint32_t>(lo);
}

uint64_t ClipTimeline::time_us_for_sample(uint32_t sample_idx) const noexcept {
    if (sample_pts_us_.empty()) return 0;
    if (sample_idx >= sample_pts_us_.size()) return sample_pts_us_.back();
    return sample_pts_us_[sample_idx];
}

} // namespace osv
