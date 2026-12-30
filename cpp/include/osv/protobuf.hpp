// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Zero-dependency Protocol Buffers (proto3) wire format decoder & encoder.

#pragma once

#include "osv/platform.hpp"

namespace osv::pb {

enum class WireType : uint8_t {
    Varint  = 0,
    Fixed64 = 1,
    Bytes   = 2,
    StartGrp = 3,
    EndGrp  = 4,
    Fixed32 = 5,
};

struct Field {
    uint32_t field_number = 0;
    WireType wire_type    = WireType::Varint;
    uint64_t varint       = 0;
    uint32_t fixed32      = 0;
    uint64_t fixed64      = 0;
    ByteSpan bytes{};

    float  as_float() const noexcept { return bits_to_f32(fixed32); }
    double as_double() const noexcept { return bits_to_f64(fixed64); }
    int32_t as_i32() const noexcept { return static_cast<int32_t>(varint); }
    int64_t as_i64() const noexcept { return static_cast<int64_t>(varint); }
};

// Safe cursor-based proto3 wire reader with strict bounds validation.
class Reader {
public:
    explicit Reader(ByteSpan data) noexcept : data_(data), pos_(0) {}

    bool     eof() const noexcept { return pos_ >= data_.size(); }
    size_t   pos() const noexcept { return pos_; }
    size_t   remaining() const noexcept { return pos_ < data_.size() ? data_.size() - pos_ : 0; }

    bool read_varint(uint64_t& out) noexcept;
    bool read_fixed32(uint32_t& out) noexcept;
    bool read_fixed64(uint64_t& out) noexcept;
    bool read_next(Field& out) noexcept;

    // Decode packed repeated float32 from a length-delimited field
    static size_t decode_packed_floats(ByteSpan span, float* out, size_t max_count) noexcept;
    // Decode packed repeated varint uint32/int32
    static size_t decode_packed_varints(ByteSpan span, uint64_t* out, size_t max_count) noexcept;

private:
    ByteSpan data_;
    size_t   pos_ = 0;
};

// Minimal proto3 wire encoder (used by unit tests & synthetic .OSV generator).
class Writer {
public:
    void clear() noexcept { buf_.clear(); }
    const uint8_t* data() const noexcept { return buf_.data(); }
    size_t         size() const noexcept { return buf_.size(); }
    ByteSpan       span() const noexcept { return {buf_.data(), buf_.size()}; }

    void write_varint_raw(uint64_t v) noexcept;
    void write_tag(uint32_t field_num, WireType wt) noexcept;
    void write_uint64(uint32_t field_num, uint64_t v) noexcept;
    void write_int32(uint32_t field_num, int32_t v) noexcept;
    void write_float(uint32_t field_num, float v) noexcept;
    void write_string(uint32_t field_num, const char* s) noexcept;
    void write_bytes(uint32_t field_num, ByteSpan b) noexcept;
    void write_message(uint32_t field_num, const Writer& nested) noexcept;

private:
    Vec<uint8_t> buf_;
};

} // namespace osv::pb
