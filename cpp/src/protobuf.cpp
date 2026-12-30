// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Zero-dependency Protocol Buffers (proto3) wire decoder & encoder.

#include "osv/protobuf.hpp"

namespace osv::pb {

bool Reader::read_varint(uint64_t& out) noexcept {
    uint64_t result = 0;
    uint32_t shift  = 0;
    while (pos_ < data_.size() && shift < 64) {
        uint8_t b = data_[pos_++];
        result |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            out = result;
            return true;
        }
        shift += 7;
    }
    // Truncated or >10-byte malformed varint
    pos_ = data_.size();
    return false;
}

bool Reader::read_fixed32(uint32_t& out) noexcept {
    if (remaining() < 4) {
        pos_ = data_.size();
        return false;
    }
    out = read_le32(data_.data() + pos_);
    pos_ += 4;
    return true;
}

bool Reader::read_fixed64(uint64_t& out) noexcept {
    if (remaining() < 8) {
        pos_ = data_.size();
        return false;
    }
    out = read_le64(data_.data() + pos_);
    pos_ += 8;
    return true;
}

bool Reader::read_next(Field& out) noexcept {
    if (eof()) return false;
    uint64_t tag = 0;
    if (!read_varint(tag)) return false;

    uint32_t fnum = static_cast<uint32_t>(tag >> 3);
    auto wt = static_cast<WireType>(tag & 0x07u);
    if (fnum == 0) {
        pos_ = data_.size();
        return false;
    }

    out = Field{};
    out.field_number = fnum;
    out.wire_type    = wt;

    switch (wt) {
        case WireType::Varint:
            return read_varint(out.varint);
        case WireType::Fixed64:
            return read_fixed64(out.fixed64);
        case WireType::Fixed32:
            return read_fixed32(out.fixed32);
        case WireType::Bytes: {
            uint64_t len = 0;
            if (!read_varint(len) || len > remaining()) {
                pos_ = data_.size();
                return false;
            }
            out.bytes = data_.subspan(pos_, static_cast<size_t>(len));
            pos_ += static_cast<size_t>(len);
            return true;
        }
        default:
            // Unsupported legacy group or invalid wire type
            pos_ = data_.size();
            return false;
    }
}

size_t Reader::decode_packed_floats(ByteSpan span, float* out, size_t max_count) noexcept {
    size_t count = span.size() / 4;
    if (count > max_count) count = max_count;
    for (size_t i = 0; i < count; ++i) {
        out[i] = bits_to_f32(read_le32(span.data() + i * 4));
    }
    return count;
}

size_t Reader::decode_packed_varints(ByteSpan span, uint64_t* out, size_t max_count) noexcept {
    Reader r(span);
    size_t n = 0;
    while (!r.eof() && n < max_count) {
        uint64_t v = 0;
        if (!r.read_varint(v)) break;
        out[n++] = v;
    }
    return n;
}

void Writer::write_varint_raw(uint64_t v) noexcept {
    while (v >= 0x80u) {
        buf_.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    buf_.push_back(static_cast<uint8_t>(v));
}

void Writer::write_tag(uint32_t field_num, WireType wt) noexcept {
    write_varint_raw((uint64_t(field_num) << 3) | static_cast<uint64_t>(wt));
}

void Writer::write_uint64(uint32_t field_num, uint64_t v) noexcept {
    write_tag(field_num, WireType::Varint);
    write_varint_raw(v);
}

void Writer::write_int32(uint32_t field_num, int32_t v) noexcept {
    write_tag(field_num, WireType::Varint);
    write_varint_raw(static_cast<uint64_t>(static_cast<int64_t>(v)));
}

void Writer::write_float(uint32_t field_num, float v) noexcept {
    write_tag(field_num, WireType::Fixed32);
    uint32_t u = f32_to_bits(v);
    uint8_t b[4] = {
        static_cast<uint8_t>(u & 0xFFu),
        static_cast<uint8_t>((u >> 8) & 0xFFu),
        static_cast<uint8_t>((u >> 16) & 0xFFu),
        static_cast<uint8_t>((u >> 24) & 0xFFu),
    };
    buf_.append_bytes(b, 4);
}

void Writer::write_string(uint32_t field_num, const char* s) noexcept {
    size_t len = str_len(s);
    write_bytes(field_num, ByteSpan{reinterpret_cast<const uint8_t*>(s), len});
}

void Writer::write_bytes(uint32_t field_num, ByteSpan b) noexcept {
    write_tag(field_num, WireType::Bytes);
    write_varint_raw(b.size());
    buf_.append_bytes(b.data(), b.size());
}

void Writer::write_message(uint32_t field_num, const Writer& nested) noexcept {
    write_bytes(field_num, nested.span());
}

} // namespace osv::pb
