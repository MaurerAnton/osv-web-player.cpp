// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Freestanding C++23 runtime primitives for osv-web-player.cpp.
// Compiles cleanly for both bare-metal wasm32 (no libc/libm) and native hosts.

#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__wasm__) || defined(OSV_WASM_FREESTANDING)
#define OSV_EXPORT extern "C" __attribute__((visibility("default")))
#else
#define OSV_EXPORT extern "C"
#endif

namespace osv {

// ---------------------------------------------------------------------------
// Memory management & byte primitives
// ---------------------------------------------------------------------------

void* mem_alloc(size_t size) noexcept;
void* mem_realloc(void* ptr, size_t new_size) noexcept;
void  mem_free(void* ptr) noexcept;

void  mem_copy(void* dst, const void* src, size_t n) noexcept;
void  mem_move(void* dst, const void* src, size_t n) noexcept;
void  mem_set(void* dst, uint8_t value, size_t n) noexcept;
int   mem_cmp(const void* a, const void* b, size_t n) noexcept;
size_t str_len(const char* s) noexcept;
bool   str_eq(const char* a, const char* b) noexcept;
bool   str_contains_ci(const char* haystack, const char* needle) noexcept;

// Heap statistics for telemetry and leak testing
struct HeapStats {
    uint64_t allocated_bytes;
    uint64_t heap_total_bytes;
    uint32_t active_blocks;
};
HeapStats mem_stats() noexcept;

// ---------------------------------------------------------------------------
// Non-owning Span<T>
// ---------------------------------------------------------------------------

template <typename T>
struct Span {
    T*     ptr = nullptr;
    size_t len = 0;

    constexpr Span() noexcept = default;
    constexpr Span(T* p, size_t n) noexcept : ptr(p), len(n) {}

    constexpr T& operator[](size_t i) const noexcept { return ptr[i]; }
    constexpr T* data() const noexcept { return ptr; }
    constexpr size_t size() const noexcept { return len; }
    constexpr bool empty() const noexcept { return len == 0; }
    constexpr T* begin() const noexcept { return ptr; }
    constexpr T* end() const noexcept { return ptr + len; }

    constexpr Span<T> subspan(size_t offset, size_t count) const noexcept {
        if (offset >= len) return {};
        size_t avail = len - offset;
        return {ptr + offset, count < avail ? count : avail};
    }
};

using ByteSpan = Span<const uint8_t>;

// ---------------------------------------------------------------------------
// Minimal RAII dynamic array (works with trivial & non-trivial C++ types)
// ---------------------------------------------------------------------------

template <typename T>
class Vec {
public:
    Vec() noexcept = default;

    ~Vec() noexcept {
        clear();
        if (data_) mem_free(data_);
    }

    Vec(const Vec& other) noexcept {
        if (other.size_ > 0) {
            reserve(other.size_);
            for (size_t i = 0; i < other.size_; ++i) {
                construct_at(data_ + i, other.data_[i]);
            }
            size_ = other.size_;
        }
    }

    Vec& operator=(const Vec& other) noexcept {
        if (this == &other) return *this;
        clear();
        if (other.size_ > 0) {
            reserve(other.size_);
            for (size_t i = 0; i < other.size_; ++i) {
                construct_at(data_ + i, other.data_[i]);
            }
            size_ = other.size_;
        }
        return *this;
    }

    Vec(Vec&& other) noexcept
        : data_(other.data_), size_(other.size_), cap_(other.cap_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.cap_  = 0;
    }

    Vec& operator=(Vec&& other) noexcept {
        if (this == &other) return *this;
        clear();
        if (data_) mem_free(data_);
        data_ = other.data_;
        size_ = other.size_;
        cap_  = other.cap_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.cap_  = 0;
        return *this;
    }

    void clear() noexcept {
        for (size_t i = 0; i < size_; ++i) {
            data_[i].~T();
        }
        size_ = 0;
    }

    bool reserve(size_t new_cap) noexcept {
        if (new_cap <= cap_) return true;
        size_t target = cap_ == 0 ? 8 : cap_;
        while (target < new_cap) {
            if (target > (size_t(-1) / 2) / sizeof(T)) {
                target = new_cap;
                break;
            }
            target *= 2;
        }
        if constexpr (__is_trivially_copyable(T)) {
            T* next = static_cast<T*>(mem_realloc(data_, target * sizeof(T)));
            if (!next) return false;
            data_ = next;
            cap_  = target;
            return true;
        } else {
            T* next = static_cast<T*>(mem_alloc(target * sizeof(T)));
            if (!next) return false;
            for (size_t i = 0; i < size_; ++i) {
                construct_at(next + i, static_cast<T&&>(data_[i]));
                data_[i].~T();
            }
            if (data_) mem_free(data_);
            data_ = next;
            cap_  = target;
            return true;
        }
    }

    bool resize(size_t new_size) noexcept {
        if (new_size > cap_) {
            if (!reserve(new_size)) return false;
        }
        if (new_size > size_) {
            for (size_t i = size_; i < new_size; ++i) {
                construct_at(data_ + i);
            }
        } else if (new_size < size_) {
            for (size_t i = new_size; i < size_; ++i) {
                data_[i].~T();
            }
        }
        size_ = new_size;
        return true;
    }

    bool push_back(const T& v) noexcept {
        if (size_ == cap_) {
            if (!reserve(cap_ == 0 ? 8 : cap_ * 2)) return false;
        }
        construct_at(data_ + size_, v);
        ++size_;
        return true;
    }

    bool push_back(T&& v) noexcept {
        if (size_ == cap_) {
            if (!reserve(cap_ == 0 ? 8 : cap_ * 2)) return false;
        }
        construct_at(data_ + size_, static_cast<T&&>(v));
        ++size_;
        return true;
    }

    bool append_bytes(const T* src, size_t count) noexcept {
        static_assert(__is_trivially_copyable(T), "append_bytes requires trivially copyable T");
        if (count == 0) return true;
        if (size_ + count > cap_) {
            if (!reserve(size_ + count)) return false;
        }
        mem_copy(data_ + size_, src, count * sizeof(T));
        size_ += count;
        return true;
    }

    void erase_prefix(size_t count) noexcept {
        static_assert(__is_trivially_copyable(T), "erase_prefix requires trivially copyable T");
        if (count == 0) return;
        if (count >= size_) {
            size_ = 0;
            return;
        }
        size_t remain = size_ - count;
        mem_move(data_, data_ + count, remain * sizeof(T));
        size_ = remain;
    }

    T*       data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_t   size() const noexcept { return size_; }
    size_t   capacity() const noexcept { return cap_; }
    bool     empty() const noexcept { return size_ == 0; }
    T&       operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }
    T&       front() noexcept { return data_[0]; }
    const T& front() const noexcept { return data_[0]; }
    T&       back() noexcept { return data_[size_ - 1]; }
    const T& back() const noexcept { return data_[size_ - 1]; }
    T*       begin() noexcept { return data_; }
    const T* begin() const noexcept { return data_; }
    T*       end() noexcept { return data_ + size_; }
    const T* end() const noexcept { return data_ + size_; }

private:
    struct PlacementTag {};
    static void* place_new(void* p) noexcept { return p; }

    template <typename... Args>
    static void construct_at(T* dst, Args&&... args) noexcept {
        if constexpr (sizeof...(Args) == 0 && __is_trivially_constructible(T)) {
            *dst = T{};
        } else {
            // Manual placement new without requiring <new> header in freestanding mode
            struct Wrapper {
                alignas(T) uint8_t storage[sizeof(T)];
            };
            (void)sizeof(Wrapper);
            new (static_cast<void*>(dst)) T(static_cast<Args&&>(args)...);
        }
    }

    T*     data_ = nullptr;
    size_t size_ = 0;
    size_t cap_  = 0;
};

// Fixed-capacity stack string for metadata labels & RFC 6381 codec strings
template <size_t N>
struct FixedStr {
    char   buf[N]{};
    size_t len = 0;

    void clear() noexcept {
        buf[0] = '\0';
        len    = 0;
    }

    void assign(const char* src, size_t n) noexcept {
        size_t take = n < (N - 1) ? n : (N - 1);
        if (take > 0) mem_copy(buf, src, take);
        buf[take] = '\0';
        len       = take;
    }

    void assign_cstr(const char* s) noexcept {
        if (!s) {
            clear();
            return;
        }
        assign(s, str_len(s));
    }

    void append_char(char c) noexcept {
        if (len + 1 < N) {
            buf[len++] = c;
            buf[len]   = '\0';
        }
    }

    void append_cstr(const char* s) noexcept {
        if (!s) return;
        size_t n = str_len(s);
        for (size_t i = 0; i < n && len + 1 < N; ++i) {
            buf[len++] = s[i];
        }
        buf[len] = '\0';
    }

    void append_uint(uint64_t v) noexcept {
        char tmp[24];
        size_t k = 0;
        if (v == 0) {
            append_char('0');
            return;
        }
        while (v > 0 && k < sizeof(tmp)) {
            tmp[k++] = static_cast<char>('0' + (v % 10));
            v /= 10;
        }
        while (k > 0) append_char(tmp[--k]);
    }

    void append_hex_upper(uint32_t v, bool pad2 = false) noexcept {
        static constexpr char kHex[] = "0123456789ABCDEF";
        if (v == 0) {
            if (pad2) append_char('0');
            append_char('0');
            return;
        }
        char tmp[10];
        size_t k = 0;
        while (v > 0) {
            tmp[k++] = kHex[v & 0xFu];
            v >>= 4;
        }
        if (pad2 && k == 1) append_char('0');
        while (k > 0) append_char(tmp[--k]);
    }

    const char* c_str() const noexcept { return buf; }
    bool empty() const noexcept { return len == 0; }
};

// ---------------------------------------------------------------------------
// Big-endian readers & writers (ISOBMFF network byte order)
// ---------------------------------------------------------------------------

inline uint16_t read_be16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
           (uint32_t(p[2]) << 8)  | uint32_t(p[3]);
}

inline int32_t read_be_i32(const uint8_t* p) noexcept {
    return static_cast<int32_t>(read_be32(p));
}

inline uint64_t read_be64(const uint8_t* p) noexcept {
    return (uint64_t(read_be32(p)) << 32) | uint64_t(read_be32(p + 4));
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
    return uint64_t(read_le32(p)) | (uint64_t(read_le32(p + 4)) << 32);
}

inline float bits_to_f32(uint32_t u) noexcept {
    float f;
    mem_copy(&f, &u, 4);
    return f;
}

inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u;
    mem_copy(&u, &f, 4);
    return u;
}

inline double bits_to_f64(uint64_t u) noexcept {
    double d;
    mem_copy(&d, &u, 8);
    return d;
}

inline uint64_t f64_to_bits(double d) noexcept {
    uint64_t u;
    mem_copy(&u, &d, 8);
    return u;
}

constexpr uint32_t fourcc(char a, char b, char c, char d) noexcept {
    return (uint32_t(static_cast<uint8_t>(a)) << 24) |
           (uint32_t(static_cast<uint8_t>(b)) << 16) |
           (uint32_t(static_cast<uint8_t>(c)) << 8)  |
           uint32_t(static_cast<uint8_t>(d));
}

inline void write_be16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[1] = static_cast<uint8_t>(v & 0xFFu);
}

inline void write_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void write_be64(uint8_t* p, uint64_t v) noexcept {
    write_be32(p, static_cast<uint32_t>(v >> 32));
    write_be32(p + 4, static_cast<uint32_t>(v & 0xFFFFFFFFu));
}

// ---------------------------------------------------------------------------
// Freestanding IEEE-754 math functions (zero libm dependency)
// ---------------------------------------------------------------------------

namespace math {

inline constexpr double kPi     = 3.1415926535897932384626433832795;
inline constexpr double kTwoPi  = 6.2831853071795864769252867665590;
inline constexpr double kHalfPi = 1.5707963267948966192313216916398;
inline constexpr double kDeg2Rad = kPi / 180.0;
inline constexpr double kRad2Deg = 180.0 / kPi;

inline constexpr float kPiF     = 3.14159265358979323846f;
inline constexpr float kTwoPiF  = 6.28318530717958647692f;
inline constexpr float kHalfPiF = 1.57079632679489661923f;
inline constexpr float kDeg2RadF = kPiF / 180.0f;
inline constexpr float kRad2DegF = 180.0f / kPiF;

double abs(double x) noexcept;
float  absf(float x) noexcept;
double sqrt(double x) noexcept;
float  sqrtf(float x) noexcept;
double floor(double x) noexcept;
double ceil(double x) noexcept;
double sin(double x) noexcept;
double cos(double x) noexcept;
double tan(double x) noexcept;
double atan(double x) noexcept;
double atan2(double y, double x) noexcept;
double asin(double x) noexcept;
double acos(double x) noexcept;
double exp2(double x) noexcept;
double log2(double x) noexcept;
double pow(double base, double exp) noexcept;
double hypot(double x, double y) noexcept;
bool   isfinite_f64(double x) noexcept;
bool   isfinite_f32(float x) noexcept;

inline float sinf(float x) noexcept { return static_cast<float>(sin(static_cast<double>(x))); }
inline float cosf(float x) noexcept { return static_cast<float>(cos(static_cast<double>(x))); }
inline float tanf(float x) noexcept { return static_cast<float>(tan(static_cast<double>(x))); }
inline float atan2f(float y, float x) noexcept {
    return static_cast<float>(atan2(static_cast<double>(y), static_cast<double>(x)));
}
inline float asinf(float x) noexcept { return static_cast<float>(asin(static_cast<double>(x))); }
inline float acosf(float x) noexcept { return static_cast<float>(acos(static_cast<double>(x))); }
inline float exp2f(float x) noexcept { return static_cast<float>(exp2(static_cast<double>(x))); }
inline float log2f(float x) noexcept { return static_cast<float>(log2(static_cast<double>(x))); }
inline float powf(float b, float e) noexcept {
    return static_cast<float>(pow(static_cast<double>(b), static_cast<double>(e)));
}

template <typename T>
constexpr T min_val(T a, T b) noexcept { return a < b ? a : b; }

template <typename T>
constexpr T max_val(T a, T b) noexcept { return a > b ? a : b; }

template <typename T>
constexpr T clamp(T v, T lo, T hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline double smoothstep(double edge0, double edge1, double x) noexcept {
    if (edge1 <= edge0) return x >= edge1 ? 1.0 : 0.0;
    double t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

} // namespace math
} // namespace osv

// Placement new declaration for freestanding wasm32 builds without <new>
#if defined(OSV_WASM_FREESTANDING)
inline void* operator new(size_t, void* p) noexcept { return p; }
inline void  operator delete(void*, void*) noexcept {}
#else
#include <new>
#endif
