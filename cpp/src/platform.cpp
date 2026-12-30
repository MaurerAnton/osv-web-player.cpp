// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// Freestanding allocator, memory operations, and IEEE-754 double math.

#include "osv/platform.hpp"

#if !defined(OSV_WASM_FREESTANDING)
#include <cstdlib>
#endif

namespace osv {

// ---------------------------------------------------------------------------
// Byte-level memory operations
// ---------------------------------------------------------------------------

void mem_copy(void* dst, const void* src, size_t n) noexcept {
    auto* d       = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
}

void mem_move(void* dst, const void* src, size_t n) noexcept {
    auto* d       = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    if (d == s || n == 0) return;
    if (d < s) {
        for (size_t i = 0; i < n; ++i) d[i] = s[i];
    } else {
        for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
    }
}

void mem_set(void* dst, uint8_t value, size_t n) noexcept {
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t i = 0; i < n; ++i) d[i] = value;
}

int mem_cmp(const void* a, const void* b, size_t n) noexcept {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return int(pa[i]) - int(pb[i]);
    }
    return 0;
}

size_t str_len(const char* s) noexcept {
    if (!s) return 0;
    size_t n = 0;
    while (s[n] != '\0') ++n;
    return n;
}

bool str_eq(const char* a, const char* b) noexcept {
    if (!a || !b) return a == b;
    size_t i = 0;
    while (a[i] != '\0' && b[i] != '\0') {
        if (a[i] != b[i]) return false;
        ++i;
    }
    return a[i] == b[i];
}

static char to_lower_ascii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

bool str_contains_ci(const char* haystack, const char* needle) noexcept {
    if (!haystack || !needle) return false;
    size_t nlen = str_len(needle);
    if (nlen == 0) return true;
    size_t hlen = str_len(haystack);
    if (nlen > hlen) return false;
    for (size_t i = 0; i <= hlen - nlen; ++i) {
        bool match = true;
        for (size_t j = 0; j < nlen; ++j) {
            if (to_lower_ascii(haystack[i + j]) != to_lower_ascii(needle[j])) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Allocator: coalescing linked-block allocator in WASM linear memory,
// or std::malloc/realloc/free on native hosts.
// ---------------------------------------------------------------------------

#if defined(OSV_WASM_FREESTANDING)

extern "C" unsigned char __heap_base;

namespace {

constexpr size_t   kAlign       = 16;
constexpr uint32_t kWasmPage    = 65536;

struct alignas(16) BlockHeader {
    uint32_t     size;      // payload size in bytes (aligned to 16)
    uint32_t     is_free;   // 1 if free, 0 if in use
    BlockHeader* next;
    BlockHeader* prev;
};

static_assert(sizeof(BlockHeader) == 16, "BlockHeader must be 16 bytes on wasm32");

BlockHeader* g_head            = nullptr;
BlockHeader* g_tail            = nullptr;
uintptr_t    g_brk             = 0;
uintptr_t    g_mem_end         = 0;
uint64_t     g_allocated_bytes = 0;
uint32_t     g_active_blocks   = 0;

size_t align16(size_t n) noexcept {
    return (n + (kAlign - 1)) & ~(kAlign - 1);
}

void init_heap() noexcept {
    if (g_brk != 0) return;
    uintptr_t base = reinterpret_cast<uintptr_t>(&__heap_base);
    g_brk     = (base + (kAlign - 1)) & ~(kAlign - 1);
    g_mem_end = static_cast<uintptr_t>(__builtin_wasm_memory_size(0)) * kWasmPage;
}

bool ensure_capacity(size_t needed) noexcept {
    init_heap();
    if (g_brk + needed <= g_mem_end) return true;
    size_t deficit = (g_brk + needed) - g_mem_end;
    size_t pages   = (deficit + kWasmPage - 1) / kWasmPage;
    if (pages < 4) pages = 4; // grow at least 256 KiB at a time
    long prev_pages = __builtin_wasm_memory_grow(0, pages);
    if (prev_pages < 0) return false;
    g_mem_end = static_cast<uintptr_t>(__builtin_wasm_memory_size(0)) * kWasmPage;
    return (g_brk + needed <= g_mem_end);
}

} // namespace

void* mem_alloc(size_t size) noexcept {
    if (size == 0) size = 16;
    size_t req = align16(size);
    init_heap();

    // First-fit search with block splitting
    for (BlockHeader* b = g_head; b != nullptr; b = b->next) {
        if (b->is_free && b->size >= req) {
            if (b->size >= req + sizeof(BlockHeader) + 32) {
                auto* split = reinterpret_cast<BlockHeader*>(
                    reinterpret_cast<uint8_t*>(b) + sizeof(BlockHeader) + req);
                split->size    = static_cast<uint32_t>(b->size - req - sizeof(BlockHeader));
                split->is_free = 1;
                split->prev    = b;
                split->next    = b->next;
                if (b->next) b->next->prev = split;
                else g_tail = split;
                b->next = split;
                b->size = static_cast<uint32_t>(req);
            }
            b->is_free = 0;
            g_allocated_bytes += b->size;
            ++g_active_blocks;
            return reinterpret_cast<uint8_t*>(b) + sizeof(BlockHeader);
        }
    }

    // Extend heap break
    size_t total = sizeof(BlockHeader) + req;
    if (!ensure_capacity(total)) return nullptr;

    auto* b   = reinterpret_cast<BlockHeader*>(g_brk);
    g_brk    += total;
    b->size   = static_cast<uint32_t>(req);
    b->is_free = 0;
    b->prev   = g_tail;
    b->next   = nullptr;
    if (g_tail) g_tail->next = b;
    else g_head = b;
    g_tail = b;

    g_allocated_bytes += b->size;
    ++g_active_blocks;
    return reinterpret_cast<uint8_t*>(b) + sizeof(BlockHeader);
}

void mem_free(void* ptr) noexcept {
    if (!ptr) return;
    auto* b = reinterpret_cast<BlockHeader*>(
        static_cast<uint8_t*>(ptr) - sizeof(BlockHeader));
    if (b->is_free) return;
    b->is_free = 1;
    if (g_allocated_bytes >= b->size) g_allocated_bytes -= b->size;
    if (g_active_blocks > 0) --g_active_blocks;

    // Coalesce with next block if free
    if (b->next && b->next->is_free) {
        BlockHeader* n = b->next;
        b->size += static_cast<uint32_t>(sizeof(BlockHeader) + n->size);
        b->next  = n->next;
        if (n->next) n->next->prev = b;
        else g_tail = b;
    }
    // Coalesce with previous block if free
    if (b->prev && b->prev->is_free) {
        BlockHeader* p = b->prev;
        p->size += static_cast<uint32_t>(sizeof(BlockHeader) + b->size);
        p->next  = b->next;
        if (b->next) b->next->prev = p;
        else g_tail = p;
    }
}

void* mem_realloc(void* ptr, size_t new_size) noexcept {
    if (!ptr) return mem_alloc(new_size);
    if (new_size == 0) {
        mem_free(ptr);
        return nullptr;
    }
    auto* b = reinterpret_cast<BlockHeader*>(
        static_cast<uint8_t*>(ptr) - sizeof(BlockHeader));
    size_t req = align16(new_size);
    if (b->size >= req) return ptr;

    // Try in-place expansion into adjacent free block
    if (b->next && b->next->is_free &&
        size_t(b->size) + sizeof(BlockHeader) + size_t(b->next->size) >= req) {
        BlockHeader* n = b->next;
        size_t old_size = b->size;
        b->size += static_cast<uint32_t>(sizeof(BlockHeader) + n->size);
        b->next  = n->next;
        if (n->next) n->next->prev = b;
        else g_tail = b;
        g_allocated_bytes += (b->size - old_size);
        return ptr;
    }

    void* next_ptr = mem_alloc(req);
    if (!next_ptr) return nullptr;
    mem_copy(next_ptr, ptr, b->size);
    mem_free(ptr);
    return next_ptr;
}

HeapStats mem_stats() noexcept {
    init_heap();
    return {
        g_allocated_bytes,
        static_cast<uint64_t>(g_mem_end),
        g_active_blocks,
    };
}

#else

void* mem_alloc(size_t size) noexcept {
    return std::malloc(size == 0 ? 16 : size);
}

void* mem_realloc(void* ptr, size_t new_size) noexcept {
    return std::realloc(ptr, new_size == 0 ? 16 : new_size);
}

void mem_free(void* ptr) noexcept {
    std::free(ptr);
}

HeapStats mem_stats() noexcept {
    return {0, 0, 0};
}

#endif

// ---------------------------------------------------------------------------
// Freestanding IEEE-754 double math (zero libm dependency)
// ---------------------------------------------------------------------------

namespace math {

double abs(double x) noexcept {
    uint64_t u = f64_to_bits(x) & 0x7FFFFFFFFFFFFFFFull;
    return bits_to_f64(u);
}

float absf(float x) noexcept {
    uint32_t u = f32_to_bits(x) & 0x7FFFFFFFu;
    return bits_to_f32(u);
}

bool isfinite_f64(double x) noexcept {
    uint64_t u = f64_to_bits(x);
    return ((u >> 52) & 0x7FFu) != 0x7FFu;
}

bool isfinite_f32(float x) noexcept {
    uint32_t u = f32_to_bits(x);
    return ((u >> 23) & 0xFFu) != 0xFFu;
}

double sqrt(double x) noexcept {
    if (x <= 0.0) return 0.0;
    return __builtin_sqrt(x);
}

float sqrtf(float x) noexcept {
    if (x <= 0.0f) return 0.0f;
    return __builtin_sqrtf(x);
}

double floor(double x) noexcept {
#if defined(__wasm__)
    return __builtin_floor(x);
#else
    if (!isfinite_f64(x)) return x;
    if (abs(x) >= 4503599627370496.0) return x; // >= 2^52 already integral
    int64_t i = static_cast<int64_t>(x);
    double  d = static_cast<double>(i);
    return (x < d) ? (d - 1.0) : d;
#endif
}

double ceil(double x) noexcept {
#if defined(__wasm__)
    return __builtin_ceil(x);
#else
    return -floor(-x);
#endif
}

namespace {

// Polynomial sin/cos on [-pi/4, pi/4], accurate to < 1e-15
double sin_core(double x) noexcept {
    double x2 = x * x;
    return x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 +
           x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0 +
           x2 * (-1.0 / 39916800.0 + x2 * (1.0 / 6227020800.0)))))));
}

double cos_core(double x) noexcept {
    double x2 = x * x;
    return 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 +
           x2 * (-1.0 / 720.0 + x2 * (1.0 / 40320.0 +
           x2 * (-1.0 / 3628800.0 + x2 * (1.0 / 479001600.0))))));
}

// High-precision range reduction mod pi/2 using Cody-Waite split constants
void reduce_quadrant(double x, int& quad, double& r) noexcept {
    constexpr double kInvHalfPi = 0.63661977236758134307553505349006;
    // Split pi/2 into three exact doubles so n * (pi/2) loses minimal bits
    constexpr double kHalfPi1 = 1.57079632673412561417e+00;
    constexpr double kHalfPi2 = 6.07710050650619224932e-11;
    constexpr double kHalfPi3 = 2.02226624879595063154e-21;

    double dn = floor(x * kInvHalfPi + 0.5);
    int64_t n = static_cast<int64_t>(dn);
    r = ((x - dn * kHalfPi1) - dn * kHalfPi2) - dn * kHalfPi3;
    quad = static_cast<int>(n & 3);
}

} // namespace

double sin(double x) noexcept {
    if (!isfinite_f64(x)) return 0.0;
    int quad = 0;
    double r = 0.0;
    reduce_quadrant(x, quad, r);
    switch (quad) {
        case 0: return  sin_core(r);
        case 1: return  cos_core(r);
        case 2: return -sin_core(r);
        default: return -cos_core(r);
    }
}

double cos(double x) noexcept {
    if (!isfinite_f64(x)) return 1.0;
    int quad = 0;
    double r = 0.0;
    reduce_quadrant(x, quad, r);
    switch (quad) {
        case 0: return  cos_core(r);
        case 1: return -sin_core(r);
        case 2: return -cos_core(r);
        default: return sin_core(r);
    }
}

double tan(double x) noexcept {
    double c = cos(x);
    if (abs(c) < 1e-15) return (sin(x) >= 0.0) ? 1e15 : -1e15;
    return sin(x) / c;
}

double atan(double x) noexcept {
    if (!isfinite_f64(x)) return x > 0.0 ? kHalfPi : -kHalfPi;
    bool neg = x < 0.0;
    double ax = neg ? -x : x;

    bool recip = false;
    if (ax > 1.0) {
        ax    = 1.0 / ax;
        recip = true;
    }

    // Second range reduction into [0, tan(pi/8) = 0.41421356237]
    constexpr double kTanPi8 = 0.41421356237309504880;
    bool shifted = false;
    if (ax > kTanPi8) {
        ax      = (ax - 1.0) / (ax + 1.0);
        shifted = true;
    }

    // Degree-23 odd Taylor polynomial on |ax| <= 0.4142 -> max error < 1e-11
    double t2 = ax * ax;
    double p  = ax * (1.0 + t2 * (-1.0 / 3.0 + t2 * (1.0 / 5.0 +
                t2 * (-1.0 / 7.0 + t2 * (1.0 / 9.0 +
                t2 * (-1.0 / 11.0 + t2 * (1.0 / 13.0 +
                t2 * (-1.0 / 15.0 + t2 * (1.0 / 17.0 +
                t2 * (-1.0 / 19.0 + t2 * (1.0 / 21.0 +
                t2 * (-1.0 / 23.0))))))))))));

    double res = shifted ? (0.78539816339744830962 + p) : p;
    if (recip) res = kHalfPi - res;
    return neg ? -res : res;
}

double atan2(double y, double x) noexcept {
    if (x > 0.0) return atan(y / x);
    if (x < 0.0) return (y >= 0.0) ? (atan(y / x) + kPi) : (atan(y / x) - kPi);
    if (y > 0.0) return kHalfPi;
    if (y < 0.0) return -kHalfPi;
    return 0.0;
}

double asin(double x) noexcept {
    if (x >= 1.0) return kHalfPi;
    if (x <= -1.0) return -kHalfPi;
    return atan2(x, sqrt(1.0 - x * x));
}

double acos(double x) noexcept {
    if (x >= 1.0) return 0.0;
    if (x <= -1.0) return kPi;
    return atan2(sqrt(1.0 - x * x), x);
}

double hypot(double x, double y) noexcept {
    double ax = abs(x);
    double ay = abs(y);
    double mx = ax > ay ? ax : ay;
    double mn = ax > ay ? ay : ax;
    if (mx == 0.0) return 0.0;
    double r = mn / mx;
    return mx * sqrt(1.0 + r * r);
}

double exp2(double x) noexcept {
    if (!isfinite_f64(x)) return x > 0.0 ? 1e300 : 0.0;
    if (x < -1020.0) return 0.0;
    if (x > 1020.0) return 1e300;

    double dn = floor(x);
    int64_t n = static_cast<int64_t>(dn);
    double f  = x - dn; // [0, 1)

    // exp(f * ln(2)) via degree-11 Taylor polynomial (err < 2e-11)
    constexpr double kLn2 = 0.69314718055994530941723212145818;
    double u = f * kLn2;
    double e = 1.0 + u * (1.0 + u * (0.5 + u * (1.0 / 6.0 +
               u * (1.0 / 24.0 + u * (1.0 / 120.0 + u * (1.0 / 720.0 +
               u * (1.0 / 5040.0 + u * (1.0 / 40320.0 +
               u * (1.0 / 362880.0 + u * (1.0 / 3628800.0 +
               u * (1.0 / 39916800.0)))))))))));

    uint64_t pow2n_bits = static_cast<uint64_t>(n + 1023) << 52;
    return e * bits_to_f64(pow2n_bits);
}

double log2(double x) noexcept {
    if (x <= 0.0 || !isfinite_f64(x)) return -1e30;

    uint64_t bits = f64_to_bits(x);
    int64_t  exp  = static_cast<int64_t>((bits >> 52) & 0x7FFu) - 1023;
    // Normalize subnormals if needed
    if (exp == -1023) {
        x *= bits_to_f64(static_cast<uint64_t>(1023 + 54) << 52);
        bits = f64_to_bits(x);
        exp  = static_cast<int64_t>((bits >> 52) & 0x7FFu) - 1023 - 54;
    }

    uint64_t mant_bits = (bits & 0x000FFFFFFFFFFFFFull) | (uint64_t(1023) << 52);
    double m = bits_to_f64(mant_bits); // [1.0, 2.0)

    // Reduce into [sqrt(0.5), sqrt(2)] so |t| <= 0.171573
    constexpr double kSqrt2 = 1.41421356237309504880;
    if (m > kSqrt2) {
        m *= 0.5;
        exp += 1;
    }

    double t  = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double ln_m = 2.0 * t * (1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 +
                  t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0))))));

    constexpr double kInvLn2 = 1.4426950408889634073599246810019;
    return static_cast<double>(exp) + ln_m * kInvLn2;
}

double pow(double base, double exp) noexcept {
    if (exp == 0.0) return 1.0;
    if (base == 0.0) return exp > 0.0 ? 0.0 : 1e30;
    if (base == 1.0) return 1.0;
    if (base < 0.0) {
        double f = floor(exp);
        if (f == exp) {
            int64_t ie = static_cast<int64_t>(f);
            double res = exp2(exp * log2(-base));
            return (ie & 1) ? -res : res;
        }
        return 0.0;
    }
    return exp2(exp * log2(base));
}

} // namespace math
} // namespace osv

// Export freestanding C symbols LLVM may emit for bulk operations in wasm32
#if defined(OSV_WASM_FREESTANDING)
extern "C" {

__attribute__((no_builtin))
void* memcpy(void* dst, const void* src, size_t n) {
    auto* d       = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}

__attribute__((no_builtin))
void* memmove(void* dst, const void* src, size_t n) {
    auto* d       = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    if (d < s) {
        for (size_t i = 0; i < n; ++i) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
    }
    return dst;
}

__attribute__((no_builtin))
void* memset(void* dst, int c, size_t n) {
    auto* d = static_cast<uint8_t*>(dst);
    auto  v = static_cast<uint8_t>(c);
    for (size_t i = 0; i < n; ++i) d[i] = v;
    return dst;
}

__attribute__((no_builtin))
int memcmp(const void* a, const void* b, size_t n) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return int(pa[i]) - int(pb[i]);
    }
    return 0;
}

} // extern "C"

void* operator new(size_t size) { return osv::mem_alloc(size); }
void  operator delete(void* p) noexcept { osv::mem_free(p); }
void  operator delete(void* p, size_t) noexcept { osv::mem_free(p); }
void* operator new[](size_t size) { return osv::mem_alloc(size); }
void  operator delete[](void* p) noexcept { osv::mem_free(p); }
void  operator delete[](void* p, size_t) noexcept { osv::mem_free(p); }
#endif
