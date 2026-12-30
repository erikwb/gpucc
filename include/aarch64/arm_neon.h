#ifndef GPUCC_ARM_NEON_H
#define GPUCC_ARM_NEON_H
#include <stdint.h>

#ifndef __ARM_NEON
#error ARM NEON requires SIMD registers
#endif

// Little-endian 128-bit register storage. The compiler recognizes this
// reserved member pair for short-vector arguments, returns and bitwise XOR.
typedef struct __attribute__((aligned(16))) {
    uint64_t __gpucc_neon_lo, __gpucc_neon_hi;
} uint64x2_t;
typedef uint64x2_t poly64x2_t;
typedef uint64x2_t poly128_t;
typedef uint64x2_t uint8x16_t;
typedef uint64x2_t uint16x8_t;
typedef uint64x2_t uint32x4_t;
typedef struct { uint64_t __gpucc_neon_d; } uint32x2_t;
typedef struct { uint32x4_t val[2]; } uint32x4x2_t;
typedef uint64_t poly64_t;
typedef struct { uint8x16_t val[4]; } uint8x16x4_t;

static inline uint8x16x4_t vld4q_u8(const uint8_t *p) {
    uint8x16x4_t v;
    __builtin_gpucc_ld4q_u8(p, &v);
    return v;
}
static inline void vst4q_u8(uint8_t *p, uint8x16x4_t v) {
    __builtin_gpucc_st4q_u8(p, &v);
}

static inline uint64x2_t vld1q_u64(const uint64_t *p) {
    uint64x2_t v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
static inline uint8x16_t vld1q_u8(const uint8_t *p) {
    uint8x16_t v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
static inline uint64x2_t vreinterpretq_u64_u8(uint8x16_t v) { return v; }
static inline uint64x2_t vreinterpretq_u64_p128(poly128_t v) { return v; }
static inline poly64x2_t vreinterpretq_p64_u64(uint64x2_t v) { return v; }
static inline uint32x4_t vreinterpretq_u32_u64(uint64x2_t v) { return v; }
static inline uint64x2_t vreinterpretq_u64_u32(uint32x4_t v) { return v; }
static inline uint32x4_t vreinterpretq_u32_u8(uint8x16_t v) { return v; }
static inline uint8x16_t vreinterpretq_u8_u32(uint32x4_t v) { return v; }
static inline uint32x4_t vreinterpretq_u32_u16(uint16x8_t v) { return v; }
static inline uint16x8_t vreinterpretq_u16_u32(uint32x4_t v) { return v; }
static inline uint32x4_t vld1q_u32(const uint32_t *p) {
    uint32x4_t v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
static inline uint32x4_t vld1q_dup_u32(const uint32_t *p) {
    uint64_t x = *p;
    x |= x << 32;
    uint32x4_t v = { x, x };
    return v;
}
static inline void vst1q_u8(uint8_t *p, uint8x16_t v) {
    __builtin_memcpy(p, &v, 16);
}
static inline void vst1q_u32(uint32_t *p, uint32x4_t v) {
    __builtin_memcpy(p, &v, 16);
}
static inline void vst1q_u64(uint64_t *p, uint64x2_t v) {
    __builtin_memcpy(p, &v, 16);
}
static inline uint32x2_t vdup_n_u32(uint32_t x) {
    uint32x2_t v = { ((uint64_t)x << 32) | x };
    return v;
}
static inline uint64x2_t vdupq_n_u64(uint64_t x) {
    uint64x2_t v = { x, x };
    return v;
}
static inline uint64x2_t veorq_u64(uint64x2_t a, uint64x2_t b) { return a ^ b; }
#define vaddq_u64(a, b) __builtin_gpucc_add2d((a), (b))
#define vmulq_u32(a, b) __builtin_gpucc_mul4s((a), (b))
#define vshrq_n_u64(v, n) __builtin_gpucc_ushr2d((v), (n))
#define vmovn_u64(v) __builtin_gpucc_xtn2d((v))
#define vshrn_n_u64(v, n) __builtin_gpucc_shrn2d((v), (n))
#define vmlal_u32(acc, a, b) __builtin_gpucc_umlal2s((acc), (a), (b))
static inline uint32x4x2_t vuzpq_u32(uint32x4_t a, uint32x4_t b) {
    uint32x4x2_t pair;
    pair.val[0] = __builtin_gpucc_uzp1s(a, b);
    pair.val[1] = __builtin_gpucc_uzp2s(a, b);
    return pair;
}
static inline uint32x4_t vaddq_u32(uint32x4_t a, uint32x4_t b) {
    return __builtin_gpucc_add4s(a, b);
}
static inline uint32x4_t veorq_u32(uint32x4_t a, uint32x4_t b) { return a ^ b; }
static inline uint16x8_t vrev32q_u16(uint16x8_t v) { return __builtin_gpucc_rev32(v); }
#define vshlq_n_u32(v, n) __builtin_gpucc_shl4s((v), (n))
#define vsriq_n_u32(a, b, n) __builtin_gpucc_sri4s((a), (b), (n))
static inline uint32x4x2_t vtrnq_u32(uint32x4_t a, uint32x4_t b) {
    uint32x4x2_t pair;
    pair.val[0] = __builtin_gpucc_trn1s(a, b);
    pair.val[1] = __builtin_gpucc_trn2s(a, b);
    return pair;
}
static inline uint32x2_t vget_low_u32(uint32x4_t a) {
    uint32x2_t v = { a.__gpucc_neon_lo };
    return v;
}
static inline uint32x2_t vget_high_u32(uint32x4_t a) {
    uint32x2_t v = { a.__gpucc_neon_hi };
    return v;
}
static inline uint32x4_t vcombine_u32(uint32x2_t a, uint32x2_t b) {
    uint32x4_t v = { a.__gpucc_neon_d, b.__gpucc_neon_d };
    return v;
}
#ifdef __ARM_FEATURE_CRYPTO
static inline poly128_t vmull_p64(poly64_t a, poly64_t b) {
    poly128_t product;
    __builtin_gpucc_pmull64(a, b, &product);
    return product;
}
static inline poly128_t vmull_high_p64(poly64x2_t a, poly64x2_t b) {
    return vmull_p64(a.__gpucc_neon_hi, b.__gpucc_neon_hi);
}
#endif
static inline uint64_t vgetq_lane_u64(uint64x2_t v, int lane) {
    return lane ? v.__gpucc_neon_hi : v.__gpucc_neon_lo;
}
static inline uint64x2_t vextq_u64(uint64x2_t a, uint64x2_t b, int lane) {
    if (!lane) return a;
    uint64x2_t v = { a.__gpucc_neon_hi, b.__gpucc_neon_lo };
    return v;
}
#endif
