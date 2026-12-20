/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX512_INT_H_ACTIVE
#define MATHLIB_AVX512_INT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <stdint.h>

#include <immintrin.h>

#include "../vec_base.h"

namespace MATHLIB_NAMESPACE {

#define MATHLIB_AVX512_INT_VEC(T, LANES, SET1)                      \
  template <>                                                       \
  class Vec<T> {                                                    \
   public:                                                          \
    using value_type = T;                                           \
    static constexpr int size() {                                   \
      return LANES;                                                 \
    }                                                               \
    Vec() : values(_mm512_setzero_si512()) {}                       \
    Vec(__m512i v) : values(v) {}                                   \
    Vec(T v) : values(SET1(v)) {}                                   \
    operator __m512i() const {                                      \
      return values;                                                \
    }                                                               \
    static Vec loadu(const void* ptr) {                             \
      return _mm512_loadu_si512(ptr);                               \
    }                                                               \
    value_type operator[](int i) const {                            \
      return reinterpret_cast<const value_type*>(&values)[i];       \
    }                                                               \
    value_type& operator[](int i) {                                 \
      return reinterpret_cast<value_type*>(&values)[i];             \
    }                                                               \
    void store(void* ptr) const {                                   \
      _mm512_storeu_si512(ptr, values);                             \
    }                                                               \
    static Vec blendv(const Vec& a, const Vec& b, const Vec& mask); \
                                                                    \
   private:                                                         \
    __m512i values;                                                 \
  };

MATHLIB_AVX512_INT_VEC(int32_t, 16, _mm512_set1_epi32)
MATHLIB_AVX512_INT_VEC(uint32_t, 16, _mm512_set1_epi32)
MATHLIB_AVX512_INT_VEC(int64_t, 8, _mm512_set1_epi64)
#undef MATHLIB_AVX512_INT_VEC

inline Vec<int32_t> Vec<int32_t>::blendv(
    const Vec<int32_t>& a,
    const Vec<int32_t>& b,
    const Vec<int32_t>& mask) {
  const __mmask16 m =
      _mm512_cmp_epi32_mask(mask, _mm512_set1_epi32(0xFFFFFFFF), _MM_CMPINT_EQ);
  return _mm512_mask_blend_epi32(m, a, b);
}

// Lanes whose mask has bit 0 set select b, as the generic blendv does.
inline Vec<uint32_t> Vec<uint32_t>::blendv(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b,
    const Vec<uint32_t>& mask) {
  const __mmask16 m = _mm512_test_epi32_mask(mask, _mm512_set1_epi32(1));
  return _mm512_mask_blend_epi32(m, a, b);
}

inline Vec<int64_t> Vec<int64_t>::blendv(
    const Vec<int64_t>& a,
    const Vec<int64_t>& b,
    const Vec<int64_t>& mask) {
  const __mmask8 m = _mm512_cmp_epi64_mask(
      mask, _mm512_set1_epi64(0xFFFFFFFFFFFFFFFF), _MM_CMPINT_EQ);
  return _mm512_mask_blend_epi64(m, a, b);
}

#define MATHLIB_AVX512_INT_BITWISE(T)                         \
  inline Vec<T> operator&(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_and_si512(a, b);                            \
  }                                                           \
  inline Vec<T> operator|(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_or_si512(a, b);                             \
  }                                                           \
  inline Vec<T> operator^(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_xor_si512(a, b);                            \
  }                                                           \
  inline Vec<T> operator~(const Vec<T>& a) {                  \
    return _mm512_xor_si512(a, _mm512_set1_epi32(-1));        \
  }

MATHLIB_AVX512_INT_BITWISE(int32_t)
MATHLIB_AVX512_INT_BITWISE(uint32_t)
MATHLIB_AVX512_INT_BITWISE(int64_t)
#undef MATHLIB_AVX512_INT_BITWISE

// BITS is 32 or 64, SIGN is epi (signed compare) or epu (unsigned compare),
// SHR is the right shift: srav (arithmetic) or srlv (logical).
#define MATHLIB_AVX512_INT_OPS(T, BITS, SIGN, SHR)             \
  inline Vec<T> operator+(const Vec<T>& a, const Vec<T>& b) {  \
    return _mm512_add_epi##BITS(a, b);                         \
  }                                                            \
  inline Vec<T> operator-(const Vec<T>& a, const Vec<T>& b) {  \
    return _mm512_sub_epi##BITS(a, b);                         \
  }                                                            \
  inline Vec<T> operator<<(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_sllv_epi##BITS(a, b);                        \
  }                                                            \
  inline Vec<T> operator>>(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_##SHR##_epi##BITS(a, b);                     \
  }                                                            \
  inline Vec<T> operator==(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_maskz_set1_epi##BITS(                        \
        _mm512_cmpeq_##SIGN##BITS##_mask(a, b), -1);           \
  }                                                            \
  inline Vec<T> operator!=(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_maskz_set1_epi##BITS(                        \
        _mm512_cmpneq_##SIGN##BITS##_mask(a, b), -1);          \
  }                                                            \
  inline Vec<T> operator<(const Vec<T>& a, const Vec<T>& b) {  \
    return _mm512_maskz_set1_epi##BITS(                        \
        _mm512_cmplt_##SIGN##BITS##_mask(a, b), -1);           \
  }                                                            \
  inline Vec<T> operator<=(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_maskz_set1_epi##BITS(                        \
        _mm512_cmple_##SIGN##BITS##_mask(a, b), -1);           \
  }                                                            \
  inline Vec<T> operator>(const Vec<T>& a, const Vec<T>& b) {  \
    return _mm512_maskz_set1_epi##BITS(                        \
        _mm512_cmpgt_##SIGN##BITS##_mask(a, b), -1);           \
  }                                                            \
  inline Vec<T> operator>=(const Vec<T>& a, const Vec<T>& b) { \
    return _mm512_maskz_set1_epi##BITS(                        \
        _mm512_cmpge_##SIGN##BITS##_mask(a, b), -1);           \
  }

MATHLIB_AVX512_INT_OPS(int32_t, 32, epi, srav)
MATHLIB_AVX512_INT_OPS(uint32_t, 32, epu, srlv)
MATHLIB_AVX512_INT_OPS(int64_t, 64, epi, srav)
#undef MATHLIB_AVX512_INT_OPS

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX512_INT_H_ACTIVE
