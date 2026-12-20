/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX2_INT_H_ACTIVE
#define MATHLIB_AVX2_INT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <immintrin.h>

#include <cstdint>

#include "../vec_base.h"

namespace MATHLIB_NAMESPACE {

template <>
class Vec<int32_t> {
 public:
  using value_type = int32_t;

  static constexpr int size() {
    return 8;
  }

  Vec() : values(_mm256_setzero_si256()) {}
  Vec(__m256i v) : values(v) {}
  Vec(int32_t v) : values(_mm256_set1_epi32(v)) {}

  operator __m256i() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
  }

  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), values);
  }

  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return _mm256_blendv_epi8(a.values, b.values, mask.values);
  }

 private:
  __m256i values;
};

template <>
class Vec<uint32_t> {
 public:
  using value_type = uint32_t;

  static constexpr int size() {
    return 8;
  }

  Vec() : values(_mm256_setzero_si256()) {}
  Vec(__m256i v) : values(v) {}
  Vec(uint32_t v) : values(_mm256_set1_epi32(v)) {}

  operator __m256i() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
  }

  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), values);
  }

  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return _mm256_blendv_epi8(a.values, b.values, mask.values);
  }

 private:
  __m256i values;
};

template <>
class Vec<int64_t> {
 public:
  using value_type = int64_t;

  static constexpr int size() {
    return 4;
  }

  Vec() : values(_mm256_setzero_si256()) {}
  Vec(__m256i v) : values(v) {}
  Vec(int64_t v) : values(_mm256_set1_epi64x(v)) {}

  operator __m256i() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
  }

  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), values);
  }

  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return _mm256_blendv_epi8(a.values, b.values, mask.values);
  }

 private:
  __m256i values;
};

namespace detail {

inline __m256i invert(__m256i v) {
  return _mm256_xor_si256(v, _mm256_set1_epi32(-1));
}

// AVX2 has signed compares only; flipping the sign bit maps unsigned order
// onto signed order.
inline __m256i cmpgt_epu32(__m256i a, __m256i b) {
  const __m256i bias = _mm256_set1_epi32(INT32_MIN);
  return _mm256_cmpgt_epi32(
      _mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias));
}

} // namespace detail

inline Vec<int32_t> operator+(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_add_epi32(a, b);
}

inline Vec<int32_t> operator-(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_sub_epi32(a, b);
}

inline Vec<int32_t> operator&(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_and_si256(a, b);
}

inline Vec<int32_t> operator|(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_or_si256(a, b);
}

inline Vec<int32_t> operator^(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_xor_si256(a, b);
}

inline Vec<int32_t> operator~(const Vec<int32_t>& a) {
  return detail::invert(a);
}

inline Vec<uint32_t> operator+(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return _mm256_add_epi32(a, b);
}

inline Vec<uint32_t> operator-(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return _mm256_sub_epi32(a, b);
}

inline Vec<uint32_t> operator&(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return _mm256_and_si256(a, b);
}

inline Vec<uint32_t> operator|(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return _mm256_or_si256(a, b);
}

inline Vec<uint32_t> operator^(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return _mm256_xor_si256(a, b);
}

inline Vec<uint32_t> operator~(const Vec<uint32_t>& a) {
  return detail::invert(a);
}

inline Vec<int64_t> operator+(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_add_epi64(a, b);
}

inline Vec<int64_t> operator-(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_sub_epi64(a, b);
}

inline Vec<int64_t> operator&(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_and_si256(a, b);
}

inline Vec<int64_t> operator|(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_or_si256(a, b);
}

inline Vec<int64_t> operator^(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_xor_si256(a, b);
}

inline Vec<int64_t> operator~(const Vec<int64_t>& a) {
  return detail::invert(a);
}

inline Vec<int32_t> operator==(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_cmpeq_epi32(a, b);
}

inline Vec<int32_t> operator!=(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return detail::invert(_mm256_cmpeq_epi32(a, b));
}

inline Vec<int32_t> operator<(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_cmpgt_epi32(b, a);
}

inline Vec<int32_t> operator<=(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return detail::invert(_mm256_cmpgt_epi32(a, b));
}

inline Vec<int32_t> operator>(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_cmpgt_epi32(a, b);
}

inline Vec<int32_t> operator>=(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return detail::invert(_mm256_cmpgt_epi32(b, a));
}

inline Vec<uint32_t> operator==(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return _mm256_cmpeq_epi32(a, b);
}

inline Vec<uint32_t> operator!=(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return detail::invert(_mm256_cmpeq_epi32(a, b));
}

inline Vec<uint32_t> operator<(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return detail::cmpgt_epu32(b, a);
}

inline Vec<uint32_t> operator<=(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return detail::invert(detail::cmpgt_epu32(a, b));
}

inline Vec<uint32_t> operator>(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return detail::cmpgt_epu32(a, b);
}

inline Vec<uint32_t> operator>=(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return detail::invert(detail::cmpgt_epu32(b, a));
}

inline Vec<int64_t> operator==(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_cmpeq_epi64(a, b);
}

inline Vec<int64_t> operator!=(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return detail::invert(_mm256_cmpeq_epi64(a, b));
}

inline Vec<int64_t> operator<(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_cmpgt_epi64(b, a);
}

inline Vec<int64_t> operator<=(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return detail::invert(_mm256_cmpgt_epi64(a, b));
}

inline Vec<int64_t> operator>(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_cmpgt_epi64(a, b);
}

inline Vec<int64_t> operator>=(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return detail::invert(_mm256_cmpgt_epi64(b, a));
}

// Counts outside [0, 31] give 0 for <<, the sign fill for signed >> and 0 for
// unsigned >>.
inline Vec<int32_t> operator<<(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_sllv_epi32(a, b);
}

inline Vec<int32_t> operator>>(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return _mm256_srav_epi32(a, b);
}

inline Vec<uint32_t> operator<<(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return _mm256_sllv_epi32(a, b);
}

inline Vec<uint32_t> operator>>(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return _mm256_srlv_epi32(a, b);
}

inline Vec<int64_t> operator<<(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return _mm256_sllv_epi64(a, b);
}

// AVX2 has no 64-bit arithmetic right shift. Counts outside [0, 64] are
// clamped to 64, giving -1 for negative input and 0 otherwise; the logical
// shift's vacated bits are then refilled with the sign.
inline Vec<int64_t> operator>>(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  const __m256i zero = _mm256_set1_epi64x(0);
  const __m256i max_shift = _mm256_set1_epi64x(64);
  const __m256i mask = _mm256_or_si256(
      _mm256_cmpgt_epi64(zero, b), _mm256_cmpgt_epi64(b, max_shift));
  const __m256i shift = _mm256_blendv_epi8(b, max_shift, mask);
  const __m256i sign_bits = _mm256_cmpgt_epi64(zero, a);
  const __m256i sign_shift = _mm256_sub_epi64(max_shift, shift);
  const __m256i sign_ext = _mm256_sllv_epi64(sign_bits, sign_shift);
  return _mm256_or_si256(_mm256_srlv_epi64(a, shift), sign_ext);
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX2_INT_H_ACTIVE
