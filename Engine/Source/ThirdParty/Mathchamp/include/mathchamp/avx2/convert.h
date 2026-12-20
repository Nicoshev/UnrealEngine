/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX2_CONVERT_H_ACTIVE
#define MATHLIB_AVX2_CONVERT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <immintrin.h>

#include <cstdint>

#include "../vec_base.h"
#include "../vec_n.h"
#include "double.h"
#include "float.h"
#include "int.h"

namespace MATHLIB_NAMESPACE {

template <>
inline Vec<int32_t> convert_to_int_of_same_size<float>(const Vec<float>& src) {
  return _mm256_cvttps_epi32(src);
}

// AVX2 has no double-to-int64 convert. The truncated value is split into
// 32-bit halves so that each lands inside the magic-number trick's exact
// range; every step is exact for |src| < 2^63.
template <>
inline Vec<int64_t> convert_to_int_of_same_size<double>(
    const Vec<double>& src) {
  const int trunc = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
  const __m256d magic = _mm256_set1_pd(0x0018000000000000);
  const __m256d t = _mm256_round_pd(src, trunc);
  const __m256d hi =
      _mm256_round_pd(_mm256_mul_pd(t, _mm256_set1_pd(0x1p-32)), trunc);
  const __m256d lo = _mm256_fnmadd_pd(hi, _mm256_set1_pd(0x1p32), t);
  const auto to_i64 = [magic](__m256d v) {
    return _mm256_sub_epi64(
        _mm256_castpd_si256(_mm256_add_pd(v, magic)),
        _mm256_castpd_si256(magic));
  };
  return _mm256_add_epi64(_mm256_slli_epi64(to_i64(hi), 32), to_i64(lo));
}

template <>
struct VecConvert<float, 1, int32_t, 1> {
  static inline Vec<float> apply(const Vec<int32_t>& src) {
    return _mm256_cvtepi32_ps(src);
  }
};

template <>
struct VecConvert<int64_t, 1, double, 1> {
  static inline Vec<int64_t> apply(const Vec<double>& src) {
    return convert_to_int_of_same_size<double>(src);
  }
};

template <>
struct VecConvert<double, 2, float, 1> {
  static inline VecN<double, 2> apply(const VecN<float, 1>& src) {
    const __m256 v = src[0];
    return VecN<double, 2>(
        Vec<double>(_mm256_cvtps_pd(_mm256_castps256_ps128(v))),
        Vec<double>(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1))));
  }
};

template <>
struct VecConvert<float, 1, double, 2> {
  static inline Vec<float> apply(const VecN<double, 2>& src) {
    const __m128 lo = _mm256_cvtpd_ps(src[0]);
    const __m128 hi = _mm256_cvtpd_ps(src[1]);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
  }
};

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX2_CONVERT_H_ACTIVE
