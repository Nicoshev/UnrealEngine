/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX512_CONVERT_H_ACTIVE
#define MATHLIB_AVX512_CONVERT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <immintrin.h>

#include <stdint.h>
#include "../vec_base.h"
#include "../vec_n.h"
#include "double.h"
#include "float.h"
#include "int.h"

namespace MATHLIB_NAMESPACE {

template <>
struct VecConvert<float, 1, int32_t, 1> {
  static inline Vec<float> apply(const Vec<int32_t>& src) {
    return _mm512_cvtepi32_ps(src);
  }
};

template <>
struct VecConvert<int64_t, 1, double, 1> {
  static inline Vec<int64_t> apply(const Vec<double>& src) {
    return _mm512_cvttpd_epi64(src);
  }
};

template <>
struct VecConvert<double, 2, float, 1> {
  static inline VecN<double, 2> apply(const VecN<float, 1>& src) {
    const __m512 v = src[0];
    return VecN<double, 2>(
        Vec<double>(_mm512_cvtps_pd(_mm512_castps512_ps256(v))),
        Vec<double>(_mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1))));
  }
};

template <>
struct VecConvert<float, 1, double, 2> {
  static inline Vec<float> apply(const VecN<double, 2>& src) {
    return _mm512_insertf32x8(
        _mm512_castps256_ps512(_mm512_cvtpd_ps(src[0])),
        _mm512_cvtpd_ps(src[1]),
        1);
  }
};

template <>
inline Vec<int32_t> convert_to_int_of_same_size<float>(const Vec<float>& src) {
  return _mm512_cvttps_epi32(src);
}

// Rounds in the current rounding mode rather than truncating, as ATen's
// AVX512 specialization does.
template <>
inline Vec<int64_t> convert_to_int_of_same_size<double>(
    const Vec<double>& src) {
  return _mm512_cvtpd_epi64(src);
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX512_CONVERT_H_ACTIVE
