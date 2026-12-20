/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX2_CAST_H_ACTIVE
#define MATHLIB_AVX2_CAST_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <immintrin.h>

#include <cstdint>

#include "../vec_base.h"
#include "double.h"
#include "float.h"
#include "int.h"

namespace MATHLIB_NAMESPACE {

template <>
struct CastImpl<float, double> {
  static inline Vec<float> apply(const Vec<double>& src) {
    return _mm256_castpd_ps(src);
  }
};

template <>
struct CastImpl<float, int32_t> {
  static inline Vec<float> apply(const Vec<int32_t>& src) {
    return _mm256_castsi256_ps(src);
  }
};

template <>
struct CastImpl<float, uint32_t> {
  static inline Vec<float> apply(const Vec<uint32_t>& src) {
    return _mm256_castsi256_ps(src);
  }
};

template <>
struct CastImpl<float, int64_t> {
  static inline Vec<float> apply(const Vec<int64_t>& src) {
    return _mm256_castsi256_ps(src);
  }
};

template <>
struct CastImpl<double, float> {
  static inline Vec<double> apply(const Vec<float>& src) {
    return _mm256_castps_pd(src);
  }
};

template <>
struct CastImpl<double, int32_t> {
  static inline Vec<double> apply(const Vec<int32_t>& src) {
    return _mm256_castsi256_pd(src);
  }
};

template <>
struct CastImpl<double, uint32_t> {
  static inline Vec<double> apply(const Vec<uint32_t>& src) {
    return _mm256_castsi256_pd(src);
  }
};

template <>
struct CastImpl<double, int64_t> {
  static inline Vec<double> apply(const Vec<int64_t>& src) {
    return _mm256_castsi256_pd(src);
  }
};

template <>
struct CastImpl<int32_t, float> {
  static inline Vec<int32_t> apply(const Vec<float>& src) {
    return _mm256_castps_si256(src);
  }
};

template <>
struct CastImpl<int32_t, double> {
  static inline Vec<int32_t> apply(const Vec<double>& src) {
    return _mm256_castpd_si256(src);
  }
};

template <>
struct CastImpl<int32_t, uint32_t> {
  static inline Vec<int32_t> apply(const Vec<uint32_t>& src) {
    return static_cast<__m256i>(src);
  }
};

template <>
struct CastImpl<int32_t, int64_t> {
  static inline Vec<int32_t> apply(const Vec<int64_t>& src) {
    return static_cast<__m256i>(src);
  }
};

template <>
struct CastImpl<uint32_t, float> {
  static inline Vec<uint32_t> apply(const Vec<float>& src) {
    return _mm256_castps_si256(src);
  }
};

template <>
struct CastImpl<uint32_t, double> {
  static inline Vec<uint32_t> apply(const Vec<double>& src) {
    return _mm256_castpd_si256(src);
  }
};

template <>
struct CastImpl<uint32_t, int32_t> {
  static inline Vec<uint32_t> apply(const Vec<int32_t>& src) {
    return static_cast<__m256i>(src);
  }
};

template <>
struct CastImpl<uint32_t, int64_t> {
  static inline Vec<uint32_t> apply(const Vec<int64_t>& src) {
    return static_cast<__m256i>(src);
  }
};

template <>
struct CastImpl<int64_t, float> {
  static inline Vec<int64_t> apply(const Vec<float>& src) {
    return _mm256_castps_si256(src);
  }
};

template <>
struct CastImpl<int64_t, double> {
  static inline Vec<int64_t> apply(const Vec<double>& src) {
    return _mm256_castpd_si256(src);
  }
};

template <>
struct CastImpl<int64_t, int32_t> {
  static inline Vec<int64_t> apply(const Vec<int32_t>& src) {
    return static_cast<__m256i>(src);
  }
};

template <>
struct CastImpl<int64_t, uint32_t> {
  static inline Vec<int64_t> apply(const Vec<uint32_t>& src) {
    return static_cast<__m256i>(src);
  }
};

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX2_CAST_H_ACTIVE
