/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX512_CAST_H_ACTIVE
#define MATHLIB_AVX512_CAST_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <immintrin.h>

#include <stdint.h>
#include "../vec_base.h"
#include "double.h"
#include "float.h"
#include "int.h"

namespace MATHLIB_NAMESPACE {

#define MATHLIB_AVX512_CAST(DST, SRC, EXPR)           \
  template <>                                         \
  struct CastImpl<DST, SRC> {                         \
    static inline Vec<DST> apply(const Vec<SRC>& v) { \
      return EXPR;                                    \
    }                                                 \
  };

MATHLIB_AVX512_CAST(float, double, _mm512_castpd_ps(v))
MATHLIB_AVX512_CAST(float, int32_t, _mm512_castsi512_ps(v))
MATHLIB_AVX512_CAST(float, uint32_t, _mm512_castsi512_ps(v))
MATHLIB_AVX512_CAST(float, int64_t, _mm512_castsi512_ps(v))

MATHLIB_AVX512_CAST(double, float, _mm512_castps_pd(v))
MATHLIB_AVX512_CAST(double, int32_t, _mm512_castsi512_pd(v))
MATHLIB_AVX512_CAST(double, uint32_t, _mm512_castsi512_pd(v))
MATHLIB_AVX512_CAST(double, int64_t, _mm512_castsi512_pd(v))

MATHLIB_AVX512_CAST(int32_t, float, _mm512_castps_si512(v))
MATHLIB_AVX512_CAST(int32_t, double, _mm512_castpd_si512(v))
MATHLIB_AVX512_CAST(int32_t, uint32_t, static_cast<__m512i>(v))
MATHLIB_AVX512_CAST(int32_t, int64_t, static_cast<__m512i>(v))

MATHLIB_AVX512_CAST(uint32_t, float, _mm512_castps_si512(v))
MATHLIB_AVX512_CAST(uint32_t, double, _mm512_castpd_si512(v))
MATHLIB_AVX512_CAST(uint32_t, int32_t, static_cast<__m512i>(v))
MATHLIB_AVX512_CAST(uint32_t, int64_t, static_cast<__m512i>(v))

MATHLIB_AVX512_CAST(int64_t, float, _mm512_castps_si512(v))
MATHLIB_AVX512_CAST(int64_t, double, _mm512_castpd_si512(v))
MATHLIB_AVX512_CAST(int64_t, int32_t, static_cast<__m512i>(v))
MATHLIB_AVX512_CAST(int64_t, uint32_t, static_cast<__m512i>(v))

#undef MATHLIB_AVX512_CAST

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX512_CAST_H_ACTIVE
