/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_NEON_CONVERT_H_ACTIVE
#define MATHLIB_NEON_CONVERT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_ARM64) || defined(_M_ARM64EC))
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif

#include "../vec_base.h"
#include "../vec_n.h"
#include "double.h"
#include "float.h"
#include "int.h"

namespace MATHLIB_NAMESPACE {

template <>
struct VecConvert<float, 1, int32_t, 1> {
  static inline Vec<float> apply(const Vec<int32_t>& src) {
    return vcvtq_f32_s32(src);
  }
};

// Truncates toward zero.
template <>
struct VecConvert<int64_t, 1, double, 1> {
  static inline Vec<int64_t> apply(const Vec<double>& src) {
    return vcvtq_s64_f64(src);
  }
};

template <>
struct VecConvert<double, 2, float, 1> {
  static inline VecN<double, 2> apply(const VecN<float, 1>& src) {
    const float32x4_t f32 = src[0];
    return VecN<double, 2>(
        vcvt_f64_f32(vget_low_f32(f32)), vcvt_high_f64_f32(f32));
  }
};

template <>
struct VecConvert<float, 1, double, 2> {
  static inline Vec<float> apply(const VecN<double, 2>& src) {
    return vcvt_high_f32_f64(vcvt_f32_f64(src[0]), src[1]);
  }
};

// Truncates toward zero.
template <>
inline Vec<int32_t> convert_to_int_of_same_size<float>(const Vec<float>& src) {
  return vcvtq_s32_f32(src);
}

template <>
inline Vec<int64_t> convert_to_int_of_same_size<double>(
    const Vec<double>& src) {
  return vcvtq_s64_f64(src);
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_NEON_CONVERT_H_ACTIVE
