/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_SVE_CONVERT_H_ACTIVE
#define MATHLIB_SVE_CONVERT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <cstdint>

#include "../vec_base.h"
#include "../vec_n.h"
#include "double.h"
#include "float.h"
#include "helper.h"
#include "int.h"

namespace MATHLIB_NAMESPACE {

template <>
struct VecConvert<float, 1, int32_t, 1> {
  static inline Vec<float> apply(const Vec<int32_t>& src) {
    return svcvt_f32_s32_x(ptrue, src);
  }
};

// Truncating; out-of-range lanes saturate.
template <>
struct VecConvert<int64_t, 1, double, 1> {
  static inline Vec<int64_t> apply(const Vec<double>& src) {
    return svcvt_s64_f64_x(ptrue, src);
  }
};

// FCVT widens the even 32-bit elements, so each half is first spread over
// them by zipping it with itself: the low half of the lanes goes to [0], the
// high half to [1].
template <>
struct VecConvert<double, 2, float, 1> {
  static inline VecN<double, 2> apply(const VecN<float, 1>& src) {
    const svfloat32_t v = src[0];
    return VecN<double, 2>(
        Vec<double>(svcvt_f64_f32_x(ptrue, svzip1_f32(v, v))),
        Vec<double>(svcvt_f64_f32_x(ptrue, svzip2_f32(v, v))));
  }
};

// FCVT narrows into the even 32-bit elements; UZP1 packs them back in order.
template <>
struct VecConvert<float, 1, double, 2> {
  static inline Vec<float> apply(const VecN<double, 2>& src) {
    return svuzp1_f32(
        svcvt_f32_f64_x(ptrue, src[0]), svcvt_f32_f64_x(ptrue, src[1]));
  }
};

template <>
inline Vec<int32_t> convert_to_int_of_same_size<float>(const Vec<float>& src) {
  return svcvt_s32_f32_x(ptrue, src);
}

template <>
inline Vec<int64_t> convert_to_int_of_same_size<double>(
    const Vec<double>& src) {
  return svcvt_s64_f64_x(ptrue, src);
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_SVE_CONVERT_H_ACTIVE
