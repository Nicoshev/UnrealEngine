/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_SVE_CAST_H_ACTIVE
#define MATHLIB_SVE_CAST_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <cstdint>

#include "../vec_base.h"
#include "double.h"
#include "float.h"
#include "helper.h"
#include "int.h"

namespace MATHLIB_NAMESPACE {

#define MATHLIB_SVE_CAST(DST, DST_S, SRC, SRC_S)        \
  template <>                                           \
  struct CastImpl<DST, SRC> {                           \
    static inline Vec<DST> apply(const Vec<SRC>& src) { \
      return svreinterpret_##DST_S##_##SRC_S(src);      \
    }                                                   \
  };

MATHLIB_SVE_CAST(float, f32, int32_t, s32)
MATHLIB_SVE_CAST(float, f32, uint32_t, u32)
MATHLIB_SVE_CAST(int32_t, s32, float, f32)
MATHLIB_SVE_CAST(int32_t, s32, uint32_t, u32)
MATHLIB_SVE_CAST(uint32_t, u32, float, f32)
MATHLIB_SVE_CAST(uint32_t, u32, int32_t, s32)
MATHLIB_SVE_CAST(double, f64, int64_t, s64)
MATHLIB_SVE_CAST(int64_t, s64, double, f64)

#undef MATHLIB_SVE_CAST

// A comparison result stays a predicate: the lanes keep their width, which is
// all a cast between types of the same width can promise. Where a Vec<dst_t>
// is wanted, the predicate converts to the matching mask.
template <typename dst_t>
inline VecBool<dst_t> cast(VecBool<dst_t> p) {
  return p;
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_SVE_CAST_H_ACTIVE
