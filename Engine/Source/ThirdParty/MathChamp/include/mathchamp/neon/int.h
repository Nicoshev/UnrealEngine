/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_NEON_INT_H_ACTIVE
#define MATHLIB_NEON_INT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_ARM64) || defined(_M_ARM64EC))
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif

#include "../vec_base.h"

namespace MATHLIB_NAMESPACE {

#define MATHLIB_NEON_VEC_INT(bit, lanes)                                   \
  template <>                                                              \
  class Vec<int##bit##_t> {                                                \
   private:                                                                \
    int##bit##x##lanes##_t values;                                         \
                                                                           \
   public:                                                                 \
    using value_type = int##bit##_t;                                       \
    static constexpr int size() {                                          \
      return lanes;                                                        \
    }                                                                      \
    Vec() : values(vdupq_n_s##bit(0)) {}                                   \
    Vec(int##bit##x##lanes##_t v) : values(v) {}                           \
    Vec(int##bit##_t val) : values(vdupq_n_s##bit(val)) {}                 \
    operator int##bit##x##lanes##_t() const {                              \
      return values;                                                       \
    }                                                                      \
    static Vec loadu(const void* ptr) {                                    \
      return vld1q_s##bit(reinterpret_cast<const int##bit##_t*>(ptr));     \
    }                                                                      \
    value_type operator[](int i) const {                                   \
      return reinterpret_cast<const value_type*>(&values)[i];              \
    }                                                                      \
    value_type& operator[](int i) {                                        \
      return reinterpret_cast<value_type*>(&values)[i];                    \
    }                                                                      \
    void store(void* ptr) const {                                          \
      vst1q_s##bit(reinterpret_cast<int##bit##_t*>(ptr), values);          \
    }                                                                      \
    static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {       \
      return vbslq_s##bit(                                                 \
          vreinterpretq_u##bit##_s##bit(mask.values), b.values, a.values); \
    }                                                                      \
  };                                                                       \
                                                                           \
  inline Vec<int##bit##_t> operator+(                                      \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vaddq_s##bit(a, b);                                             \
  }                                                                        \
  inline Vec<int##bit##_t> operator-(                                      \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vsubq_s##bit(a, b);                                             \
  }                                                                        \
  inline Vec<int##bit##_t> operator&(                                      \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vandq_s##bit(a, b);                                             \
  }                                                                        \
  inline Vec<int##bit##_t> operator|(                                      \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vorrq_s##bit(a, b);                                             \
  }                                                                        \
  inline Vec<int##bit##_t> operator^(                                      \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return veorq_s##bit(a, b);                                             \
  }                                                                        \
  inline Vec<int##bit##_t> operator~(const Vec<int##bit##_t>& a) {         \
    return veorq_s##bit(a, vdupq_n_s##bit(-1));                            \
  }                                                                        \
  inline Vec<int##bit##_t> operator==(                                     \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vreinterpretq_s##bit##_u##bit(vceqq_s##bit(a, b));              \
  }                                                                        \
  inline Vec<int##bit##_t> operator!=(                                     \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return ~(a == b);                                                      \
  }                                                                        \
  inline Vec<int##bit##_t> operator<(                                      \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vreinterpretq_s##bit##_u##bit(vcltq_s##bit(a, b));              \
  }                                                                        \
  inline Vec<int##bit##_t> operator<=(                                     \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vreinterpretq_s##bit##_u##bit(vcleq_s##bit(a, b));              \
  }                                                                        \
  inline Vec<int##bit##_t> operator>(                                      \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vreinterpretq_s##bit##_u##bit(vcgtq_s##bit(a, b));              \
  }                                                                        \
  inline Vec<int##bit##_t> operator>=(                                     \
      const Vec<int##bit##_t>& a, const Vec<int##bit##_t>& b) {            \
    return vreinterpretq_s##bit##_u##bit(vcgeq_s##bit(a, b));              \
  }

MATHLIB_NEON_VEC_INT(32, 4)
MATHLIB_NEON_VEC_INT(64, 2)
#undef MATHLIB_NEON_VEC_INT

// Shift counts must be in [0, bit width).
inline Vec<int32_t> operator<<(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return vshlq_s32(a, b);
}

inline Vec<int32_t> operator>>(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return vshlq_s32(a, vnegq_s32(b));
}

inline Vec<int64_t> operator<<(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return vshlq_s64(a, b);
}

inline Vec<int64_t> operator>>(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return vshlq_s64(a, vnegq_s64(b));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_NEON_INT_H_ACTIVE
