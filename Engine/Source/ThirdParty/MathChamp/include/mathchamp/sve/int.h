/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_SVE_INT_H_ACTIVE
#define MATHLIB_SVE_INT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <cstdint>

#include "../vec_base.h"
#include "helper.h"

namespace MATHLIB_NAMESPACE {

// T, sv suffix (s32/u32/s64), lanes. Comparisons take their signedness from
// the suffix.
#define MATHLIB_SVE_INT_VEC(T, S, LANES)                                       \
  template <>                                                                  \
  class Vec<T> {                                                               \
   private:                                                                    \
    sve_reg_##T values;                                                        \
                                                                               \
   public:                                                                     \
    using value_type = T;                                                      \
    static constexpr int size() {                                              \
      return LANES;                                                            \
    }                                                                          \
    Vec() : values(svdup_n_##S(0)) {}                                          \
    Vec(sv##T v) : values(v) {}                                                \
    Vec(T val) : values(svdup_n_##S(val)) {}                                   \
    Vec(svbool_t p)                                                            \
        : values(                                                              \
              svsel_##S(p, svdup_n_##S(static_cast<T>(-1)), svdup_n_##S(0))) { \
    }                                                                          \
    operator sv##T() const {                                                   \
      return values;                                                           \
    }                                                                          \
    static Vec loadu(const void* ptr) {                                        \
      return svld1_##S(ptrue, reinterpret_cast<const T*>(ptr));                \
    }                                                                          \
    value_type operator[](int i) const {                                       \
      return reinterpret_cast<const value_type*>(&values)[i];                  \
    }                                                                          \
    value_type& operator[](int i) {                                            \
      return reinterpret_cast<value_type*>(&values)[i];                        \
    }                                                                          \
    void store(void* ptr) const {                                              \
      svst1_##S(ptrue, reinterpret_cast<T*>(ptr), values);                     \
    }                                                                          \
    static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {           \
      return svsel_##S(                                                        \
          svcmpeq_##S(ptrue, mask, svdup_n_##S(static_cast<T>(-1))), b, a);    \
    }                                                                          \
    static Vec blendv(const Vec& a, const Vec& b, VecBool<value_type> mask) {  \
      return svsel_##S(mask, b, a);                                            \
    }                                                                          \
  };                                                                           \
                                                                               \
  inline Vec<T> operator+(const Vec<T>& a, const Vec<T>& b) {                  \
    return svadd_##S##_x(ptrue, a, b);                                         \
  }                                                                            \
  inline Vec<T> operator-(const Vec<T>& a, const Vec<T>& b) {                  \
    return svsub_##S##_x(ptrue, a, b);                                         \
  }                                                                            \
  inline Vec<T> operator&(const Vec<T>& a, const Vec<T>& b) {                  \
    return svand_##S##_x(ptrue, a, b);                                         \
  }                                                                            \
  inline Vec<T> operator|(const Vec<T>& a, const Vec<T>& b) {                  \
    return svorr_##S##_x(ptrue, a, b);                                         \
  }                                                                            \
  inline Vec<T> operator^(const Vec<T>& a, const Vec<T>& b) {                  \
    return sveor_##S##_x(ptrue, a, b);                                         \
  }                                                                            \
  inline Vec<T> operator~(const Vec<T>& a) {                                   \
    return sveor_##S##_x(ptrue, a, svdup_n_##S(static_cast<T>(-1)));           \
  }                                                                            \
  MATHLIB_SVE_INT_CMP(T, S, ==, svcmpeq)                                       \
  MATHLIB_SVE_INT_CMP(T, S, !=, svcmpne)                                       \
  MATHLIB_SVE_INT_CMP(T, S, <, svcmplt)                                        \
  MATHLIB_SVE_INT_CMP(T, S, <=, svcmple)                                       \
  MATHLIB_SVE_INT_CMP(T, S, >, svcmpgt)                                        \
  MATHLIB_SVE_INT_CMP(T, S, >=, svcmpge)

#define MATHLIB_SVE_INT_CMP(T, S, OP, CMP)                          \
  inline VecBool<T> operator OP(const Vec<T>& a, const Vec<T>& b) { \
    return CMP##_##S(ptrue, a, b);                                  \
  }

MATHLIB_SVE_INT_VEC(int32_t, s32, kSveBits / 32)
MATHLIB_SVE_INT_VEC(uint32_t, u32, kSveBits / 32)
MATHLIB_SVE_INT_VEC(int64_t, s64, kSveBits / 64)

#undef MATHLIB_SVE_INT_CMP
#undef MATHLIB_SVE_INT_VEC

// The count is read as unsigned per lane: LSL by >= the lane width gives 0,
// ASR saturates to the sign fill and LSR to 0, as ATen's scalar shifts do.
inline Vec<int32_t> operator<<(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return svlsl_s32_x(ptrue, a, svreinterpret_u32_s32(b));
}
inline Vec<int32_t> operator>>(const Vec<int32_t>& a, const Vec<int32_t>& b) {
  return svasr_s32_x(ptrue, a, svreinterpret_u32_s32(b));
}
inline Vec<uint32_t> operator<<(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return svlsl_u32_x(ptrue, a, b);
}
inline Vec<uint32_t> operator>>(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return svlsr_u32_x(ptrue, a, b);
}
inline Vec<int64_t> operator<<(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return svlsl_s64_x(ptrue, a, svreinterpret_u64_s64(b));
}
inline Vec<int64_t> operator>>(const Vec<int64_t>& a, const Vec<int64_t>& b) {
  return svasr_s64_x(ptrue, a, svreinterpret_u64_s64(b));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_SVE_INT_H_ACTIVE
