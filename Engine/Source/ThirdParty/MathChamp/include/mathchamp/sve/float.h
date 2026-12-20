/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_SVE_FLOAT_H_ACTIVE
#define MATHLIB_SVE_FLOAT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include "../vec_base.h"
#include "helper.h"

namespace MATHLIB_NAMESPACE {

template <>
class Vec<float> {
 private:
  sve_reg_float32_t values;

 public:
  using value_type = float;
  static constexpr int size() {
    return kSveBits / 32;
  }
  Vec() : values(svdup_n_f32(0)) {}
  Vec(svfloat32_t v) : values(v) {}
  Vec(float val) : values(svdup_n_f32(val)) {}
  // A comparison result as a mask: all bits set in a true lane.
  Vec(svbool_t p)
      : values(svreinterpret_f32_s32(
            svsel_s32(p, svdup_n_s32(-1), svdup_n_s32(0)))) {}
  operator svfloat32_t() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return svld1_f32(ptrue, reinterpret_cast<const float*>(ptr));
  }
  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    svst1_f32(ptrue, reinterpret_cast<float*>(ptr), values);
  }
  Vec blends(
      const Vec& src,
      value_type (*f)(value_type),
      bool (*pred)(value_type)) const {
    Vec out = *this;
    for (int i = 0; i < size(); ++i) {
      if (pred(src[i])) {
        out[i] = f(src[i]);
      }
    }
    return out;
  }
  Vec or_nan_if(VecBool<value_type> p) const {
    return svreinterpret_f32_s32(
        svsel_s32(p, svdup_n_s32(0xFFFFFFFF), svreinterpret_s32_f32(values)));
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    const svbool_t m =
        svcmpeq_s32(ptrue, svreinterpret_s32_f32(mask), svdup_n_s32(-1));
    return svsel_f32(m, b, a);
  }
  static Vec blendv(const Vec& a, const Vec& b, VecBool<value_type> mask) {
    return svsel_f32(mask, b, a);
  }

  Vec abs() const {
    return svabs_f32_x(ptrue, values);
  }
  Vec neg() const {
    return svneg_f32_x(ptrue, values);
  }
  Vec sqrt() const {
    return svsqrt_f32_x(ptrue, values);
  }
  Vec trunc() const {
    return svrintz_f32_x(ptrue, values);
  }

  // Defined in single.h.
  Vec ceil() const;
  Vec floor() const;
  Vec round() const;
  Vec log() const;
  Vec exp() const;
  Vec pow(const Vec& n) const;
  Vec log10() const;
  Vec log2() const;
  Vec log1p() const;
  Vec exp2() const;
  Vec expm1() const;
  Vec sin() const;
  Vec cos() const;
  Vec copysign(const Vec& y) const;
  Vec tan() const;
  Vec acos() const;
  Vec asin() const;
  Vec atan() const;
  Vec atan2(const Vec& b) const;
  Vec asinh() const;
  Vec acosh() const;
  Vec atanh() const;
  Vec sinh() const;
  Vec cosh() const;
  Vec tanh() const;
  Vec erf() const;
  Vec erfc() const;
  Vec erfinv() const;
  Vec hypot(const Vec& b) const;
  Vec fmod(const Vec& b) const;
  Vec nextafter(const Vec& b) const;
  Vec lgamma() const;
  Vec i0() const;
  Vec i0e() const;
  Vec digamma() const;
  Vec igamma(const Vec& x) const;
  Vec igammac(const Vec& x) const;
};

inline Vec<float> operator+(const Vec<float>& a, const Vec<float>& b) {
  return svadd_f32_x(ptrue, a, b);
}
inline Vec<float> operator-(const Vec<float>& a, const Vec<float>& b) {
  return svsub_f32_x(ptrue, a, b);
}
inline Vec<float> operator*(const Vec<float>& a, const Vec<float>& b) {
  return svmul_f32_x(ptrue, a, b);
}
inline Vec<float> operator/(const Vec<float>& a, const Vec<float>& b) {
  return svdiv_f32_x(ptrue, a, b);
}

inline Vec<float> operator&(const Vec<float>& a, const Vec<float>& b) {
  return svreinterpret_f32_s32(
      svand_s32_x(ptrue, svreinterpret_s32_f32(a), svreinterpret_s32_f32(b)));
}
inline Vec<float> operator|(const Vec<float>& a, const Vec<float>& b) {
  return svreinterpret_f32_s32(
      svorr_s32_x(ptrue, svreinterpret_s32_f32(a), svreinterpret_s32_f32(b)));
}
inline Vec<float> operator^(const Vec<float>& a, const Vec<float>& b) {
  return svreinterpret_f32_s32(
      sveor_s32_x(ptrue, svreinterpret_s32_f32(a), svreinterpret_s32_f32(b)));
}
inline Vec<float> operator~(const Vec<float>& a) {
  return svreinterpret_f32_s32(
      sveor_s32_x(ptrue, svreinterpret_s32_f32(a), svdup_n_s32(-1)));
}

#define MATHLIB_SVE_F32_CMP(OP, CMP)              \
  inline VecBool<float> operator OP(              \
      const Vec<float>& a, const Vec<float>& b) { \
    return CMP(ptrue, a, b);                      \
  }
MATHLIB_SVE_F32_CMP(==, svcmpeq_f32)
MATHLIB_SVE_F32_CMP(!=, svcmpne_f32)
MATHLIB_SVE_F32_CMP(<, svcmplt_f32)
MATHLIB_SVE_F32_CMP(<=, svcmple_f32)
MATHLIB_SVE_F32_CMP(>, svcmpgt_f32)
MATHLIB_SVE_F32_CMP(>=, svcmpge_f32)
#undef MATHLIB_SVE_F32_CMP

inline Vec<float>
fmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return svmad_f32_x(ptrue, a, b, c);
}
inline Vec<float>
fnmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return svmsb_f32_x(ptrue, a, b, c);
}
inline Vec<float>
fmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return svnmsb_f32_x(ptrue, a, b, c);
}
inline Vec<float>
fnmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return svnmad_f32_x(ptrue, a, b, c);
}

// FMAX/FMIN propagate NaN, which is the IEEE 754-2019 maximum/minimum.
inline Vec<float> maximum(const Vec<float>& a, const Vec<float>& b) {
  return svmax_f32_x(ptrue, a, b);
}
inline Vec<float> minimum(const Vec<float>& a, const Vec<float>& b) {
  return svmin_f32_x(ptrue, a, b);
}
inline Vec<float>
clamp(const Vec<float>& a, const Vec<float>& min, const Vec<float>& max) {
  return svmin_f32_x(ptrue, max, svmax_f32_x(ptrue, min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_SVE_FLOAT_H_ACTIVE
