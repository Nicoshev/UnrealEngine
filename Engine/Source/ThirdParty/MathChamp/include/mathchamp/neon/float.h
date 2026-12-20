/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_NEON_FLOAT_H_ACTIVE
#define MATHLIB_NEON_FLOAT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_ARM64) || defined(_M_ARM64EC))
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#if defined(__clang__) && defined(__ARM_FEATURE_SVE)
#include <arm_neon_sve_bridge.h>
#include <arm_sve.h>
#endif

#include "../vec_base.h"

namespace MATHLIB_NAMESPACE {

template <>
class Vec<float> {
 private:
  float32x4_t values;

 public:
  using value_type = float;
  static constexpr int size() {
    return 4;
  }
  Vec() : values(vdupq_n_f32(0.0f)) {}
  Vec(float32x4_t v) : values(v) {}
  Vec(float val) : values(vdupq_n_f32(val)) {}
  operator float32x4_t() const {
    return values;
  }
  static Vec loadu(const void* ptr) {
    return vld1q_f32(reinterpret_cast<const float*>(ptr));
  }
  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    vst1q_f32(reinterpret_cast<float*>(ptr), values);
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
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(values), vreinterpretq_u32_f32(p)));
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return vbslq_f32(vreinterpretq_u32_f32(mask.values), b.values, a.values);
  }
  Vec abs() const {
    return vabsq_f32(values);
  }
  Vec neg() const {
    return vnegq_f32(values);
  }
  Vec sqrt() const {
    return vsqrtq_f32(values);
  }
  Vec trunc() const {
    return vrndq_f32(values);
  }

  // Defined in single.h.
  Vec ceil() const;
  Vec floor() const;
  Vec round() const;
  Vec log() const;
  Vec log10() const;
  Vec log2() const;
  Vec log1p() const;
  Vec exp() const;
  Vec exp2() const;
  Vec expm1() const;
  Vec pow(const Vec& n) const;
  Vec sin() const;
  Vec cos() const;
  Vec tan() const;
  Vec asin() const;
  Vec acos() const;
  Vec atan() const;
  Vec atan2(const Vec& b) const;
  Vec sinh() const;
  Vec cosh() const;
  Vec tanh() const;
  Vec asinh() const;
  Vec acosh() const;
  Vec atanh() const;
  Vec erf() const;
  Vec erfc() const;
  Vec erfinv() const;
  Vec lgamma() const;
  Vec digamma() const;
  Vec i0() const;
  Vec i0e() const;
  Vec igamma(const Vec& x) const;
  Vec igammac(const Vec& x) const;
  Vec copysign(const Vec& y) const;
  Vec hypot(const Vec& b) const;
  Vec fmod(const Vec& b) const;
  Vec nextafter(const Vec& b) const;
};

inline Vec<float> operator+(const Vec<float>& a, const Vec<float>& b) {
  return vaddq_f32(a, b);
}

inline Vec<float> operator-(const Vec<float>& a, const Vec<float>& b) {
  return vsubq_f32(a, b);
}

inline Vec<float> operator*(const Vec<float>& a, const Vec<float>& b) {
  return vmulq_f32(a, b);
}

inline Vec<float> operator/(const Vec<float>& a, const Vec<float>& b) {
  return vdivq_f32(a, b);
}

inline Vec<float> operator&(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(
      vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}

inline Vec<float> operator|(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(
      vorrq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}

inline Vec<float> operator^(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}

inline Vec<float> operator~(const Vec<float>& a) {
  return vreinterpretq_f32_u32(vmvnq_u32(vreinterpretq_u32_f32(a)));
}

inline Vec<float> operator==(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(vceqq_f32(a, b));
}

inline Vec<float> operator!=(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(vmvnq_u32(vceqq_f32(a, b)));
}

inline Vec<float> operator<(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(vcltq_f32(a, b));
}

inline Vec<float> operator<=(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(vcleq_f32(a, b));
}

inline Vec<float> operator>(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(vcgtq_f32(a, b));
}

inline Vec<float> operator>=(const Vec<float>& a, const Vec<float>& b) {
  return vreinterpretq_f32_u32(vcgeq_f32(a, b));
}

#if defined(__clang__) && defined(__ARM_FEATURE_SVE)

// Clang uses FMAD and FMLA interchangeably, depending on the result register

inline svfloat32_t neon_to_sve(float32x4_t v) {
  return svset_neonq(svundef_f32(), v);
}

inline float32x4_t sve_to_neon(svfloat32_t v) {
  return svget_neonq(v);
}

inline Vec<float>
fmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return sve_to_neon(svmad_f32_x(
      svptrue_b32(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

inline Vec<float>
fnmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return sve_to_neon(svmsb_f32_x(
      svptrue_b32(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

inline Vec<float>
fmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return sve_to_neon(svnmsb_f32_x(
      svptrue_b32(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

inline Vec<float>
fnmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return sve_to_neon(svnmad_f32_x(
      svptrue_b32(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

#else

inline Vec<float>
fmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return vfmaq_f32(c, a, b);
}

inline Vec<float>
fnmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return vfmsq_f32(c, a, b);
}

inline Vec<float>
fmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return vnegq_f32(vfmsq_f32(c, a, b));
}

inline Vec<float>
fnmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return vnegq_f32(vfmaq_f32(c, a, b));
}

#endif

// IEEE 754 201X maximum/minimum: NaN in either operand propagates.
inline Vec<float> maximum(const Vec<float>& a, const Vec<float>& b) {
  return vmaxq_f32(a, b);
}

inline Vec<float> minimum(const Vec<float>& a, const Vec<float>& b) {
  return vminq_f32(a, b);
}

inline Vec<float>
clamp(const Vec<float>& a, const Vec<float>& min, const Vec<float>& max) {
  return minimum(max, maximum(min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_NEON_FLOAT_H_ACTIVE
