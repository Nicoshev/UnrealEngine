/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_NEON_DOUBLE_H_ACTIVE
#define MATHLIB_NEON_DOUBLE_H_ACTIVE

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
class Vec<double> {
 private:
  float64x2_t values;

 public:
  using value_type = double;
  static constexpr int size() {
    return 2;
  }
  Vec() : values(vdupq_n_f64(0.0)) {}
  Vec(float64x2_t v) : values(v) {}
  Vec(double val) : values(vdupq_n_f64(val)) {}
  operator float64x2_t() const {
    return values;
  }
  static Vec loadu(const void* ptr) {
    return vld1q_f64(reinterpret_cast<const double*>(ptr));
  }
  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    vst1q_f64(reinterpret_cast<double*>(ptr), values);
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
    return vreinterpretq_f64_u64(
        vorrq_u64(vreinterpretq_u64_f64(values), vreinterpretq_u64_f64(p)));
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return vbslq_f64(vreinterpretq_u64_f64(mask.values), b.values, a.values);
  }
  Vec abs() const {
    return vabsq_f64(values);
  }
  Vec neg() const {
    return vnegq_f64(values);
  }
  Vec sqrt() const {
    return vsqrtq_f64(values);
  }
  Vec trunc() const {
    return vrndq_f64(values);
  }

  Vec floor() const {
    return vrndmq_f64(values);
  }
  // vrndi follows the dynamic rounding mode, as ATen's does.
  Vec round() const {
    return vrndiq_f64(values);
  }
  double reduce_add() const {
    return vaddvq_f64(values);
  }
};

inline Vec<double> operator+(const Vec<double>& a, const Vec<double>& b) {
  return vaddq_f64(a, b);
}

inline Vec<double> operator-(const Vec<double>& a, const Vec<double>& b) {
  return vsubq_f64(a, b);
}

inline Vec<double> operator*(const Vec<double>& a, const Vec<double>& b) {
  return vmulq_f64(a, b);
}

inline Vec<double> operator/(const Vec<double>& a, const Vec<double>& b) {
  return vdivq_f64(a, b);
}

inline Vec<double> operator&(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(
      vandq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
}

inline Vec<double> operator|(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(
      vorrq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
}

inline Vec<double> operator^(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(
      veorq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
}

inline Vec<double> operator~(const Vec<double>& a) {
  return vreinterpretq_f64_u32(vmvnq_u32(vreinterpretq_u32_f64(a)));
}

inline Vec<double> operator==(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(vceqq_f64(a, b));
}

inline Vec<double> operator!=(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u32(
      vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a, b))));
}

inline Vec<double> operator<(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(vcltq_f64(a, b));
}

inline Vec<double> operator<=(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(vcleq_f64(a, b));
}

inline Vec<double> operator>(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(vcgtq_f64(a, b));
}

inline Vec<double> operator>=(const Vec<double>& a, const Vec<double>& b) {
  return vreinterpretq_f64_u64(vcgeq_f64(a, b));
}

#if defined(__clang__) && defined(__ARM_FEATURE_SVE)

// Clang uses FMAD and FMLA interchangeably, depending on the result register

inline svfloat64_t neon_to_sve(float64x2_t v) {
  return svset_neonq(svundef_f64(), v);
}

inline float64x2_t sve_to_neon(svfloat64_t v) {
  return svget_neonq(v);
}

inline Vec<double>
fmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return sve_to_neon(svmad_f64_x(
      svptrue_b64(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

inline Vec<double>
fnmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return sve_to_neon(svmsb_f64_x(
      svptrue_b64(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

inline Vec<double>
fmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return sve_to_neon(svnmsb_f64_x(
      svptrue_b64(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

inline Vec<double>
fnmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return sve_to_neon(svnmad_f64_x(
      svptrue_b64(), neon_to_sve(a), neon_to_sve(b), neon_to_sve(c)));
}

#else

inline Vec<double>
fmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return vfmaq_f64(c, a, b);
}

inline Vec<double>
fnmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return vfmsq_f64(c, a, b);
}

inline Vec<double>
fmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return vfmaq_f64(vnegq_f64(c), a, b);
}

inline Vec<double>
fnmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return vfmsq_f64(vnegq_f64(c), a, b);
}

#endif

// IEEE 754 201X maximum/minimum: NaN in either operand propagates.
inline Vec<double> maximum(const Vec<double>& a, const Vec<double>& b) {
  return vmaxq_f64(a, b);
}

inline Vec<double> minimum(const Vec<double>& a, const Vec<double>& b) {
  return vminq_f64(a, b);
}

inline Vec<double>
clamp(const Vec<double>& a, const Vec<double>& min, const Vec<double>& max) {
  return minimum(max, maximum(min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_NEON_DOUBLE_H_ACTIVE
