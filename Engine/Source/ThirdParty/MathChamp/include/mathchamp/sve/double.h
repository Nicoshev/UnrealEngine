/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_SVE_DOUBLE_H_ACTIVE
#define MATHLIB_SVE_DOUBLE_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include "../vec_base.h"
#include "helper.h"

namespace MATHLIB_NAMESPACE {

template <>
class Vec<double> {
 private:
  sve_reg_float64_t values;

 public:
  using value_type = double;
  static constexpr int size() {
    return kSveBits / 64;
  }
  Vec() : values(svdup_n_f64(0)) {}
  Vec(svfloat64_t v) : values(v) {}
  Vec(double val) : values(svdup_n_f64(val)) {}
  // A comparison result as a mask: all bits set in a true lane.
  Vec(svbool_t p)
      : values(svreinterpret_f64_s64(
            svsel_s64(p, svdup_n_s64(-1), svdup_n_s64(0)))) {}
  operator svfloat64_t() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return svld1_f64(ptrue, reinterpret_cast<const double*>(ptr));
  }
  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    svst1_f64(ptrue, reinterpret_cast<double*>(ptr), values);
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
    return svreinterpret_f64_s64(
        svsel_s64(p, svdup_n_s64(-1), svreinterpret_s64_f64(values)));
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    const svbool_t m =
        svcmpeq_s64(ptrue, svreinterpret_s64_f64(mask), svdup_n_s64(-1));
    return svsel_f64(m, b, a);
  }
  static Vec blendv(const Vec& a, const Vec& b, VecBool<value_type> mask) {
    return svsel_f64(mask, b, a);
  }

  Vec abs() const {
    return svabs_f64_x(ptrue, values);
  }
  Vec neg() const {
    return svneg_f64_x(ptrue, values);
  }
  Vec sqrt() const {
    return svsqrt_f64_x(ptrue, values);
  }
  Vec trunc() const {
    return svrintz_f64_x(ptrue, values);
  }

  Vec floor() const {
    return svrintm_f64_x(ptrue, values);
  }
  // FRINTI: rounds in the current (dynamic) rounding mode.
  Vec round() const {
    return svrinti_f64_x(ptrue, values);
  }
  double reduce_add() const {
    return svaddv_f64(ptrue, values);
  }
};

inline Vec<double> operator+(const Vec<double>& a, const Vec<double>& b) {
  return svadd_f64_x(ptrue, a, b);
}
inline Vec<double> operator-(const Vec<double>& a, const Vec<double>& b) {
  return svsub_f64_x(ptrue, a, b);
}
inline Vec<double> operator*(const Vec<double>& a, const Vec<double>& b) {
  return svmul_f64_x(ptrue, a, b);
}
inline Vec<double> operator/(const Vec<double>& a, const Vec<double>& b) {
  return svdiv_f64_x(ptrue, a, b);
}

inline Vec<double> operator&(const Vec<double>& a, const Vec<double>& b) {
  return svreinterpret_f64_s64(
      svand_s64_x(ptrue, svreinterpret_s64_f64(a), svreinterpret_s64_f64(b)));
}
inline Vec<double> operator|(const Vec<double>& a, const Vec<double>& b) {
  return svreinterpret_f64_s64(
      svorr_s64_x(ptrue, svreinterpret_s64_f64(a), svreinterpret_s64_f64(b)));
}
inline Vec<double> operator^(const Vec<double>& a, const Vec<double>& b) {
  return svreinterpret_f64_s64(
      sveor_s64_x(ptrue, svreinterpret_s64_f64(a), svreinterpret_s64_f64(b)));
}
inline Vec<double> operator~(const Vec<double>& a) {
  return svreinterpret_f64_s64(
      sveor_s64_x(ptrue, svreinterpret_s64_f64(a), svdup_n_s64(-1)));
}

#define MATHLIB_SVE_F64_CMP(OP, CMP)                \
  inline VecBool<double> operator OP(               \
      const Vec<double>& a, const Vec<double>& b) { \
    return CMP(ptrue, a, b);                        \
  }
MATHLIB_SVE_F64_CMP(==, svcmpeq_f64)
MATHLIB_SVE_F64_CMP(!=, svcmpne_f64)
MATHLIB_SVE_F64_CMP(<, svcmplt_f64)
MATHLIB_SVE_F64_CMP(<=, svcmple_f64)
MATHLIB_SVE_F64_CMP(>, svcmpgt_f64)
MATHLIB_SVE_F64_CMP(>=, svcmpge_f64)
#undef MATHLIB_SVE_F64_CMP

inline Vec<double>
fmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return svmad_f64_x(ptrue, a, b, c);
}
inline Vec<double>
fnmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return svmsb_f64_x(ptrue, a, b, c);
}
inline Vec<double>
fmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return svnmsb_f64_x(ptrue, a, b, c);
}
inline Vec<double>
fnmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return svnmad_f64_x(ptrue, a, b, c);
}

// FMAX/FMIN propagate NaN, which is the IEEE 754-2019 maximum/minimum.
inline Vec<double> maximum(const Vec<double>& a, const Vec<double>& b) {
  return svmax_f64_x(ptrue, a, b);
}
inline Vec<double> minimum(const Vec<double>& a, const Vec<double>& b) {
  return svmin_f64_x(ptrue, a, b);
}
inline Vec<double>
clamp(const Vec<double>& a, const Vec<double>& min, const Vec<double>& max) {
  return svmin_f64_x(ptrue, max, svmax_f64_x(ptrue, min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_SVE_DOUBLE_H_ACTIVE
