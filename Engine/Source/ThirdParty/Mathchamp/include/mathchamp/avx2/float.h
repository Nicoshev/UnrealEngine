/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX2_FLOAT_H_ACTIVE
#define MATHLIB_AVX2_FLOAT_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <immintrin.h>

#include "../vec_base.h"

namespace MATHLIB_NAMESPACE {

template <>
class Vec<float> {
 public:
  using value_type = float;

  static constexpr int size() {
    return 8;
  }

  Vec() : values(_mm256_setzero_ps()) {}
  Vec(__m256 v) : values(v) {}
  Vec(float v) : values(_mm256_set1_ps(v)) {}

  operator __m256() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return _mm256_loadu_ps(reinterpret_cast<const float*>(ptr));
  }

  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    _mm256_storeu_ps(reinterpret_cast<float*>(ptr), values);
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
    return _mm256_or_ps(values, p);
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return _mm256_blendv_ps(a.values, b.values, mask.values);
  }

  Vec abs() const {
    return _mm256_andnot_ps(_mm256_set1_ps(-0.f), values);
  }

  Vec neg() const {
    return _mm256_xor_ps(_mm256_set1_ps(-0.f), values);
  }

  Vec sqrt() const {
    return _mm256_sqrt_ps(values);
  }

  Vec trunc() const {
    return _mm256_round_ps(values, (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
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

 private:
  __m256 values;
};

inline Vec<float> operator+(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_add_ps(a, b);
}

inline Vec<float> operator-(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_sub_ps(a, b);
}

inline Vec<float> operator*(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_mul_ps(a, b);
}

inline Vec<float> operator/(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_div_ps(a, b);
}

inline Vec<float> operator&(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_and_ps(a, b);
}

inline Vec<float> operator|(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_or_ps(a, b);
}

inline Vec<float> operator^(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_xor_ps(a, b);
}

inline Vec<float> operator~(const Vec<float>& a) {
  return _mm256_xor_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
}

// Ordered predicates are false when either operand is NaN; != is unordered
// and so true for NaN.
inline Vec<float> operator==(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_cmp_ps(a, b, _CMP_EQ_OQ);
}

inline Vec<float> operator!=(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_cmp_ps(a, b, _CMP_NEQ_UQ);
}

inline Vec<float> operator<(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_cmp_ps(a, b, _CMP_LT_OQ);
}

inline Vec<float> operator<=(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_cmp_ps(a, b, _CMP_LE_OQ);
}

inline Vec<float> operator>(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_cmp_ps(a, b, _CMP_GT_OQ);
}

inline Vec<float> operator>=(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_cmp_ps(a, b, _CMP_GE_OQ);
}

inline Vec<float>
fmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm256_fmadd_ps(a, b, c);
}

inline Vec<float>
fnmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm256_fnmadd_ps(a, b, c);
}

inline Vec<float>
fmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm256_fmsub_ps(a, b, c);
}

inline Vec<float>
fnmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm256_fnmsub_ps(a, b, c);
}

// MAXPS/MINPS return their second operand when either input is NaN, so the
// unordered mask is ORed in; all-ones is itself a NaN.
inline Vec<float> maximum(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_or_ps(_mm256_max_ps(a, b), _mm256_cmp_ps(a, b, _CMP_UNORD_Q));
}

inline Vec<float> minimum(const Vec<float>& a, const Vec<float>& b) {
  return _mm256_or_ps(_mm256_min_ps(a, b), _mm256_cmp_ps(a, b, _CMP_UNORD_Q));
}

// NaN in a reaches the result: it is the second operand of both MAXPS and
// MINPS.
inline Vec<float>
clamp(const Vec<float>& a, const Vec<float>& min, const Vec<float>& max) {
  return _mm256_min_ps(max, _mm256_max_ps(min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX2_FLOAT_H_ACTIVE
