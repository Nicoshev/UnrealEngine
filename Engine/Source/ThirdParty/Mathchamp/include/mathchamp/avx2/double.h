/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX2_DOUBLE_H_ACTIVE
#define MATHLIB_AVX2_DOUBLE_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <immintrin.h>

#include "../vec_base.h"

namespace MATHLIB_NAMESPACE {

template <>
class Vec<double> {
 public:
  using value_type = double;

  static constexpr int size() {
    return 4;
  }

  Vec() : values(_mm256_setzero_pd()) {}
  Vec(__m256d v) : values(v) {}
  Vec(double v) : values(_mm256_set1_pd(v)) {}

  operator __m256d() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return _mm256_loadu_pd(reinterpret_cast<const double*>(ptr));
  }

  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    _mm256_storeu_pd(reinterpret_cast<double*>(ptr), values);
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
    return _mm256_or_pd(values, p);
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return _mm256_blendv_pd(a.values, b.values, mask.values);
  }

  Vec abs() const {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.), values);
  }

  Vec neg() const {
    return _mm256_xor_pd(_mm256_set1_pd(-0.), values);
  }

  Vec sqrt() const {
    return _mm256_sqrt_pd(values);
  }

  Vec trunc() const {
    return _mm256_round_pd(values, (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
  }

  Vec floor() const {
    return _mm256_floor_pd(values);
  }

  Vec round() const {
    return _mm256_round_pd(
        values, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }

  double reduce_add() const {
    __m256d v = values;
    v = _mm256_add_pd(v, _mm256_permute2f128_pd(v, v, 0x1));
    v = _mm256_add_pd(v, _mm256_permute_pd(v, 0x5));
    return _mm256_cvtsd_f64(v);
  }

 private:
  __m256d values;
};

inline Vec<double> operator+(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_add_pd(a, b);
}

inline Vec<double> operator-(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_sub_pd(a, b);
}

inline Vec<double> operator*(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_mul_pd(a, b);
}

inline Vec<double> operator/(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_div_pd(a, b);
}

inline Vec<double> operator&(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_and_pd(a, b);
}

inline Vec<double> operator|(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_or_pd(a, b);
}

inline Vec<double> operator^(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_xor_pd(a, b);
}

inline Vec<double> operator~(const Vec<double>& a) {
  return _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi32(-1)));
}

// Ordered predicates are false when either operand is NaN; != is unordered
// and so true for NaN.
inline Vec<double> operator==(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_cmp_pd(a, b, _CMP_EQ_OQ);
}

inline Vec<double> operator!=(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ);
}

inline Vec<double> operator<(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_cmp_pd(a, b, _CMP_LT_OQ);
}

inline Vec<double> operator<=(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_cmp_pd(a, b, _CMP_LE_OQ);
}

inline Vec<double> operator>(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_cmp_pd(a, b, _CMP_GT_OQ);
}

inline Vec<double> operator>=(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_cmp_pd(a, b, _CMP_GE_OQ);
}

inline Vec<double>
fmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm256_fmadd_pd(a, b, c);
}

inline Vec<double>
fnmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm256_fnmadd_pd(a, b, c);
}

inline Vec<double>
fmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm256_fmsub_pd(a, b, c);
}

inline Vec<double>
fnmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm256_fnmsub_pd(a, b, c);
}

// MAXPD/MINPD return their second operand when either input is NaN, so the
// unordered mask is ORed in; all-ones is itself a NaN.
inline Vec<double> maximum(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_or_pd(_mm256_max_pd(a, b), _mm256_cmp_pd(a, b, _CMP_UNORD_Q));
}

inline Vec<double> minimum(const Vec<double>& a, const Vec<double>& b) {
  return _mm256_or_pd(_mm256_min_pd(a, b), _mm256_cmp_pd(a, b, _CMP_UNORD_Q));
}

// NaN in a reaches the result: it is the second operand of both MAXPD and
// MINPD.
inline Vec<double>
clamp(const Vec<double>& a, const Vec<double>& min, const Vec<double>& max) {
  return _mm256_min_pd(max, _mm256_max_pd(min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX2_DOUBLE_H_ACTIVE
