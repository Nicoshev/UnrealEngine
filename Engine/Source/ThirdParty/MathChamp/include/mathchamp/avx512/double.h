/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX512_DOUBLE_H_ACTIVE
#define MATHLIB_AVX512_DOUBLE_H_ACTIVE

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
    return 8;
  }
  Vec() : values(_mm512_setzero_pd()) {}
  Vec(__m512d v) : values(v) {}
  Vec(double v) : values(_mm512_set1_pd(v)) {}
  operator __m512d() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return _mm512_loadu_pd(static_cast<const double*>(ptr));
  }
  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    _mm512_storeu_pd(static_cast<double*>(ptr), values);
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
    return _mm512_or_pd(values, p);
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    const __mmask8 m = _mm512_cmp_epi64_mask(
        _mm512_castpd_si512(mask.values),
        _mm512_set1_epi64(0xFFFFFFFFFFFFFFFF),
        _MM_CMPINT_EQ);
    return _mm512_mask_blend_pd(m, a.values, b.values);
  }

  Vec abs() const {
    return _mm512_andnot_pd(_mm512_set1_pd(-0.f), values);
  }
  Vec neg() const {
    return _mm512_xor_pd(_mm512_set1_pd(-0.), values);
  }
  Vec sqrt() const {
    return _mm512_sqrt_pd(values);
  }
  Vec trunc() const {
    return _mm512_roundscale_pd(values, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
  }
  Vec floor() const {
    return _mm512_floor_pd(values);
  }
  Vec round() const {
    return _mm512_roundscale_pd(
        values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
  double reduce_add() const {
    return _mm512_reduce_add_pd(values);
  }

 private:
  __m512d values;
};

namespace avx512 {
inline __m512d mask_pd(__mmask8 m) {
  return _mm512_castsi512_pd(
      _mm512_mask_set1_epi64(_mm512_setzero_si512(), m, 0xFFFFFFFFFFFFFFFF));
}
} // namespace avx512

inline Vec<double> operator+(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_add_pd(a, b);
}
inline Vec<double> operator-(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_sub_pd(a, b);
}
inline Vec<double> operator*(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_mul_pd(a, b);
}
inline Vec<double> operator/(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_div_pd(a, b);
}
inline Vec<double> operator&(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_and_pd(a, b);
}
inline Vec<double> operator|(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_or_pd(a, b);
}
inline Vec<double> operator^(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_xor_pd(a, b);
}
inline Vec<double> operator~(const Vec<double>& a) {
  return _mm512_xor_pd(a, _mm512_castsi512_pd(_mm512_set1_epi64(-1)));
}

inline Vec<double> operator==(const Vec<double>& a, const Vec<double>& b) {
  return avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ));
}
inline Vec<double> operator!=(const Vec<double>& a, const Vec<double>& b) {
  return avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_NEQ_UQ));
}
inline Vec<double> operator<(const Vec<double>& a, const Vec<double>& b) {
  return avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_LT_OQ));
}
inline Vec<double> operator<=(const Vec<double>& a, const Vec<double>& b) {
  return avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_LE_OQ));
}
inline Vec<double> operator>(const Vec<double>& a, const Vec<double>& b) {
  return avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_GT_OQ));
}
inline Vec<double> operator>=(const Vec<double>& a, const Vec<double>& b) {
  return avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_GE_OQ));
}

inline Vec<double>
fmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm512_fmadd_pd(a, b, c);
}
inline Vec<double>
fmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm512_fmsub_pd(a, b, c);
}
inline Vec<double>
fnmadd(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm512_fnmadd_pd(a, b, c);
}
inline Vec<double>
fnmsub(const Vec<double>& a, const Vec<double>& b, const Vec<double>& c) {
  return _mm512_fnmsub_pd(a, b, c);
}

// MAXPD/MINPD return the second operand on NaN; OR-ing in the unordered
// mask (all-ones is a NaN) makes the result NaN whenever either input is.
inline Vec<double> maximum(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_or_pd(
      _mm512_max_pd(a, b),
      avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_UNORD_Q)));
}
inline Vec<double> minimum(const Vec<double>& a, const Vec<double>& b) {
  return _mm512_or_pd(
      _mm512_min_pd(a, b),
      avx512::mask_pd(_mm512_cmp_pd_mask(a, b, _CMP_UNORD_Q)));
}
inline Vec<double>
clamp(const Vec<double>& a, const Vec<double>& min, const Vec<double>& max) {
  return _mm512_min_pd(max, _mm512_max_pd(min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX512_DOUBLE_H_ACTIVE
