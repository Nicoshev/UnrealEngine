/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_AVX512_FLOAT_H_ACTIVE
#define MATHLIB_AVX512_FLOAT_H_ACTIVE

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
    return 16;
  }
  Vec() : values(_mm512_setzero_ps()) {}
  Vec(__m512 v) : values(v) {}
  Vec(float v) : values(_mm512_set1_ps(v)) {}
  operator __m512() const {
    return values;
  }

  static Vec loadu(const void* ptr) {
    return _mm512_loadu_ps(static_cast<const float*>(ptr));
  }
  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    _mm512_storeu_ps(static_cast<float*>(ptr), values);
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
    return _mm512_or_ps(values, p);
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    const __mmask16 m = _mm512_cmp_epi32_mask(
        _mm512_castps_si512(mask.values),
        _mm512_set1_epi32(0xFFFFFFFF),
        _MM_CMPINT_EQ);
    return _mm512_mask_blend_ps(m, a.values, b.values);
  }

  Vec abs() const {
    return _mm512_andnot_ps(_mm512_set1_ps(-0.f), values);
  }
  Vec neg() const {
    return _mm512_xor_ps(_mm512_set1_ps(-0.f), values);
  }
  Vec sqrt() const {
    return _mm512_sqrt_ps(values);
  }
  Vec trunc() const {
    return _mm512_roundscale_ps(values, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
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
  __m512 values;
};

namespace avx512 {
// Expands a compare mask to the all-ones-per-true-lane vector Vec returns.
inline __m512 mask_ps(__mmask16 m) {
  return _mm512_castsi512_ps(
      _mm512_mask_set1_epi32(_mm512_setzero_si512(), m, 0xFFFFFFFF));
}
} // namespace avx512

inline Vec<float> operator+(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_add_ps(a, b);
}
inline Vec<float> operator-(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_sub_ps(a, b);
}
inline Vec<float> operator*(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_mul_ps(a, b);
}
inline Vec<float> operator/(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_div_ps(a, b);
}
inline Vec<float> operator&(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_and_ps(a, b);
}
inline Vec<float> operator|(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_or_ps(a, b);
}
inline Vec<float> operator^(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_xor_ps(a, b);
}
inline Vec<float> operator~(const Vec<float>& a) {
  return _mm512_xor_ps(a, _mm512_castsi512_ps(_mm512_set1_epi32(-1)));
}

inline Vec<float> operator==(const Vec<float>& a, const Vec<float>& b) {
  return avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ));
}
inline Vec<float> operator!=(const Vec<float>& a, const Vec<float>& b) {
  return avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_NEQ_UQ));
}
inline Vec<float> operator<(const Vec<float>& a, const Vec<float>& b) {
  return avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_LT_OQ));
}
inline Vec<float> operator<=(const Vec<float>& a, const Vec<float>& b) {
  return avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_LE_OQ));
}
inline Vec<float> operator>(const Vec<float>& a, const Vec<float>& b) {
  return avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_GT_OQ));
}
inline Vec<float> operator>=(const Vec<float>& a, const Vec<float>& b) {
  return avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_GE_OQ));
}

inline Vec<float>
fmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm512_fmadd_ps(a, b, c);
}
inline Vec<float>
fmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm512_fmsub_ps(a, b, c);
}
inline Vec<float>
fnmadd(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm512_fnmadd_ps(a, b, c);
}
inline Vec<float>
fnmsub(const Vec<float>& a, const Vec<float>& b, const Vec<float>& c) {
  return _mm512_fnmsub_ps(a, b, c);
}

// MAXPS/MINPS return the second operand on NaN; OR-ing in the unordered
// mask (all-ones is a NaN) makes the result NaN whenever either input is.
inline Vec<float> maximum(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_or_ps(
      _mm512_max_ps(a, b),
      avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_UNORD_Q)));
}
inline Vec<float> minimum(const Vec<float>& a, const Vec<float>& b) {
  return _mm512_or_ps(
      _mm512_min_ps(a, b),
      avx512::mask_ps(_mm512_cmp_ps_mask(a, b, _CMP_UNORD_Q)));
}
inline Vec<float>
clamp(const Vec<float>& a, const Vec<float>& min, const Vec<float>& max) {
  return _mm512_min_ps(max, _mm512_max_ps(min, a));
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_AVX512_FLOAT_H_ACTIVE
