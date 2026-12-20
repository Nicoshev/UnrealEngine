/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_VEC_BASE_H_ACTIVE
#define MATHLIB_VEC_BASE_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <cstdint>
#include <type_traits>

#if defined(CPU_CAPABILITY_SVE)
#include <arm_sve.h>
#endif

#ifndef __at_align__
#define __at_align__ alignas(64)
#endif

namespace MATHLIB_NAMESPACE {

template <typename T>
class Vec;

// The result of comparing two Vec<T>. On SVE it is a predicate register,
// which compares produce and selects consume directly; elsewhere it is the
// Vec<T> itself, with every bit of a true lane set.
#if defined(CPU_CAPABILITY_SVE)
template <typename T>
using VecBool = svbool_t;
#else
template <typename T>
using VecBool = Vec<T>;
#endif

// The interface of a SIMD vector of T. Every supported T is a full
// specialization provided by the backend folder mathlib.h selects (avx2/,
// avx512/, neon/ or sve/), so this primary template is never instantiated:
// it only spells out what a specialization has to provide.
//
// Specializations do NOT inherit from it. They are standalone classes that
// wrap exactly one hardware register, with no vtable, so they stay trivially
// copyable, are passed in registers, and convert implicitly to and from the
// native register type (__m256, float32x4_t, ...) -- single.h relies on that
// to hand a Vec straight to an intrinsic. The virtual functions below are the
// contract, not a dispatch mechanism.
//
// Beyond the members, a backend provides these non-member functions for each
// of its specializations, all lane-wise and returning a Vec of the same T:
//   every T:            + - & | ^ ~ == != < <= > >=
//   integer T:          << >> (shift count per lane, as a Vec)
//   floating-point T:   * / fmadd fmsub fnmadd fnmsub maximum minimum clamp
// Comparisons return a VecBool<T>; as a Vec<T> it is a mask with all bits set
// in a true lane and clear otherwise.
// maximum, minimum and clamp propagate NaN.
template <typename T>
class Vec {
 public:
  using value_type = T;

  virtual ~Vec() = default;

  // Number of T lanes.
  static constexpr int size();
  static Vec loadu(const void* ptr);
  // Lane i is b[i] where mask[i] is set, a[i] otherwise.
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask);

  virtual void store(void* ptr) const = 0;
  // Lane i, for 0 <= i < size().
  virtual T operator[](int i) const = 0;
  virtual T& operator[](int i) = 0;

  // Floating-point T.
  // A NaN (all bits set) where p is true, this otherwise.
  virtual Vec or_nan_if(VecBool<T> p) const = 0;
  // A blend whose mask and selected values are computed per lane by scalar
  // functions: lane i is f(src[i]) where pred(src[i]), this[i] otherwise. f is
  // called only for those lanes, so it may assume pred holds.
  virtual Vec blends(const Vec& src, T (*f)(T), bool (*pred)(T)) const = 0;
  virtual Vec abs() const = 0;
  virtual Vec neg() const = 0;
  virtual Vec sqrt() const = 0;
  virtual Vec trunc() const = 0;
  virtual Vec floor() const = 0;
  virtual Vec ceil() const = 0;
  virtual Vec round() const = 0;
  virtual T reduce_add() const = 0;

  // Vec<float> only. The backends declare these and single.h defines them.
  virtual Vec log() const = 0;
  virtual Vec log10() const = 0;
  virtual Vec log2() const = 0;
  virtual Vec log1p() const = 0;
  virtual Vec exp() const = 0;
  virtual Vec exp2() const = 0;
  virtual Vec expm1() const = 0;
  virtual Vec pow(const Vec& n) const = 0;
  virtual Vec sin() const = 0;
  virtual Vec cos() const = 0;
  virtual Vec tan() const = 0;
  virtual Vec asin() const = 0;
  virtual Vec acos() const = 0;
  virtual Vec atan() const = 0;
  virtual Vec atan2(const Vec& b) const = 0;
  virtual Vec sinh() const = 0;
  virtual Vec cosh() const = 0;
  virtual Vec tanh() const = 0;
  virtual Vec asinh() const = 0;
  virtual Vec acosh() const = 0;
  virtual Vec atanh() const = 0;
  virtual Vec erf() const = 0;
  virtual Vec erfc() const = 0;
  virtual Vec erfinv() const = 0;
  virtual Vec lgamma() const = 0;
  virtual Vec digamma() const = 0;
  virtual Vec i0() const = 0;
  virtual Vec i0e() const = 0;
  virtual Vec igamma(const Vec& x) const = 0;
  virtual Vec igammac(const Vec& x) const = 0;
  virtual Vec copysign(const Vec& y) const = 0;
  virtual Vec hypot(const Vec& b) const = 0;
  virtual Vec fmod(const Vec& b) const = 0;
  virtual Vec nextafter(const Vec& b) const = 0;
};

template <typename T>
struct int_same_size;
template <>
struct int_same_size<float> {
  using type = int32_t;
};
template <>
struct int_same_size<double> {
  using type = int64_t;
};
template <typename T>
using int_same_size_t = typename int_same_size<T>::type;

// Reinterprets the bits of a Vec<src_t> as a Vec<dst_t> of the same width.
// Backends specialize CastImpl in their cast.h.
template <typename dst_t, typename src_t>
struct CastImpl;

template <typename T>
struct CastImpl<T, T> {
  static inline Vec<T> apply(const Vec<T>& src) {
    return src;
  }
};

template <typename dst_t, typename src_t>
inline Vec<dst_t> cast(const Vec<src_t>& src) {
  return CastImpl<dst_t, src_t>::apply(src);
}

// Truncating float-to-integer conversion. Backends specialize it in their
// convert.h.
template <typename T>
Vec<int_same_size_t<T>> convert_to_int_of_same_size(const Vec<T>& src);

template <typename T>
inline Vec<T> operator-(const Vec<T>& a) {
  return a.neg();
}

template <typename T>
inline Vec<T>& operator+=(Vec<T>& a, const Vec<T>& b) {
  a = a + b;
  return a;
}

template <typename T>
inline Vec<T>& operator-=(Vec<T>& a, const Vec<T>& b) {
  a = a - b;
  return a;
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_VEC_BASE_H_ACTIVE
