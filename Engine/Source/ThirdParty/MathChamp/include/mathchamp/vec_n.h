/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef MATHLIB_VEC_N_H_ACTIVE
#define MATHLIB_VEC_N_H_ACTIVE

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#endif

#include <array>
#include <type_traits>

#include "vec_base.h"

namespace MATHLIB_NAMESPACE {

// N * Vec<T>::size() lanes held as N Vec<T>. Used for conversions between
// types of different widths that keep the lane count, e.g. VecN<double, 2>
// holds the widened lanes of one Vec<float>.
template <typename T, int N>
class VecN {
 public:
  using value_type = T;

  static constexpr int size() {
    return Vec<T>::size() * N;
  }

  VecN() = default;

  template <int L = N, std::enable_if_t<L == 1, int> = 0>
  VecN(const Vec<T>& v) : values{v} {}

  template <int L = N, std::enable_if_t<L == 2, int> = 0>
  VecN(const Vec<T>& v0, const Vec<T>& v1) : values{v0, v1} {}

  template <int L = N, std::enable_if_t<L == 1, int> = 0>
  operator Vec<T>() const {
    return values[0];
  }

  const Vec<T>& operator[](int i) const {
    return values[i];
  }

  Vec<T>& operator[](int i) {
    return values[i];
  }

 private:
  std::array<Vec<T>, N> values;
};

// Value-converting (not bit-reinterpreting) conversion between lane types.
// Backends specialize VecConvert in their convert.h; apply() returns Vec<dst_t>
// when dst_n == 1 and VecN<dst_t, dst_n> otherwise.
template <typename dst_t, int dst_n, typename src_t, int src_n>
struct VecConvert;

template <typename dst_t, int dst_n>
using VecConvertResult =
    std::conditional_t<dst_n == 1, Vec<dst_t>, VecN<dst_t, dst_n>>;

template <typename dst_t, typename src_t>
inline Vec<dst_t> convert(const Vec<src_t>& src) {
  if constexpr (std::is_same_v<dst_t, src_t>) {
    return src;
  } else {
    return VecConvert<dst_t, 1, src_t, 1>::apply(src);
  }
}

template <typename dst_t, int dst_n, typename src_t, int src_n>
inline VecConvertResult<dst_t, dst_n> convert(const VecN<src_t, src_n>& src) {
  return VecConvert<dst_t, dst_n, src_t, src_n>::apply(src);
}

} // namespace MATHLIB_NAMESPACE

#endif // MATHLIB_VEC_N_H_ACTIVE
