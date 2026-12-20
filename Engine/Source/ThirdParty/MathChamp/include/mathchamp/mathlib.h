/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#if !defined(MATHLIB_MULTI_ISA_DISPATCH) && defined(MATHLIB_DEFAULT_NAMESPACE_INCLUDED)
// Already included in the default mathlib namespace.
#else
#if !defined(MATHLIB_MULTI_ISA_DISPATCH)
#define MATHLIB_DEFAULT_NAMESPACE_INCLUDED
#endif

#ifndef MATHLIB_NAMESPACE
#define MATHLIB_NAMESPACE mathlib
#define MATHLIB_DEFINED_DEFAULT_NAMESPACE_MACRO
#endif

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4146 4244 4305 4456 4457 4458 4459)
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-WDouble-promotion"
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#endif

// Save and clear any outer CPU_CAPABILITY_* macro when doing a multi-ISA dispatch pass.
#if defined(MATHLIB_MULTI_ISA_DISPATCH)
#undef CPU_CAPABILITY_AVX512
#undef CPU_CAPABILITY_AVX2
#undef CPU_CAPABILITY_SVE
#undef CPU_CAPABILITY_NEON
#endif

// Selects the SIMD backend, then pulls in the math kernels written against it.
//
//   x86-64   AVX2 (needs -mavx2 -mfma or /arch:AVX2). Define MATHLIB_AVX512 for
//            AVX512 (needs -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma or /arch:AVX512).
//   aarch64  NEON. Define MATHLIB_SVE for SVE (needs +sve in -march and
//            -msve-vector-bits=<N>, any supported length).
//
// When MATHLIB_MULTI_ISA_DISPATCH is defined, callers supply function-level ISA
// target attributes (Clang/GCC) or intrinsics (MSVC) for runtime CPUID dispatch.

#if defined(__x86_64__) || defined(_M_X64)
#if defined(MATHLIB_AVX512)
#if !defined(MATHLIB_MULTI_ISA_DISPATCH)
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || \
    !defined(__AVX512VL__) || !defined(__AVX512DQ__) || (!defined(__FMA__) && !defined(_MSC_VER))
#error "MATHLIB_AVX512 needs -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma (or /arch:AVX512)"
#endif
#endif
#define CPU_CAPABILITY_AVX512
#else
#if !defined(MATHLIB_MULTI_ISA_DISPATCH)
#if !defined(__AVX2__) || (!defined(__FMA__) && !defined(_MSC_VER))
#error "mathlib needs -mavx2 -mfma (or /arch:AVX2) on x86-64"
#endif
#endif
#define CPU_CAPABILITY_AVX2
#endif
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
#if defined(MATHLIB_SVE)
#if !defined(MATHLIB_MULTI_ISA_DISPATCH)
#if !defined(__ARM_FEATURE_SVE)
#error "MATHLIB_SVE needs an SVE target, e.g. -march=armv8.2-a+sve"
#endif
#if !defined(__ARM_FEATURE_SVE_BITS) || __ARM_FEATURE_SVE_BITS == 0
#error "MATHLIB_SVE needs a fixed vector length: -msve-vector-bits=<N>"
#endif
#endif
#define CPU_CAPABILITY_SVE
#else
#define CPU_CAPABILITY_NEON
#endif
#else
#error "mathlib supports x86-64 (AVX2, AVX512) and aarch64 (NEON, SVE)"
#endif

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "vec_base.h"
#include "vec_n.h"

#if defined(CPU_CAPABILITY_AVX512)
#include "avx512/cast.h"
#include "avx512/convert.h"
#include "avx512/double.h"
#include "avx512/float.h"
#include "avx512/int.h"
#elif defined(CPU_CAPABILITY_AVX2)
#include "avx2/cast.h"
#include "avx2/convert.h"
#include "avx2/double.h"
#include "avx2/float.h"
#include "avx2/int.h"
#elif defined(CPU_CAPABILITY_SVE)
#include "sve/cast.h"
#include "sve/convert.h"
#include "sve/double.h"
#include "sve/float.h"
#include "sve/int.h"
#elif defined(CPU_CAPABILITY_NEON)
#include "neon/cast.h"
#include "neon/convert.h"
#include "neon/double.h"
#include "neon/float.h"
#include "neon/int.h"
#include "neon/uint.h"
#endif

// single.h is written without a namespace of its own and every header it
// needs is already included above, so it is placed in MATHLIB_NAMESPACE here.
namespace MATHLIB_NAMESPACE {
#include "math/single.h"
} // namespace MATHLIB_NAMESPACE

#ifdef ptrue
#undef ptrue
#endif

// Clear per-pass header guards so multi-ISA dispatch TUs can instantiate another backend namespace.
#undef MATHLIB_VEC_BASE_H_ACTIVE
#undef MATHLIB_VEC_N_H_ACTIVE
#undef MATHLIB_MATH_SINGLE_H_ACTIVE
#undef MATHLIB_AVX2_CAST_H_ACTIVE
#undef MATHLIB_AVX2_CONVERT_H_ACTIVE
#undef MATHLIB_AVX2_DOUBLE_H_ACTIVE
#undef MATHLIB_AVX2_FLOAT_H_ACTIVE
#undef MATHLIB_AVX2_INT_H_ACTIVE
#undef MATHLIB_AVX512_CAST_H_ACTIVE
#undef MATHLIB_AVX512_CONVERT_H_ACTIVE
#undef MATHLIB_AVX512_DOUBLE_H_ACTIVE
#undef MATHLIB_AVX512_FLOAT_H_ACTIVE
#undef MATHLIB_AVX512_INT_H_ACTIVE
#undef MATHLIB_NEON_CAST_H_ACTIVE
#undef MATHLIB_NEON_CONVERT_H_ACTIVE
#undef MATHLIB_NEON_DOUBLE_H_ACTIVE
#undef MATHLIB_NEON_FLOAT_H_ACTIVE
#undef MATHLIB_NEON_INT_H_ACTIVE
#undef MATHLIB_NEON_UINT_H_ACTIVE
#undef MATHLIB_SVE_CAST_H_ACTIVE
#undef MATHLIB_SVE_CONVERT_H_ACTIVE
#undef MATHLIB_SVE_DOUBLE_H_ACTIVE
#undef MATHLIB_SVE_FLOAT_H_ACTIVE
#undef MATHLIB_SVE_HELPER_H_ACTIVE
#undef MATHLIB_SVE_INT_H_ACTIVE

#if defined(MATHLIB_MULTI_ISA_DISPATCH)
#undef CPU_CAPABILITY_AVX512
#undef CPU_CAPABILITY_AVX2
#undef CPU_CAPABILITY_SVE
#undef CPU_CAPABILITY_NEON
#endif

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#if defined(MATHLIB_DEFINED_DEFAULT_NAMESPACE_MACRO)
#undef MATHLIB_NAMESPACE
#undef MATHLIB_DEFINED_DEFAULT_NAMESPACE_MACRO
#endif

#endif // !defined(MATHLIB_MULTI_ISA_DISPATCH) && defined(MATHLIB_DEFAULT_NAMESPACE_INCLUDED)
