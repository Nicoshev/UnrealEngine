// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.

#pragma once

#include "CoreTypes.h"
#include "Math/VectorRegister.h"

#if (PLATFORM_ENABLE_VECTORINTRINSICS_NEON && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))) || \
	(!PLATFORM_ENABLE_VECTORINTRINSICS_NEON && PLATFORM_ENABLE_VECTORINTRINSICS && (defined(__x86_64__) || defined(_M_X64)) && !PLATFORM_WASM && !defined(__cplusplus_cli) && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER)))
	#define UE_MATHCHAMP_INLINE 1
#else
	#define UE_MATHCHAMP_INLINE 0
#endif

#if UE_MATHCHAMP_INLINE
	#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && !defined(MATHLIB_AVX512)
		#define MATHLIB_AVX512
		#define UE_MATHCHAMP_DEFINED_AVX512_TEMP 1
	#endif
	#include "mathchamp/mathlib.h"
	#if defined(UE_MATHCHAMP_DEFINED_AVX512_TEMP)
		#undef MATHLIB_AVX512
		#undef UE_MATHCHAMP_DEFINED_AVX512_TEMP
	#endif
#endif

/**
 * UE::Mathchamp wraps Meta's Mathchamp (mathlib) family of 37 high-precision (<2 ULP),
 * cross-platform bitwise-deterministic single-precision SIMD math functions across
 * ARM64 (NEON, SVE) and x86-64 (AVX2, AVX-512).
 *
 * - On ARM64 (NEON/SVE) and x86-64 builds targeting AVX2+ or AVX-512, 4-wide Vector*
 *   operations execute inline with zero dispatch overhead.
 * - On baseline x86-64 builds (SSE4.2 minspec), Vector* and Batch* automatically
 *   runtime-dispatch via CPUID to AVX-512 (16-wide) or AVX2+FMA (8-wide), falling back
 *   gracefully on pre-AVX2 CPUs.
 */
namespace UE::Mathchamp
{
	/** Returns true when a hardware Mathchamp SIMD backend (NEON, SVE, AVX2, or AVX-512) is active on the current CPU. */
	CORE_API bool IsSupported();

#if UE_MATHCHAMP_INLINE
	namespace Private
	{
		FORCEINLINE mathlib::Vec<float> ToVec(VectorRegister4Float V)
		{
		#if PLATFORM_ENABLE_VECTORINTRINSICS_NEON
			return mathlib::Vec<float>(static_cast<float32x4_t>(V));
		#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
			// Replicate all 4 lanes across the 512-bit register so whole-vector fast-path predicates match 4-wide NEON.
			return mathlib::Vec<float>(_mm512_broadcast_f32x4(V));
		#else
			// Replicate all 4 lanes across both 128-bit halves so whole-vector fast-path predicates match 4-wide NEON.
			return mathlib::Vec<float>(_mm256_set_m128(V, V));
		#endif
		}

		FORCEINLINE VectorRegister4Float FromVec(const mathlib::Vec<float>& V)
		{
		#if PLATFORM_ENABLE_VECTORINTRINSICS_NEON
			return VectorRegister4Float(static_cast<float32x4_t>(V));
		#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
			return _mm512_castps512_ps128(static_cast<__m512>(V));
		#else
			return _mm256_castps256_ps128(static_cast<__m256>(V));
		#endif
		}
	}

	#define UE_MATHCHAMP_DEFINE_VEC_1(FuncName, MethodName) \
		FORCEINLINE VectorRegister4Float FuncName(VectorRegister4Float X) \
		{ \
			return Private::FromVec(Private::ToVec(X).MethodName()); \
		}

	#define UE_MATHCHAMP_DEFINE_VEC_2(FuncName, MethodName) \
		FORCEINLINE VectorRegister4Float FuncName(VectorRegister4Float A, VectorRegister4Float B) \
		{ \
			return Private::FromVec(Private::ToVec(A).MethodName(Private::ToVec(B))); \
		}
#else
	#define UE_MATHCHAMP_DEFINE_VEC_1(FuncName, MethodName) \
		CORE_API VectorRegister4Float FuncName(VectorRegister4Float X);

	#define UE_MATHCHAMP_DEFINE_VEC_2(FuncName, MethodName) \
		CORE_API VectorRegister4Float FuncName(VectorRegister4Float A, VectorRegister4Float B);
#endif

	// -------------------------------------------------------------------------
	// 4-wide VectorRegister4Float SIMD Operations (all 37 Mathchamp kernels)
	// -------------------------------------------------------------------------

	UE_MATHCHAMP_DEFINE_VEC_1(VectorCeil, ceil)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorFloor, floor)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorRound, round)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorLog, log)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorLog10, log10)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorLog2, log2)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorLog1p, log1p)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorExp, exp)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorExp2, exp2)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorExpm1, expm1)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorSin, sin)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorCos, cos)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorTan, tan)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorASin, asin)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorACos, acos)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorATan, atan)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorSinh, sinh)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorCosh, cosh)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorTanh, tanh)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorAsinh, asinh)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorAcosh, acosh)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorAtanh, atanh)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorErf, erf)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorErfc, erfc)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorErfinv, erfinv)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorLgamma, lgamma)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorDigamma, digamma)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorI0, i0)
	UE_MATHCHAMP_DEFINE_VEC_1(VectorI0e, i0e)

	UE_MATHCHAMP_DEFINE_VEC_2(VectorPow, pow)
	UE_MATHCHAMP_DEFINE_VEC_2(VectorATan2, atan2)
	UE_MATHCHAMP_DEFINE_VEC_2(VectorHypot, hypot)
	UE_MATHCHAMP_DEFINE_VEC_2(VectorFmod, fmod)
	UE_MATHCHAMP_DEFINE_VEC_2(VectorCopysign, copysign)
	UE_MATHCHAMP_DEFINE_VEC_2(VectorNextafter, nextafter)
	UE_MATHCHAMP_DEFINE_VEC_2(VectorIgamma, igamma)
	UE_MATHCHAMP_DEFINE_VEC_2(VectorIgammac, igammac)

	#undef UE_MATHCHAMP_DEFINE_VEC_1
	#undef UE_MATHCHAMP_DEFINE_VEC_2

#if UE_MATHCHAMP_INLINE
	FORCEINLINE void VectorSinCos(VectorRegister4Float* RESTRICT OutSin, VectorRegister4Float* RESTRICT OutCos, VectorRegister4Float Angles)
	{
		const mathlib::Vec<float> V = Private::ToVec(Angles);
		*OutSin = Private::FromVec(V.sin());
		*OutCos = Private::FromVec(V.cos());
	}

	FORCEINLINE VectorRegister4Float VectorMod(VectorRegister4Float X, VectorRegister4Float Y)
	{
		const VectorRegister4Float InvalidDivisorMask = VectorCompareLE(VectorAbs(Y), GlobalVectorConstants::SmallNumber);
		const VectorRegister4Float Result = VectorFmod(X, Y);
		return VectorSelect(InvalidDivisorMask, GlobalVectorConstants::FloatZero, Result);
	}
#else
	CORE_API void VectorSinCos(VectorRegister4Float* RESTRICT OutSin, VectorRegister4Float* RESTRICT OutCos, VectorRegister4Float Angles);
	CORE_API VectorRegister4Float VectorMod(VectorRegister4Float X, VectorRegister4Float Y);
#endif

	// -------------------------------------------------------------------------
	// Scalar Single-Value Helpers (evaluated via the same deterministic kernel)
	// -------------------------------------------------------------------------

	FORCEINLINE float ScalarSin(float X) { return VectorGetComponent(VectorSin(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarCos(float X) { return VectorGetComponent(VectorCos(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarTan(float X) { return VectorGetComponent(VectorTan(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarAsin(float X) { return VectorGetComponent(VectorASin(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarAcos(float X) { return VectorGetComponent(VectorACos(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarAtan(float X) { return VectorGetComponent(VectorATan(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarAtan2(float Y, float X) { return VectorGetComponent(VectorATan2(VectorSetFloat1(Y), VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarSinh(float X) { return VectorGetComponent(VectorSinh(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarCosh(float X) { return VectorGetComponent(VectorCosh(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarTanh(float X) { return VectorGetComponent(VectorTanh(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarAsinh(float X) { return VectorGetComponent(VectorAsinh(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarAcosh(float X) { return VectorGetComponent(VectorAcosh(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarAtanh(float X) { return VectorGetComponent(VectorAtanh(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarExp(float X) { return VectorGetComponent(VectorExp(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarExp2(float X) { return VectorGetComponent(VectorExp2(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarExpm1(float X) { return VectorGetComponent(VectorExpm1(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarLog(float X) { return VectorGetComponent(VectorLog(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarLog2(float X) { return VectorGetComponent(VectorLog2(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarLog10(float X) { return VectorGetComponent(VectorLog10(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarLog1p(float X) { return VectorGetComponent(VectorLog1p(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarPow(float Base, float Exponent) { return VectorGetComponent(VectorPow(VectorSetFloat1(Base), VectorSetFloat1(Exponent)), 0); }
	FORCEINLINE float ScalarErf(float X) { return VectorGetComponent(VectorErf(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarErfc(float X) { return VectorGetComponent(VectorErfc(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarErfinv(float X) { return VectorGetComponent(VectorErfinv(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarLgamma(float X) { return VectorGetComponent(VectorLgamma(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarDigamma(float X) { return VectorGetComponent(VectorDigamma(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarI0(float X) { return VectorGetComponent(VectorI0(VectorSetFloat1(X)), 0); }
	FORCEINLINE float ScalarI0e(float X) { return VectorGetComponent(VectorI0e(VectorSetFloat1(X)), 0); }

	// -------------------------------------------------------------------------
	// Full-Width Contiguous Array Batch Kernels (16-wide AVX-512 / 8-wide AVX2 / 4-wide NEON / SVE)
	// Out and In pointers may safely alias for in-place evaluation.
	// -------------------------------------------------------------------------

	CORE_API void BatchCeil(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchFloor(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchRound(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchLog(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchLog10(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchLog2(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchLog1p(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchExp(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchExp2(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchExpm1(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchSin(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchCos(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchSinCos(float* OutSin, float* OutCos, const float* In, SIZE_T Num);
	CORE_API void BatchTan(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAsin(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAcos(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAsinClamped(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAcosClamped(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAtan(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchSinh(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchCosh(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchTanh(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAsinh(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAcosh(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchAtanh(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchErf(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchErfc(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchErfinv(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchLgamma(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchDigamma(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchI0(float* Out, const float* In, SIZE_T Num);
	CORE_API void BatchI0e(float* Out, const float* In, SIZE_T Num);

	CORE_API void BatchPow(float* Out, const float* Base, const float* Exponent, SIZE_T Num);
	CORE_API void BatchPowScalar(float* Out, const float* Base, float Exponent, SIZE_T Num);
	CORE_API void BatchAtan2(float* Out, const float* Y, const float* X, SIZE_T Num);
	CORE_API void BatchHypot(float* Out, const float* X, const float* Y, SIZE_T Num);
	CORE_API void BatchFmod(float* Out, const float* X, const float* Y, SIZE_T Num);
	CORE_API void BatchCopysign(float* Out, const float* Magnitude, const float* Sign, SIZE_T Num);
	CORE_API void BatchNextafter(float* Out, const float* From, const float* To, SIZE_T Num);
	CORE_API void BatchIgamma(float* Out, const float* A, const float* X, SIZE_T Num);
	CORE_API void BatchIgammac(float* Out, const float* A, const float* X, SIZE_T Num);

	// -------------------------------------------------------------------------
	// Fused Zero-Allocation Domain / DSP / ML Batch Kernels
	// -------------------------------------------------------------------------

	/** Out[i] = (In[i] > 0.0f) ? log(In[i]) : 0.0f */
	CORE_API void BatchLogSafeZero(float* Out, const float* In, SIZE_T Num);

	/** Out[i] = (Base_i > Epsilon) ? pow(Base_i, Exp_i) : 0.0f (supports scalar-constant or array operands) */
	CORE_API void BatchPowSafePositive(float* Out, const float* Base, bool bBaseConstant, const float* Exponent, bool bExpConstant, float Epsilon, SIZE_T Num);

	/** Out[i] = (|Y_i| <= SmallNumber) ? 0.0f : fmod(X_i, Y_i) (supports scalar-constant or array operands) */
	CORE_API void BatchModSafeDivisor(float* Out, const float* X, bool bXConstant, const float* Y, bool bYConstant, float SmallNumber, SIZE_T Num);

	/** Out[i] = atan2(Y_i, X_i) (supports scalar-constant or array operands) */
	CORE_API void BatchAtan2Broadcast(float* Out, const float* Y, bool bYConstant, const float* X, bool bXConstant, SIZE_T Num);

	/** Out[i] = OutputScale * atan((In[i] + Bias) * InputScale) */
	CORE_API void BatchAffineAtan(float* Out, const float* In, float Bias, float InputScale, float OutputScale, SIZE_T Num);

	/** Out[i] = OutputScale * tanh((In[i] + Bias) * InputScale) */
	CORE_API void BatchAffineTanh(float* Out, const float* In, float Bias, float InputScale, float OutputScale, SIZE_T Num);

	/** Out[i] = OutputScale * sin(ClampAbs > 0 ? clamp((In[i] + Bias) * InputScale, -ClampAbs, ClampAbs) : (In[i] + Bias) * InputScale) */
	CORE_API void BatchAffineSin(float* Out, const float* In, float Bias, float InputScale, float ClampAbs, float OutputScale, SIZE_T Num);

	/** InOut[i] = Scale * log10(max(InOut[i], MinimumValue)) */
	CORE_API void BatchClampedLog10ScaleInPlace(float* InOut, float MinimumValue, float Scale, SIZE_T Num);

	/** Out[i] = 1.0f / (1.0f + exp(-In[i])) */
	CORE_API void BatchSigmoid(float* Out, const float* In, SIZE_T Num);

	/** Out[i] = (In[i] >= 0.0f) ? In[i] : Alpha * expm1(In[i]) */
	CORE_API void BatchElu(float* Out, const float* In, float Alpha, SIZE_T Num);

	/** Out[i] = (In[i] > 0.0f) ? (Gamma * In[i]) : (Gamma * Alpha * expm1(In[i])) */
	CORE_API void BatchSelu(float* Out, const float* In, float Alpha, float Gamma, SIZE_T Num);

	/** Out[i] = 0.5f * In[i] * (1.0f + erf(In[i] * sqrt(0.5f))) */
	CORE_API void BatchGelu(float* Out, const float* In, SIZE_T Num);

	/** Out[i] = In[i] / (1.0f + exp(-1.702f * In[i])) */
	CORE_API void BatchQuickGelu(float* Out, const float* In, SIZE_T Num);

	/** Out[i] = log1p(exp(-|In[i]|)) + max(In[i], 0.0f) (overflow-safe Softplus) */
	CORE_API void BatchSoftplus(float* Out, const float* In, SIZE_T Num);
}
