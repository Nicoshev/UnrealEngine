// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.

#include "Math/UnrealMathChamp.h"
#include "HAL/PlatformMisc.h"
#include "Math/UnrealMathUtility.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>

#if !PLATFORM_ENABLE_VECTORINTRINSICS_NEON && PLATFORM_ENABLE_VECTORINTRINSICS && (defined(__x86_64__) || defined(_M_X64)) && !PLATFORM_WASM && !defined(__cplusplus_cli)
	#define UE_MATHCHAMP_X64_RUNTIME_DISPATCH 1
#else
	#define UE_MATHCHAMP_X64_RUNTIME_DISPATCH 0
#endif

// ============================================================================
// Multi-ISA Backend Instantiations on x86-64 (AVX2+FMA and AVX-512)
// ============================================================================
#if UE_MATHCHAMP_X64_RUNTIME_DISPATCH

#include <immintrin.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

#define MATHLIB_MULTI_ISA_DISPATCH
#define MATHLIB_NAMESPACE mathlib_avx2
#include "mathchamp/mathlib.h"
#undef MATHLIB_NAMESPACE
#undef MATHLIB_MULTI_ISA_DISPATCH

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,fma")
#endif

#define MATHLIB_MULTI_ISA_DISPATCH
#define MATHLIB_AVX512
#define MATHLIB_NAMESPACE mathlib_avx512
#include "mathchamp/mathlib.h"
#undef MATHLIB_NAMESPACE
#undef MATHLIB_AVX512
#undef MATHLIB_MULTI_ISA_DISPATCH

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif // UE_MATHCHAMP_X64_RUNTIME_DISPATCH

namespace UE::MathChamp
{
	namespace FallbackBackend
	{
		// Self-contained portable scalar special-function fallbacks for pre-AVX2 x86-64 / non-SIMD targets
		// (avoids C++17 <cmath> special functions omitted by some standard libraries such as Apple libc++).
		inline float ScalarErfinvFallback(float X)
		{
			if (std::isnan(X))
			{
				return X;
			}
			if (X >= 1.0f)
			{
				return (X == 1.0f) ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
			}
			if (X <= -1.0f)
			{
				return (X == -1.0f) ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
			}
			if (X == 0.0f)
			{
				return X;
			}
			const double Xd = static_cast<double>(X);
			const double Ln = std::log((1.0 - Xd) * (1.0 + Xd));
			constexpr double InvPiA = 2.0 / (3.14159265358979323846 * 0.147);
			const double Term = InvPiA + 0.5 * Ln;
			double Y = std::copysign(std::sqrt(std::sqrt(Term * Term - Ln / 0.147) - Term), Xd);
			// Two Halley/Newton refinement steps against std::erf in double precision
			constexpr double TwoOverSqrtPi = 1.12837916709551257390;
			for (int Step = 0; Step < 2; ++Step)
			{
				const double Err = std::erf(Y) - Xd;
				Y -= Err / (TwoOverSqrtPi * std::exp(-Y * Y) - Y * Err);
			}
			return static_cast<float>(Y);
		}

		inline float ScalarI0Fallback(float X)
		{
			if (std::isnan(X))
			{
				return X;
			}
			const double Ax = std::abs(static_cast<double>(X));
			if (!std::isfinite(Ax))
			{
				return std::numeric_limits<float>::infinity();
			}
			if (Ax < 3.75)
			{
				const double T = (Ax / 3.75) * (Ax / 3.75);
				return static_cast<float>(1.0 + T * (3.5156229 + T * (3.0899424 + T * (1.2067492 + T * (0.2659732 + T * (0.0360768 + T * 0.0045813))))));
			}
			const double T = 3.75 / Ax;
			const double Poly = 0.39894228 + T * (0.01328592 + T * (0.00225319 + T * (-0.00157565 + T * (0.00916281 + T * (-0.02057706 + T * (0.02635537 + T * (-0.01647633 + T * 0.00392377)))))));
			return static_cast<float>((std::exp(Ax) / std::sqrt(Ax)) * Poly);
		}

		inline float ScalarI0eFallback(float X)
		{
			if (std::isnan(X))
			{
				return X;
			}
			const double Ax = std::abs(static_cast<double>(X));
			if (!std::isfinite(Ax))
			{
				return 0.0f;
			}
			if (Ax < 3.75)
			{
				const double T = (Ax / 3.75) * (Ax / 3.75);
				const double Val = 1.0 + T * (3.5156229 + T * (3.0899424 + T * (1.2067492 + T * (0.2659732 + T * (0.0360768 + T * 0.0045813)))));
				return static_cast<float>(Val * std::exp(-Ax));
			}
			const double T = 3.75 / Ax;
			const double Poly = 0.39894228 + T * (0.01328592 + T * (0.00225319 + T * (-0.00157565 + T * (0.00916281 + T * (-0.02057706 + T * (0.02635537 + T * (-0.01647633 + T * 0.00392377)))))));
			return static_cast<float>(Poly / std::sqrt(Ax));
		}

		inline float ScalarDigammaFallback(float X)
		{
			if (std::isnan(X))
			{
				return X;
			}
			double Xd = static_cast<double>(X);
			double Result = 0.0;
			if (Xd <= 0.0)
			{
				if (Xd == std::floor(Xd))
				{
					return std::numeric_limits<float>::quiet_NaN();
				}
				constexpr double Pi = 3.14159265358979323846;
				Result -= Pi / std::tan(Pi * Xd);
				Xd = 1.0 - Xd;
			}
			while (Xd < 8.0)
			{
				Result -= 1.0 / Xd;
				Xd += 1.0;
			}
			const double InvX = 1.0 / Xd;
			const double InvX2 = InvX * InvX;
			Result += std::log(Xd) - 0.5 * InvX - InvX2 * ((1.0 / 12.0) - InvX2 * ((1.0 / 120.0) - InvX2 * (1.0 / 252.0)));
			return static_cast<float>(Result);
		}

		inline void ScalarRegularizedGammaPair(double A, double X, double& OutP, double& OutQ)
		{
			if (std::isnan(A) || std::isnan(X) || A <= 0.0 || X < 0.0)
			{
				OutP = std::numeric_limits<double>::quiet_NaN();
				OutQ = std::numeric_limits<double>::quiet_NaN();
				return;
			}
			if (X == 0.0)
			{
				OutP = 0.0;
				OutQ = 1.0;
				return;
			}
			if (!std::isfinite(X))
			{
				OutP = 1.0;
				OutQ = 0.0;
				return;
			}
			const double LogPrefactor = -X + A * std::log(X) - std::lgamma(A);
			if (X < A + 1.0)
			{
				double Ap = A;
				double Term = 1.0 / A;
				double Sum = Term;
				for (int Iter = 0; Iter < 200; ++Iter)
				{
					Ap += 1.0;
					Term *= X / Ap;
					Sum += Term;
					if (std::abs(Term) <= std::abs(Sum) * 1e-14)
					{
						break;
					}
				}
				OutP = std::min(1.0, std::max(0.0, Sum * std::exp(LogPrefactor)));
				OutQ = 1.0 - OutP;
			}
			else
			{
				constexpr double Tiny = 1e-30;
				double B = X + 1.0 - A;
				double C = 1.0 / Tiny;
				double D = 1.0 / B;
				double H = D;
				for (int Iter = 1; Iter <= 200; ++Iter)
				{
					const double An = -static_cast<double>(Iter) * (static_cast<double>(Iter) - A);
					B += 2.0;
					D = An * D + B;
					if (std::abs(D) < Tiny) { D = Tiny; }
					C = B + An / C;
					if (std::abs(C) < Tiny) { C = Tiny; }
					D = 1.0 / D;
					const double Del = D * C;
					H *= Del;
					if (std::abs(Del - 1.0) <= 1e-14)
					{
						break;
					}
				}
				OutQ = std::min(1.0, std::max(0.0, H * std::exp(LogPrefactor)));
				OutP = 1.0 - OutQ;
			}
		}

		inline float ScalarIgammaFallback(float A, float X)
		{
			double P = 0.0;
			double Q = 0.0;
			ScalarRegularizedGammaPair(static_cast<double>(A), static_cast<double>(X), P, Q);
			return static_cast<float>(P);
		}

		inline float ScalarIgammacFallback(float A, float X)
		{
			double P = 0.0;
			double Q = 0.0;
			ScalarRegularizedGammaPair(static_cast<double>(A), static_cast<double>(X), P, Q);
			return static_cast<float>(Q);
		}

		template <typename FnT>
		inline VectorRegister4Float EvalVec1(VectorRegister4Float X, FnT Fn)
		{
			AlignedFloat4 V(X);
			V[0] = Fn(V[0]);
			V[1] = Fn(V[1]);
			V[2] = Fn(V[2]);
			V[3] = Fn(V[3]);
			return V.ToVectorRegister();
		}

		template <typename FnT>
		inline VectorRegister4Float EvalVec2(VectorRegister4Float A, VectorRegister4Float B, FnT Fn)
		{
			AlignedFloat4 VA(A);
			AlignedFloat4 VB(B);
			VA[0] = Fn(VA[0], VB[0]);
			VA[1] = Fn(VA[1], VB[1]);
			VA[2] = Fn(VA[2], VB[2]);
			VA[3] = Fn(VA[3], VB[3]);
			return VA.ToVectorRegister();
		}
	}

	// ========================================================================
	// Generic Vectorized Loop Runners Parameterized on Any mathlib Vec<float>
	// ========================================================================
	namespace KernelRunner
	{
		template <typename VecT, typename OpT>
		FORCEINLINE void ApplyUnary(float* Out, const float* In, SIZE_T Num, OpT Op)
		{
			if (Num == 0)
			{
				return;
			}
			constexpr SIZE_T Lanes = static_cast<SIZE_T>(VecT::size());
			SIZE_T Index = 0;
			for (; Index + 2 * Lanes <= Num; Index += 2 * Lanes)
			{
				const VecT V0 = VecT::loadu(In + Index);
				const VecT V1 = VecT::loadu(In + Index + Lanes);
				const VecT R0 = Op(V0);
				const VecT R1 = Op(V1);
				R0.store(Out + Index);
				R1.store(Out + Index + Lanes);
			}
			for (; Index + Lanes <= Num; Index += Lanes)
			{
				const VecT V0 = VecT::loadu(In + Index);
				Op(V0).store(Out + Index);
			}
			if (Index < Num)
			{
				const SIZE_T Rem = Num - Index;
				alignas(64) float TailIn[Lanes];
				alignas(64) float TailOut[Lanes];
				const float Pad = In[Index];
				for (SIZE_T Lane = 0; Lane < Lanes; ++Lane)
				{
					TailIn[Lane] = (Lane < Rem) ? In[Index + Lane] : Pad;
				}
				Op(VecT::loadu(TailIn)).store(TailOut);
				std::memcpy(Out + Index, TailOut, Rem * sizeof(float));
			}
		}

		template <typename VecT, typename OpT>
		FORCEINLINE void ApplySinCos(float* OutSin, float* OutCos, const float* In, SIZE_T Num, OpT Op)
		{
			if (Num == 0)
			{
				return;
			}
			constexpr SIZE_T Lanes = static_cast<SIZE_T>(VecT::size());
			SIZE_T Index = 0;
			for (; Index + Lanes <= Num; Index += Lanes)
			{
				const VecT V = VecT::loadu(In + Index);
				VecT S;
				VecT C;
				Op(V, S, C);
				S.store(OutSin + Index);
				C.store(OutCos + Index);
			}
			if (Index < Num)
			{
				const SIZE_T Rem = Num - Index;
				alignas(64) float TailIn[Lanes];
				alignas(64) float TailSin[Lanes];
				alignas(64) float TailCos[Lanes];
				const float Pad = In[Index];
				for (SIZE_T Lane = 0; Lane < Lanes; ++Lane)
				{
					TailIn[Lane] = (Lane < Rem) ? In[Index + Lane] : Pad;
				}
				VecT S;
				VecT C;
				Op(VecT::loadu(TailIn), S, C);
				S.store(TailSin);
				C.store(TailCos);
				std::memcpy(OutSin + Index, TailSin, Rem * sizeof(float));
				std::memcpy(OutCos + Index, TailCos, Rem * sizeof(float));
			}
		}

		template <typename VecT, typename OpT>
		FORCEINLINE void ApplyBinary(float* Out, const float* A, const float* B, SIZE_T Num, OpT Op)
		{
			if (Num == 0)
			{
				return;
			}
			constexpr SIZE_T Lanes = static_cast<SIZE_T>(VecT::size());
			SIZE_T Index = 0;
			for (; Index + 2 * Lanes <= Num; Index += 2 * Lanes)
			{
				const VecT A0 = VecT::loadu(A + Index);
				const VecT B0 = VecT::loadu(B + Index);
				const VecT A1 = VecT::loadu(A + Index + Lanes);
				const VecT B1 = VecT::loadu(B + Index + Lanes);
				const VecT R0 = Op(A0, B0);
				const VecT R1 = Op(A1, B1);
				R0.store(Out + Index);
				R1.store(Out + Index + Lanes);
			}
			for (; Index + Lanes <= Num; Index += Lanes)
			{
				Op(VecT::loadu(A + Index), VecT::loadu(B + Index)).store(Out + Index);
			}
			if (Index < Num)
			{
				const SIZE_T Rem = Num - Index;
				alignas(64) float TailA[Lanes];
				alignas(64) float TailB[Lanes];
				alignas(64) float TailOut[Lanes];
				const float PadA = A[Index];
				const float PadB = B[Index];
				for (SIZE_T Lane = 0; Lane < Lanes; ++Lane)
				{
					TailA[Lane] = (Lane < Rem) ? A[Index + Lane] : PadA;
					TailB[Lane] = (Lane < Rem) ? B[Index + Lane] : PadB;
				}
				Op(VecT::loadu(TailA), VecT::loadu(TailB)).store(TailOut);
				std::memcpy(Out + Index, TailOut, Rem * sizeof(float));
			}
		}

		template <typename VecT, typename OpT>
		FORCEINLINE void ApplyBinaryBroadcast(float* Out, const float* A, bool bAConstant, const float* B, bool bBConstant, SIZE_T Num, OpT Op)
		{
			if (Num == 0)
			{
				return;
			}
			if (!bAConstant && !bBConstant)
			{
				ApplyBinary<VecT>(Out, A, B, Num, Op);
				return;
			}
			if (!bAConstant && bBConstant)
			{
				const VecT BConst(*B);
				ApplyUnary<VecT>(Out, A, Num, [&](const VecT& AVec) { return Op(AVec, BConst); });
				return;
			}
			if (bAConstant && !bBConstant)
			{
				const VecT AConst(*A);
				ApplyUnary<VecT>(Out, B, Num, [&](const VecT& BVec) { return Op(AConst, BVec); });
				return;
			}
			// Both operands are scalar constants: evaluate a single SIMD vector and broadcast out.
			constexpr SIZE_T Lanes = static_cast<SIZE_T>(VecT::size());
			const VecT Res = Op(VecT(*A), VecT(*B));
			SIZE_T Index = 0;
			for (; Index + Lanes <= Num; Index += Lanes)
			{
				Res.store(Out + Index);
			}
			if (Index < Num)
			{
				alignas(64) float TailOut[Lanes];
				Res.store(TailOut);
				std::memcpy(Out + Index, TailOut, (Num - Index) * sizeof(float));
			}
		}
	}

// Macro generating the full suite of batch (and 4-wide) entry points for a specific mathlib Vec<float> backend.
#define UE_MATHCHAMP_DEFINE_BACKEND_KERNELS(BackendNs, VecType, ZeroUpperStmt) \
	namespace BackendNs \
	{ \
		using VecF = VecType; \
		FORCENOINLINE void BatchCeil(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.ceil(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchFloor(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.floor(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchRound(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.round(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchLog(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.log(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchLog10(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.log10(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchLog2(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.log2(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchLog1p(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.log1p(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchExp(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.exp(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchExp2(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.exp2(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchExpm1(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.expm1(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchSin(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.sin(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchCos(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.cos(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchSinCos(float* OutSin, float* OutCos, const float* In, SIZE_T Num) { KernelRunner::ApplySinCos<VecF>(OutSin, OutCos, In, Num, [](const VecF& X, VecF& S, VecF& C) { S = X.sin(); C = X.cos(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchTan(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.tan(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAsin(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.asin(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAcos(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.acos(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAsinClamped(float* Out, const float* In, SIZE_T Num) { const VecF NegOne(-1.0f); const VecF PosOne(1.0f); KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return clamp(X, NegOne, PosOne).asin(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAcosClamped(float* Out, const float* In, SIZE_T Num) { const VecF NegOne(-1.0f); const VecF PosOne(1.0f); KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return clamp(X, NegOne, PosOne).acos(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAtan(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.atan(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchSinh(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.sinh(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchCosh(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.cosh(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchTanh(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.tanh(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAsinh(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.asinh(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAcosh(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.acosh(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAtanh(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.atanh(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchErf(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.erf(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchErfc(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.erfc(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchErfinv(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.erfinv(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchLgamma(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.lgamma(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchDigamma(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.digamma(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchI0(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.i0(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchI0e(float* Out, const float* In, SIZE_T Num) { KernelRunner::ApplyUnary<VecF>(Out, In, Num, [](const VecF& X) { return X.i0e(); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchPow(float* Out, const float* Base, const float* Exponent, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, Base, Exponent, Num, [](const VecF& A, const VecF& B) { return A.pow(B); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchPowScalar(float* Out, const float* Base, float Exponent, SIZE_T Num) { const VecF ExpVec(Exponent); KernelRunner::ApplyUnary<VecF>(Out, Base, Num, [&](const VecF& A) { return A.pow(ExpVec); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchAtan2(float* Out, const float* Y, const float* X, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, Y, X, Num, [](const VecF& YV, const VecF& XV) { return YV.atan2(XV); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchHypot(float* Out, const float* X, const float* Y, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, X, Y, Num, [](const VecF& A, const VecF& B) { return A.hypot(B); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchFmod(float* Out, const float* X, const float* Y, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, X, Y, Num, [](const VecF& A, const VecF& B) { return A.fmod(B); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchCopysign(float* Out, const float* Magnitude, const float* Sign, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, Magnitude, Sign, Num, [](const VecF& A, const VecF& B) { return A.copysign(B); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchNextafter(float* Out, const float* From, const float* To, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, From, To, Num, [](const VecF& A, const VecF& B) { return A.nextafter(B); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchIgamma(float* Out, const float* A, const float* X, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, A, X, Num, [](const VecF& AV, const VecF& XV) { return AV.igamma(XV); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchIgammac(float* Out, const float* A, const float* X, SIZE_T Num) { KernelRunner::ApplyBinary<VecF>(Out, A, X, Num, [](const VecF& AV, const VecF& XV) { return AV.igammac(XV); }); ZeroUpperStmt; } \
		FORCENOINLINE void BatchLogSafeZero(float* Out, const float* In, SIZE_T Num) \
		{ \
			const VecF Zero(0.0f); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return VecF::blendv(Zero, X.log(), X > Zero); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchPowSafePositive(float* Out, const float* Base, bool bBaseConstant, const float* Exponent, bool bExpConstant, float Epsilon, SIZE_T Num) \
		{ \
			const VecF EpsVec(Epsilon); \
			const VecF Zero(0.0f); \
			KernelRunner::ApplyBinaryBroadcast<VecF>(Out, Base, bBaseConstant, Exponent, bExpConstant, Num, [&](const VecF& A, const VecF& B) { return VecF::blendv(Zero, A.pow(B), A > EpsVec); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchModSafeDivisor(float* Out, const float* X, bool bXConstant, const float* Y, bool bYConstant, float SmallNumber, SIZE_T Num) \
		{ \
			const VecF SmallVec(SmallNumber); \
			const VecF Zero(0.0f); \
			KernelRunner::ApplyBinaryBroadcast<VecF>(Out, X, bXConstant, Y, bYConstant, Num, [&](const VecF& A, const VecF& B) { return VecF::blendv(A.fmod(B), Zero, B.abs() <= SmallVec); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchAtan2Broadcast(float* Out, const float* Y, bool bYConstant, const float* X, bool bXConstant, SIZE_T Num) \
		{ \
			KernelRunner::ApplyBinaryBroadcast<VecF>(Out, Y, bYConstant, X, bXConstant, Num, [](const VecF& YV, const VecF& XV) { return YV.atan2(XV); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchAffineAtan(float* Out, const float* In, float Bias, float InputScale, float OutputScale, SIZE_T Num) \
		{ \
			const VecF BiasV(Bias); \
			const VecF InScaleV(InputScale); \
			const VecF OutScaleV(OutputScale); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return ((X + BiasV) * InScaleV).atan() * OutScaleV; }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchAffineTanh(float* Out, const float* In, float Bias, float InputScale, float OutputScale, SIZE_T Num) \
		{ \
			const VecF BiasV(Bias); \
			const VecF InScaleV(InputScale); \
			const VecF OutScaleV(OutputScale); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return ((X + BiasV) * InScaleV).tanh() * OutScaleV; }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchAffineSin(float* Out, const float* In, float Bias, float InputScale, float ClampAbs, float OutputScale, SIZE_T Num) \
		{ \
			const VecF BiasV(Bias); \
			const VecF InScaleV(InputScale); \
			const VecF OutScaleV(OutputScale); \
			if (ClampAbs > 0.0f) \
			{ \
				const VecF MinV(-ClampAbs); \
				const VecF MaxV(ClampAbs); \
				KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return clamp((X + BiasV) * InScaleV, MinV, MaxV).sin() * OutScaleV; }); \
			} \
			else \
			{ \
				KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return ((X + BiasV) * InScaleV).sin() * OutScaleV; }); \
			} \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchClampedLog10ScaleInPlace(float* InOut, float MinimumValue, float Scale, SIZE_T Num) \
		{ \
			const VecF MinV(MinimumValue); \
			const VecF ScaleV(Scale); \
			KernelRunner::ApplyUnary<VecF>(InOut, InOut, Num, [&](const VecF& X) { return maximum(X, MinV).log10() * ScaleV; }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchSigmoid(float* Out, const float* In, SIZE_T Num) \
		{ \
			const VecF One(1.0f); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return One / (One + X.neg().exp()); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchElu(float* Out, const float* In, float Alpha, SIZE_T Num) \
		{ \
			const VecF Zero(0.0f); \
			const VecF AlphaV(Alpha); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return VecF::blendv(AlphaV * X.expm1(), X, X >= Zero); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchSelu(float* Out, const float* In, float Alpha, float Gamma, SIZE_T Num) \
		{ \
			const VecF Zero(0.0f); \
			const VecF GammaV(Gamma); \
			const VecF GammaAlphaV(Gamma * Alpha); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return VecF::blendv(GammaAlphaV * X.expm1(), GammaV * X, X > Zero); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchGelu(float* Out, const float* In, SIZE_T Num) \
		{ \
			const VecF Half(0.5f); \
			const VecF One(1.0f); \
			const VecF InvSqrt2(0.7071067811865475244f); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return Half * X * (One + (X * InvSqrt2).erf()); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchQuickGelu(float* Out, const float* In, SIZE_T Num) \
		{ \
			const VecF One(1.0f); \
			const VecF NegSlope(-1.702f); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return X / (One + (X * NegSlope).exp()); }); \
			ZeroUpperStmt; \
		} \
		FORCENOINLINE void BatchSoftplus(float* Out, const float* In, SIZE_T Num) \
		{ \
			const VecF Zero(0.0f); \
			KernelRunner::ApplyUnary<VecF>(Out, In, Num, [&](const VecF& X) { return maximum(X, Zero) + X.abs().neg().exp().log1p(); }); \
			ZeroUpperStmt; \
		} \
	}

#if PLATFORM_ENABLE_VECTORINTRINSICS_NEON && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
	UE_MATHCHAMP_DEFINE_BACKEND_KERNELS(NativeArmBackend, mathlib::Vec<float>, (void)0)
#endif

#if UE_MATHCHAMP_X64_RUNTIME_DISPATCH
	#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVX__)
		#define UE_MATHCHAMP_ZEROUPPER() _mm256_zeroupper()
	#else
		#define UE_MATHCHAMP_ZEROUPPER() (void)0
	#endif

	#if defined(__clang__)
	#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
	#elif defined(__GNUC__)
	#pragma GCC push_options
	#pragma GCC target("avx2,fma")
	#endif

	UE_MATHCHAMP_DEFINE_BACKEND_KERNELS(AVX2Backend, mathlib_avx2::Vec<float>, UE_MATHCHAMP_ZEROUPPER())

#if !UE_MATHCHAMP_INLINE
	namespace AVX2Vec4Backend
	{
		using VecF = mathlib_avx2::Vec<float>;

		FORCEINLINE VecF Broadcast4(VectorRegister4Float V)
		{
			return VecF(_mm256_set_m128(V, V));
		}

		FORCEINLINE VectorRegister4Float Extract4(const VecF& V)
		{
		#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVX__)
			alignas(32) float Tmp[8];
			V.store(Tmp);
			_mm256_zeroupper();
			return _mm_load_ps(Tmp);
		#else
			return _mm256_castps256_ps128(static_cast<__m256>(V));
		#endif
		}

		#define UE_MATHCHAMP_AVX2_VEC1(FuncName, MethodName) \
			FORCENOINLINE VectorRegister4Float FuncName(VectorRegister4Float X) \
			{ \
				return Extract4(Broadcast4(X).MethodName()); \
			}

		#define UE_MATHCHAMP_AVX2_VEC2(FuncName, MethodName) \
			FORCENOINLINE VectorRegister4Float FuncName(VectorRegister4Float A, VectorRegister4Float B) \
			{ \
				return Extract4(Broadcast4(A).MethodName(Broadcast4(B))); \
			}

		UE_MATHCHAMP_AVX2_VEC1(VectorCeil, ceil)
		UE_MATHCHAMP_AVX2_VEC1(VectorFloor, floor)
		UE_MATHCHAMP_AVX2_VEC1(VectorRound, round)
		UE_MATHCHAMP_AVX2_VEC1(VectorLog, log)
		UE_MATHCHAMP_AVX2_VEC1(VectorLog10, log10)
		UE_MATHCHAMP_AVX2_VEC1(VectorLog2, log2)
		UE_MATHCHAMP_AVX2_VEC1(VectorLog1p, log1p)
		UE_MATHCHAMP_AVX2_VEC1(VectorExp, exp)
		UE_MATHCHAMP_AVX2_VEC1(VectorExp2, exp2)
		UE_MATHCHAMP_AVX2_VEC1(VectorExpm1, expm1)
		UE_MATHCHAMP_AVX2_VEC1(VectorSin, sin)
		UE_MATHCHAMP_AVX2_VEC1(VectorCos, cos)
		UE_MATHCHAMP_AVX2_VEC1(VectorTan, tan)
		UE_MATHCHAMP_AVX2_VEC1(VectorASin, asin)
		UE_MATHCHAMP_AVX2_VEC1(VectorACos, acos)
		UE_MATHCHAMP_AVX2_VEC1(VectorATan, atan)
		UE_MATHCHAMP_AVX2_VEC1(VectorSinh, sinh)
		UE_MATHCHAMP_AVX2_VEC1(VectorCosh, cosh)
		UE_MATHCHAMP_AVX2_VEC1(VectorTanh, tanh)
		UE_MATHCHAMP_AVX2_VEC1(VectorAsinh, asinh)
		UE_MATHCHAMP_AVX2_VEC1(VectorAcosh, acosh)
		UE_MATHCHAMP_AVX2_VEC1(VectorAtanh, atanh)
		UE_MATHCHAMP_AVX2_VEC1(VectorErf, erf)
		UE_MATHCHAMP_AVX2_VEC1(VectorErfc, erfc)
		UE_MATHCHAMP_AVX2_VEC1(VectorErfinv, erfinv)
		UE_MATHCHAMP_AVX2_VEC1(VectorLgamma, lgamma)
		UE_MATHCHAMP_AVX2_VEC1(VectorDigamma, digamma)
		UE_MATHCHAMP_AVX2_VEC1(VectorI0, i0)
		UE_MATHCHAMP_AVX2_VEC1(VectorI0e, i0e)

		UE_MATHCHAMP_AVX2_VEC2(VectorPow, pow)
		UE_MATHCHAMP_AVX2_VEC2(VectorATan2, atan2)
		UE_MATHCHAMP_AVX2_VEC2(VectorHypot, hypot)
		UE_MATHCHAMP_AVX2_VEC2(VectorFmod, fmod)
		UE_MATHCHAMP_AVX2_VEC2(VectorCopysign, copysign)
		UE_MATHCHAMP_AVX2_VEC2(VectorNextafter, nextafter)
		UE_MATHCHAMP_AVX2_VEC2(VectorIgamma, igamma)
		UE_MATHCHAMP_AVX2_VEC2(VectorIgammac, igammac)

		#undef UE_MATHCHAMP_AVX2_VEC1
		#undef UE_MATHCHAMP_AVX2_VEC2

		FORCENOINLINE void VectorSinCos(VectorRegister4Float* RESTRICT OutSin, VectorRegister4Float* RESTRICT OutCos, VectorRegister4Float Angles)
		{
			const VecF V = Broadcast4(Angles);
			const VecF S = V.sin();
			const VecF C = V.cos();
		#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVX__)
			alignas(32) float TmpS[8];
			alignas(32) float TmpC[8];
			S.store(TmpS);
			C.store(TmpC);
			_mm256_zeroupper();
			*OutSin = _mm_load_ps(TmpS);
			*OutCos = _mm_load_ps(TmpC);
		#else
			*OutSin = _mm256_castps256_ps128(static_cast<__m256>(S));
			*OutCos = _mm256_castps256_ps128(static_cast<__m256>(C));
		#endif
		}
	}
#endif // !UE_MATHCHAMP_INLINE

	#if defined(__clang__)
	#pragma clang attribute pop
	#elif defined(__GNUC__)
	#pragma GCC pop_options
	#endif

	#if defined(__clang__)
	#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma"))), apply_to = function)
	#elif defined(__GNUC__)
	#pragma GCC push_options
	#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,fma")
	#endif

	UE_MATHCHAMP_DEFINE_BACKEND_KERNELS(AVX512Backend, mathlib_avx512::Vec<float>, UE_MATHCHAMP_ZEROUPPER())

	#if defined(__clang__)
	#pragma clang attribute pop
	#elif defined(__GNUC__)
	#pragma GCC pop_options
	#endif

	#undef UE_MATHCHAMP_ZEROUPPER

	enum class ERuntimeBackend : uint8
	{
		Uninitialized = 0,
		Fallback = 1,
		AVX2 = 2,
		AVX512 = 3
	};

	static std::atomic<uint8> GActiveBackend{ static_cast<uint8>(ERuntimeBackend::Uninitialized) };

	FORCEINLINE ERuntimeBackend GetActiveBackend()
	{
		uint8 Cached = GActiveBackend.load(std::memory_order_relaxed);
		if (LIKELY(Cached != static_cast<uint8>(ERuntimeBackend::Uninitialized)))
		{
			return static_cast<ERuntimeBackend>(Cached);
		}

		const uint32 Features = FPlatformMisc::GetFeatureBits_X86();
	#if defined(PLATFORM_ALWAYS_HAS_AVX_512) && PLATFORM_ALWAYS_HAS_AVX_512
		constexpr uint32 RequiredAvx512 = ECPUFeatureBits_X86::AVX512 | ECPUFeatureBits_X86::FMA;
	#else
		constexpr uint32 RequiredAvx512 = ECPUFeatureBits_X86::AVX512_NOCAVEATS | ECPUFeatureBits_X86::AVX512 | ECPUFeatureBits_X86::FMA;
	#endif
		constexpr uint32 RequiredAvx2 = ECPUFeatureBits_X86::AVX2 | ECPUFeatureBits_X86::FMA;

		ERuntimeBackend Detected = ERuntimeBackend::Fallback;
		if ((Features & RequiredAvx512) == RequiredAvx512)
		{
			Detected = ERuntimeBackend::AVX512;
		}
		else if ((Features & RequiredAvx2) == RequiredAvx2)
		{
			Detected = ERuntimeBackend::AVX2;
		}

		GActiveBackend.store(static_cast<uint8>(Detected), std::memory_order_relaxed);
		return Detected;
	}
#endif // UE_MATHCHAMP_X64_RUNTIME_DISPATCH

#undef UE_MATHCHAMP_DEFINE_BACKEND_KERNELS

	bool IsSupported()
	{
	#if PLATFORM_ENABLE_VECTORINTRINSICS_NEON && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
		return true;
	#elif UE_MATHCHAMP_X64_RUNTIME_DISPATCH
		return GetActiveBackend() >= ERuntimeBackend::AVX2;
	#else
		return false;
	#endif
	}

#if !UE_MATHCHAMP_INLINE
	// ------------------------------------------------------------------------
	// Runtime-Dispatched 4-Wide VectorRegister4Float Operations
	// ------------------------------------------------------------------------

	#if UE_MATHCHAMP_X64_RUNTIME_DISPATCH
		#define UE_MATHCHAMP_DISPATCH_VEC1(FuncName, FallbackExpr) \
			VectorRegister4Float FuncName(VectorRegister4Float X) \
			{ \
				if (LIKELY(GetActiveBackend() >= ERuntimeBackend::AVX2)) \
				{ \
					return AVX2Vec4Backend::FuncName(X); \
				} \
				return FallbackBackend::EvalVec1(X, [](float V) -> float { return FallbackExpr; }); \
			}

		#define UE_MATHCHAMP_DISPATCH_VEC2(FuncName, FallbackExpr) \
			VectorRegister4Float FuncName(VectorRegister4Float A, VectorRegister4Float B) \
			{ \
				if (LIKELY(GetActiveBackend() >= ERuntimeBackend::AVX2)) \
				{ \
					return AVX2Vec4Backend::FuncName(A, B); \
				} \
				return FallbackBackend::EvalVec2(A, B, [](float VA, float VB) -> float { return FallbackExpr; }); \
			}
	#else
		#define UE_MATHCHAMP_DISPATCH_VEC1(FuncName, FallbackExpr) \
			VectorRegister4Float FuncName(VectorRegister4Float X) \
			{ \
				return FallbackBackend::EvalVec1(X, [](float V) -> float { return FallbackExpr; }); \
			}

		#define UE_MATHCHAMP_DISPATCH_VEC2(FuncName, FallbackExpr) \
			VectorRegister4Float FuncName(VectorRegister4Float A, VectorRegister4Float B) \
			{ \
				return FallbackBackend::EvalVec2(A, B, [](float VA, float VB) -> float { return FallbackExpr; }); \
			}
	#endif

	UE_MATHCHAMP_DISPATCH_VEC1(VectorCeil, std::ceil(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorFloor, std::floor(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorRound, std::rint(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorLog, std::log(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorLog10, std::log10(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorLog2, std::log2(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorLog1p, std::log1p(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorExp, std::exp(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorExp2, std::exp2(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorExpm1, std::expm1(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorSin, std::sin(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorCos, std::cos(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorTan, std::tan(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorASin, std::asin(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorACos, std::acos(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorATan, std::atan(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorSinh, std::sinh(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorCosh, std::cosh(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorTanh, std::tanh(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorAsinh, std::asinh(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorAcosh, std::acosh(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorAtanh, std::atanh(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorErf, std::erf(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorErfc, std::erfc(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorErfinv, FallbackBackend::ScalarErfinvFallback(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorLgamma, std::lgamma(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorDigamma, FallbackBackend::ScalarDigammaFallback(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorI0, FallbackBackend::ScalarI0Fallback(V))
	UE_MATHCHAMP_DISPATCH_VEC1(VectorI0e, FallbackBackend::ScalarI0eFallback(V))

	UE_MATHCHAMP_DISPATCH_VEC2(VectorPow, std::pow(VA, VB))
	UE_MATHCHAMP_DISPATCH_VEC2(VectorATan2, std::atan2(VA, VB))
	UE_MATHCHAMP_DISPATCH_VEC2(VectorHypot, std::hypot(VA, VB))
	UE_MATHCHAMP_DISPATCH_VEC2(VectorFmod, std::fmod(VA, VB))
	UE_MATHCHAMP_DISPATCH_VEC2(VectorCopysign, std::copysign(VA, VB))
	UE_MATHCHAMP_DISPATCH_VEC2(VectorNextafter, std::nextafter(VA, VB))
	UE_MATHCHAMP_DISPATCH_VEC2(VectorIgamma, FallbackBackend::ScalarIgammaFallback(VA, VB))
	UE_MATHCHAMP_DISPATCH_VEC2(VectorIgammac, FallbackBackend::ScalarIgammacFallback(VA, VB))

	#undef UE_MATHCHAMP_DISPATCH_VEC1
	#undef UE_MATHCHAMP_DISPATCH_VEC2

	void VectorSinCos(VectorRegister4Float* RESTRICT OutSin, VectorRegister4Float* RESTRICT OutCos, VectorRegister4Float Angles)
	{
	#if UE_MATHCHAMP_X64_RUNTIME_DISPATCH
		if (LIKELY(GetActiveBackend() >= ERuntimeBackend::AVX2))
		{
			AVX2Vec4Backend::VectorSinCos(OutSin, OutCos, Angles);
			return;
		}
	#endif
		*OutSin = VectorSin(Angles);
		*OutCos = VectorCos(Angles);
	}

	VectorRegister4Float VectorMod(VectorRegister4Float X, VectorRegister4Float Y)
	{
		const VectorRegister4Float InvalidDivisorMask = VectorCompareLE(VectorAbs(Y), GlobalVectorConstants::SmallNumber);
		const VectorRegister4Float Result = VectorFmod(X, Y);
		return VectorSelect(InvalidDivisorMask, GlobalVectorConstants::FloatZero, Result);
	}
#endif // !UE_MATHCHAMP_INLINE

	// ------------------------------------------------------------------------
	// Full-Width Batch Dispatchers (AVX-512 -> AVX2 -> ARM64 NEON/SVE -> Fallback)
	// ------------------------------------------------------------------------

	namespace ScalarLoopFallback
	{
		template <typename FnT>
		inline void Unary(float* Out, const float* In, SIZE_T Num, FnT Fn)
		{
			for (SIZE_T i = 0; i < Num; ++i)
			{
				Out[i] = Fn(In[i]);
			}
		}

		template <typename FnT>
		inline void Binary(float* Out, const float* A, const float* B, SIZE_T Num, FnT Fn)
		{
			for (SIZE_T i = 0; i < Num; ++i)
			{
				Out[i] = Fn(A[i], B[i]);
			}
		}
	}

#if PLATFORM_ENABLE_VECTORINTRINSICS_NEON && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
	#define UE_MATHCHAMP_DISPATCH_BATCH_CALL(CallExpr, FallbackBody) \
		NativeArmBackend::CallExpr;
#elif UE_MATHCHAMP_X64_RUNTIME_DISPATCH
	#define UE_MATHCHAMP_DISPATCH_BATCH_CALL(CallExpr, FallbackBody) \
		switch (GetActiveBackend()) \
		{ \
		case ERuntimeBackend::AVX512: AVX512Backend::CallExpr; return; \
		case ERuntimeBackend::AVX2:   AVX2Backend::CallExpr;   return; \
		default: break; \
		} \
		FallbackBody
#else
	#define UE_MATHCHAMP_DISPATCH_BATCH_CALL(CallExpr, FallbackBody) \
		FallbackBody
#endif

	void BatchCeil(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchCeil(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::ceil(X); });) }
	void BatchFloor(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchFloor(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::floor(X); });) }
	void BatchRound(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchRound(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::rint(X); });) }
	void BatchLog(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchLog(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::log(X); });) }
	void BatchLog10(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchLog10(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::log10(X); });) }
	void BatchLog2(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchLog2(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::log2(X); });) }
	void BatchLog1p(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchLog1p(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::log1p(X); });) }
	void BatchExp(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchExp(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::exp(X); });) }
	void BatchExp2(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchExp2(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::exp2(X); });) }
	void BatchExpm1(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchExpm1(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::expm1(X); });) }
	void BatchSin(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchSin(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::sin(X); });) }
	void BatchCos(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchCos(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::cos(X); });) }
	void BatchSinCos(float* OutSin, float* OutCos, const float* In, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchSinCos(OutSin, OutCos, In, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float V = In[i];
				OutSin[i] = std::sin(V);
				OutCos[i] = std::cos(V);
			})
	}
	void BatchTan(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchTan(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::tan(X); });) }
	void BatchAsin(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAsin(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::asin(X); });) }
	void BatchAcos(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAcos(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::acos(X); });) }
	void BatchAsinClamped(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAsinClamped(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return FMath::Asin(X); });) }
	void BatchAcosClamped(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAcosClamped(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return FMath::Acos(X); });) }
	void BatchAtan(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAtan(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::atan(X); });) }
	void BatchSinh(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchSinh(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::sinh(X); });) }
	void BatchCosh(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchCosh(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::cosh(X); });) }
	void BatchTanh(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchTanh(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::tanh(X); });) }
	void BatchAsinh(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAsinh(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::asinh(X); });) }
	void BatchAcosh(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAcosh(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::acosh(X); });) }
	void BatchAtanh(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAtanh(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::atanh(X); });) }
	void BatchErf(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchErf(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::erf(X); });) }
	void BatchErfc(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchErfc(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::erfc(X); });) }
	void BatchErfinv(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchErfinv(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, FallbackBackend::ScalarErfinvFallback);) }
	void BatchLgamma(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchLgamma(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, [](float X) { return std::lgamma(X); });) }
	void BatchDigamma(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchDigamma(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, FallbackBackend::ScalarDigammaFallback);) }
	void BatchI0(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchI0(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, FallbackBackend::ScalarI0Fallback);) }
	void BatchI0e(float* Out, const float* In, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchI0e(Out, In, Num), ScalarLoopFallback::Unary(Out, In, Num, FallbackBackend::ScalarI0eFallback);) }

	void BatchPow(float* Out, const float* Base, const float* Exponent, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchPow(Out, Base, Exponent, Num), ScalarLoopFallback::Binary(Out, Base, Exponent, Num, [](float A, float B) { return std::pow(A, B); });) }
	void BatchPowScalar(float* Out, const float* Base, float Exponent, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchPowScalar(Out, Base, Exponent, Num), ScalarLoopFallback::Unary(Out, Base, Num, [Exponent](float A) { return std::pow(A, Exponent); });) }
	void BatchAtan2(float* Out, const float* Y, const float* X, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAtan2(Out, Y, X, Num), ScalarLoopFallback::Binary(Out, Y, X, Num, [](float YV, float XV) { return std::atan2(YV, XV); });) }
	void BatchHypot(float* Out, const float* X, const float* Y, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchHypot(Out, X, Y, Num), ScalarLoopFallback::Binary(Out, X, Y, Num, [](float A, float B) { return std::hypot(A, B); });) }
	void BatchFmod(float* Out, const float* X, const float* Y, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchFmod(Out, X, Y, Num), ScalarLoopFallback::Binary(Out, X, Y, Num, [](float A, float B) { return std::fmod(A, B); });) }
	void BatchCopysign(float* Out, const float* Magnitude, const float* Sign, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchCopysign(Out, Magnitude, Sign, Num), ScalarLoopFallback::Binary(Out, Magnitude, Sign, Num, [](float A, float B) { return std::copysign(A, B); });) }
	void BatchNextafter(float* Out, const float* From, const float* To, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchNextafter(Out, From, To, Num), ScalarLoopFallback::Binary(Out, From, To, Num, [](float A, float B) { return std::nextafter(A, B); });) }
	void BatchIgamma(float* Out, const float* A, const float* X, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchIgamma(Out, A, X, Num), ScalarLoopFallback::Binary(Out, A, X, Num, FallbackBackend::ScalarIgammaFallback);) }
	void BatchIgammac(float* Out, const float* A, const float* X, SIZE_T Num) { UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchIgammac(Out, A, X, Num), ScalarLoopFallback::Binary(Out, A, X, Num, FallbackBackend::ScalarIgammacFallback);) }

	void BatchLogSafeZero(float* Out, const float* In, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchLogSafeZero(Out, In, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float X = In[i];
				Out[i] = (X > 0.0f) ? std::log(X) : 0.0f;
			})
	}

	void BatchPowSafePositive(float* Out, const float* Base, bool bBaseConstant, const float* Exponent, bool bExpConstant, float Epsilon, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchPowSafePositive(Out, Base, bBaseConstant, Exponent, bExpConstant, Epsilon, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float A = bBaseConstant ? *Base : Base[i];
				const float B = bExpConstant ? *Exponent : Exponent[i];
				Out[i] = (A > Epsilon) ? std::pow(A, B) : 0.0f;
			})
	}

	void BatchModSafeDivisor(float* Out, const float* X, bool bXConstant, const float* Y, bool bYConstant, float SmallNumber, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchModSafeDivisor(Out, X, bXConstant, Y, bYConstant, SmallNumber, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float A = bXConstant ? *X : X[i];
				const float B = bYConstant ? *Y : Y[i];
				Out[i] = (std::abs(B) <= SmallNumber) ? 0.0f : std::fmod(A, B);
			})
	}

	void BatchAtan2Broadcast(float* Out, const float* Y, bool bYConstant, const float* X, bool bXConstant, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAtan2Broadcast(Out, Y, bYConstant, X, bXConstant, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float YV = bYConstant ? *Y : Y[i];
				const float XV = bXConstant ? *X : X[i];
				Out[i] = std::atan2(YV, XV);
			})
	}

	void BatchAffineAtan(float* Out, const float* In, float Bias, float InputScale, float OutputScale, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAffineAtan(Out, In, Bias, InputScale, OutputScale, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				Out[i] = std::atan((In[i] + Bias) * InputScale) * OutputScale;
			})
	}

	void BatchAffineTanh(float* Out, const float* In, float Bias, float InputScale, float OutputScale, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAffineTanh(Out, In, Bias, InputScale, OutputScale, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				Out[i] = std::tanh((In[i] + Bias) * InputScale) * OutputScale;
			})
	}

	void BatchAffineSin(float* Out, const float* In, float Bias, float InputScale, float ClampAbs, float OutputScale, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchAffineSin(Out, In, Bias, InputScale, ClampAbs, OutputScale, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				float Arg = (In[i] + Bias) * InputScale;
				if (ClampAbs > 0.0f)
				{
					Arg = FMath::Clamp(Arg, -ClampAbs, ClampAbs);
				}
				Out[i] = std::sin(Arg) * OutputScale;
			})
	}

	void BatchClampedLog10ScaleInPlace(float* InOut, float MinimumValue, float Scale, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchClampedLog10ScaleInPlace(InOut, MinimumValue, Scale, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				InOut[i] = std::log10(FMath::Max(InOut[i], MinimumValue)) * Scale;
			})
	}

	void BatchSigmoid(float* Out, const float* In, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchSigmoid(Out, In, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				Out[i] = 1.0f / (1.0f + std::exp(-In[i]));
			})
	}

	void BatchElu(float* Out, const float* In, float Alpha, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchElu(Out, In, Alpha, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float X = In[i];
				Out[i] = (X >= 0.0f) ? X : (Alpha * std::expm1(X));
			})
	}

	void BatchSelu(float* Out, const float* In, float Alpha, float Gamma, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchSelu(Out, In, Alpha, Gamma, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float X = In[i];
				Out[i] = (X > 0.0f) ? (Gamma * X) : (Gamma * Alpha * std::expm1(X));
			})
	}

	void BatchGelu(float* Out, const float* In, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchGelu(Out, In, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float X = In[i];
				Out[i] = 0.5f * X * (1.0f + std::erf(X * 0.7071067811865475244f));
			})
	}

	void BatchQuickGelu(float* Out, const float* In, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchQuickGelu(Out, In, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float X = In[i];
				Out[i] = X / (1.0f + std::exp(-1.702f * X));
			})
	}

	void BatchSoftplus(float* Out, const float* In, SIZE_T Num)
	{
		UE_MATHCHAMP_DISPATCH_BATCH_CALL(BatchSoftplus(Out, In, Num),
			for (SIZE_T i = 0; i < Num; ++i)
			{
				const float X = In[i];
				Out[i] = FMath::Max(X, 0.0f) + std::log1p(std::exp(-std::abs(X)));
			})
	}

#undef UE_MATHCHAMP_DISPATCH_BATCH_CALL
}
