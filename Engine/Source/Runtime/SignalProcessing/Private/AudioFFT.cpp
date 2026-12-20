// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.

#include "DSP/AudioFFT.h"

#include "DSP/BufferVectorOperations.h"
#include "DSP/FloatArrayMath.h"
#include "HAL/IConsoleManager.h"
#include "Math/UnrealMathChamp.h"

#define IFFT_PRESERVE_COMPLEX_COMPONENT 0

static int32 FFTMethodCVar = 0;
TAutoConsoleVariable<int32> CVarFFTMethod(
	TEXT("au.dsp.FFTMethod"),
	FFTMethodCVar,
	TEXT("Determines whether we use an iterative FFT method or the DFT.\n")
	TEXT("0: Use Iterative FFT, 1:: Use DFT"),
	ECVF_Default);

namespace Audio
{
	namespace WindowPrivate
	{
		inline void BroadcastMonoFramesToChannels(float* WindowBuffer, int32 NumFrames, int32 NumChannels)
		{
			if (NumChannels > 1)
			{
				// Expand backwards from the end so WindowBuffer[0..NumFrames-1] can serve as in-place scratch.
				for (int32 FrameIndex = NumFrames - 1; FrameIndex >= 0; --FrameIndex)
				{
					const float Value = WindowBuffer[FrameIndex];
					for (int32 ChannelIndex = 0; ChannelIndex < NumChannels; ++ChannelIndex)
					{
						WindowBuffer[FrameIndex * NumChannels + ChannelIndex] = Value;
					}
				}
			}
		}
	}

	void GenerateRectangularWindow(float* WindowBuffer, int32 NumFrames, int32 NumChannels)
	{
		int32 NumSamples = NumFrames * NumChannels;
		check(NumSamples >= 0);
		for (int32 i = 0; i < NumSamples; i++)
		{
			WindowBuffer[i] = 1.f;
		}
	}

	void GenerateHammingWindow(float* WindowBuffer, int32 NumFrames, int32 NumChannels, bool bIsPeriodic)
	{
		if (NumFrames <= 0 || NumChannels <= 0)
		{
			return;
		}
		const int32 N = bIsPeriodic ? NumFrames : NumFrames - 1;
		if (N <= 0)
		{
			GenerateRectangularWindow(WindowBuffer, NumFrames, NumChannels);
			return;
		}
		const float PhaseDelta = (2.0f * PI) / static_cast<float>(N);
		for (int32 FrameIndex = 0; FrameIndex < NumFrames; ++FrameIndex)
		{
			WindowBuffer[FrameIndex] = static_cast<float>(FrameIndex) * PhaseDelta;
		}
		UE::MathChamp::BatchCos(WindowBuffer, WindowBuffer, static_cast<SIZE_T>(NumFrames));
		for (int32 FrameIndex = 0; FrameIndex < NumFrames; ++FrameIndex)
		{
			WindowBuffer[FrameIndex] = 0.54f - (0.46f * WindowBuffer[FrameIndex]);
		}
		WindowPrivate::BroadcastMonoFramesToChannels(WindowBuffer, NumFrames, NumChannels);
	}

	void GenerateHannWindow(float* WindowBuffer, int32 NumFrames, int32 NumChannels, bool bIsPeriodic)
	{
		if (NumFrames <= 0 || NumChannels <= 0)
		{
			return;
		}
		const int32 N = bIsPeriodic ? NumFrames : NumFrames - 1;
		if (N <= 0)
		{
			GenerateRectangularWindow(WindowBuffer, NumFrames, NumChannels);
			return;
		}
		const float PhaseDelta = (2.0f * PI) / static_cast<float>(N);
		for (int32 FrameIndex = 0; FrameIndex < NumFrames; ++FrameIndex)
		{
			WindowBuffer[FrameIndex] = static_cast<float>(FrameIndex) * PhaseDelta;
		}
		UE::MathChamp::BatchCos(WindowBuffer, WindowBuffer, static_cast<SIZE_T>(NumFrames));
		for (int32 FrameIndex = 0; FrameIndex < NumFrames; ++FrameIndex)
		{
			WindowBuffer[FrameIndex] = 0.5f * (1.0f - WindowBuffer[FrameIndex]);
		}
		WindowPrivate::BroadcastMonoFramesToChannels(WindowBuffer, NumFrames, NumChannels);
	}

	void GenerateBlackmanWindow(float* WindowBuffer, int32 NumFrames, int32 NumChannels, bool bIsPeriodic)
	{
		if (NumFrames <= 0 || NumChannels <= 0)
		{
			return;
		}
		const int32 N = bIsPeriodic ? NumFrames : NumFrames - 1;
		if (N <= 1)
		{
			GenerateRectangularWindow(WindowBuffer, NumFrames, NumChannels);
			return;
		}
		const int32 Midpoint = (N % 2) ? (N + 1) / 2 : N / 2;
		const int32 HalfCount = FMath::Min(Midpoint + 1, NumFrames);
		const float PhaseDelta = (2.0f * PI) / static_cast<float>(N - 1);

		for (int32 FrameIndex = 0; FrameIndex < HalfCount; ++FrameIndex)
		{
			WindowBuffer[FrameIndex] = static_cast<float>(FrameIndex) * PhaseDelta;
		}
		// cos(2*Phase) = 2*cos^2(Phase) - 1, so a single BatchCos evaluation yields both harmonics!
		UE::MathChamp::BatchCos(WindowBuffer, WindowBuffer, static_cast<SIZE_T>(HalfCount));
		for (int32 FrameIndex = 0; FrameIndex < HalfCount; ++FrameIndex)
		{
			const float CosP = WindowBuffer[FrameIndex];
			const float Cos2P = 2.0f * CosP * CosP - 1.0f;
			WindowBuffer[FrameIndex] = 0.42f - 0.5f * CosP + 0.08f * Cos2P;
		}
		for (int32 FrameIndex = Midpoint + 1; FrameIndex < NumFrames; ++FrameIndex)
		{
			WindowBuffer[FrameIndex] = WindowBuffer[Midpoint - (FrameIndex - Midpoint)];
		}
		WindowPrivate::BroadcastMonoFramesToChannels(WindowBuffer, NumFrames, NumChannels);
	}

	void GenerateKaiserWindow(float* WindowBuffer, int32 NumFrames, int32 NumChannels, float Beta, bool bIsPeriodic)
	{
		if (NumFrames <= 0 || NumChannels <= 0)
		{
			return;
		}
		const int32 N = bIsPeriodic ? NumFrames : NumFrames - 1;
		if (N <= 0 || Beta == 0.0f)
		{
			GenerateRectangularWindow(WindowBuffer, NumFrames, NumChannels);
			return;
		}
		const float InvHalfN = 2.0f / static_cast<float>(N);
		for (int32 FrameIndex = 0; FrameIndex < NumFrames; ++FrameIndex)
		{
			const float Norm = static_cast<float>(FrameIndex) * InvHalfN - 1.0f;
			WindowBuffer[FrameIndex] = Beta * FMath::Sqrt(FMath::Max(0.0f, 1.0f - Norm * Norm));
		}
		UE::MathChamp::BatchI0(WindowBuffer, WindowBuffer, static_cast<SIZE_T>(NumFrames));
		const float InvDenom = 1.0f / UE::MathChamp::ScalarI0(Beta);
		for (int32 FrameIndex = 0; FrameIndex < NumFrames; ++FrameIndex)
		{
			WindowBuffer[FrameIndex] *= InvDenom;
		}
		WindowPrivate::BroadcastMonoFramesToChannels(WindowBuffer, NumFrames, NumChannels);
	}

	void GenerateWindow(float* InOutWindowBuffer, EWindowType InType, int32 InNumFrames, int32 InNumChannels, bool bIsPeriodic)
	{
		switch (InType)
		{
		case EWindowType::None:
			GenerateRectangularWindow(InOutWindowBuffer, InNumFrames, InNumChannels);	
			break;

		case EWindowType::Hamming:
			GenerateHammingWindow(InOutWindowBuffer, InNumFrames, InNumChannels, bIsPeriodic);	
			break;

		case EWindowType::Hann:
			GenerateHannWindow(InOutWindowBuffer, InNumFrames, InNumChannels, bIsPeriodic);	
			break;

		case EWindowType::Blackman:
			GenerateBlackmanWindow(InOutWindowBuffer, InNumFrames, InNumChannels, bIsPeriodic);	
			break;

		default:
			{
				checkNoEntry();
				GenerateRectangularWindow(InOutWindowBuffer, InNumFrames, InNumChannels);	
			}
		}
	}

	uint32 GetCOLAHopSizeForWindow(EWindowType InType, uint32 WindowLength)
	{
		switch (InType)
		{
		case EWindowType::Hann:
		case EWindowType::Hamming:
			return FMath::FloorToInt((0.5f) * WindowLength);
		case EWindowType::Blackman:
			// Optimal overlap for any Blackman window is derived in this paper:
			// http://edoc.mpg.de/395068
			return FMath::FloorToInt((0.339f) * WindowLength);
		case EWindowType::None:
		default:
			return WindowLength;
		}
	}

	FWindow::FWindow(EWindowType InType, int32 InNumFrames, int32 InNumChannels, bool bIsPeriodic)
		: WindowType(InType)
		, NumSamples(InNumFrames * InNumChannels)
	{
		checkf(NumSamples % 4 == 0, TEXT("For performance reasons, this window's length should be a multiple of 4."));
		Generate(InNumFrames, InNumChannels, bIsPeriodic);
	}

	// Apply this window to InBuffer, which is expected to be an interleaved buffer with the same amount of frames
	// and channels this window was constructed with.
	void FWindow::ApplyToBuffer(float* InBuffer)
	{
		if (WindowType == EWindowType::None)
		{
			return;
		}

		TArrayView<const float> WindowBufferView(WindowBuffer.GetData(), NumSamples);
		TArrayView<float> InBufferView(InBuffer, NumSamples);
		ArrayMultiplyInPlace(WindowBufferView, InBufferView);
	}

	EWindowType FWindow::GetWindowType() const
	{
		return WindowType;
	}


	// Generate the window. Called on constructor.
	void FWindow::Generate(int32 NumFrames, int32 NumChannels, bool bIsPeriodic)
	{
		if (WindowType == EWindowType::None)
		{
			return;
		}

		WindowBuffer.Reset();
		WindowBuffer.AddZeroed(NumSamples);

		switch (WindowType)
		{
			case EWindowType::Hann:
			{
				GenerateHannWindow(WindowBuffer.GetData(), NumFrames, NumChannels, bIsPeriodic);
				break;
			}
			case EWindowType::Hamming:
			{
				GenerateHammingWindow(WindowBuffer.GetData(), NumFrames, NumChannels, bIsPeriodic);
				break;
			}
			case EWindowType::Blackman:
			{
				GenerateBlackmanWindow(WindowBuffer.GetData(), NumFrames, NumChannels, bIsPeriodic);
				break;
			}
			default:
			{
				checkf(false, TEXT("Unknown window type!"));
				break;
			}
		}
	}


	namespace FFTIntrinsics
	{
		float GetScalingExponent(EFFTScaling InScaling)
		{
			switch (InScaling)
			{
				case EFFTScaling::None:
					return 0.f;

				case EFFTScaling::MultipliedByFFTSize:
					return 1.f;

				case EFFTScaling::MultipliedBySqrtFFTSize:
					return 0.5f;

				case EFFTScaling::DividedByFFTSize:
					return -1.f;

				case EFFTScaling::DividedBySqrtFFTSize:
					return -0.5f;

				default:
				{
					checkNoEntry();
					return 0;
				}
			}
		}
	} // namespace FFTIntrinsic

	int32 CeilLog2(int32 InNum)
	{
		static constexpr int32 MaxValue = 0x40000000;
		static constexpr int32 One = 1;

		int32 Result = 0;
		int32 Value = 1;

		while ((Value < InNum) && (Value < MaxValue))
		{
			Result++;
			Value = One << Result;
		}

		return Result;
	}


	float GetPowerSpectrumScaling(int32 FFTSize, EFFTScaling InCurrentScaling, EFFTScaling InTargetScaling)
	{
		if (!ensureMsgf(FFTSize > 0, TEXT("Invalid FFTSize %d"), FFTSize))
		{
			return 1.f;
		}

		const float ScalingExponentDiff = FFTIntrinsics::GetScalingExponent(InTargetScaling) - FFTIntrinsics::GetScalingExponent(InCurrentScaling);
		return FMath::Pow(static_cast<float>(FFTSize), ScalingExponentDiff * 2.f);
	}

	void ScalePowerSpectrumInPlace(int32 FFTSize, EFFTScaling InCurrentScaling, EFFTScaling InTargetScaling, TArrayView<float> InPowerSpectrum)
	{
		if (InCurrentScaling != InTargetScaling)
		{
			const float Scaling = GetPowerSpectrumScaling(FFTSize, InCurrentScaling, InTargetScaling);
			ArrayMultiplyByConstantInPlace(InPowerSpectrum, Scaling);
		}
	}


}
