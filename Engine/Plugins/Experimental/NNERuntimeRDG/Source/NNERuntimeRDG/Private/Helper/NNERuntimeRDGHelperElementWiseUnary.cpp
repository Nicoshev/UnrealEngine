// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.

#include "NNERuntimeRDGHelperElementWiseUnary.h"

#include "Math/UnrealMathChamp.h"
#include "Math/UnrealMathUtility.h"
#include "NNERuntimeRDGTensor.h"
#include "NNETypes.h"

namespace UE::NNERuntimeRDG::Private::CPUHelper::ElementWiseUnary
{
	using EElementWiseUnaryOperatorType = UE::NNEHlslShaders::Internal::EElementWiseUnaryOperatorType;

	template<EElementWiseUnaryOperatorType OpType> float Apply(float X, float Alpha, float Beta, float Gamma);
	
	template<> float Apply<EElementWiseUnaryOperatorType::Abs>(float X, float Alpha, float Beta, float Gamma) { return FMath::Abs(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Acos>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarAcos(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Acosh>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarAcosh(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Asin>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarAsin(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Asinh>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarAsinh(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Atan>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarAtan(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Atanh>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarAtanh(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Ceil>(float X, float Alpha, float Beta, float Gamma) { return FMath::CeilToFloat(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Clip>(float X, float Alpha, float Beta, float Gamma) { return FMath::Clamp(X, Alpha, Beta); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Cos>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarCos(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Cosh>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarCosh(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Elu>(float X, float Alpha, float Beta, float Gamma) {
		//https://github.com/onnx/onnx/blob/main/docs/Operators.md#elu
		return (X >= 0.0f) ? X : (Alpha * UE::MathChamp::ScalarExpm1(X));
	}
	
	template<> float Apply<EElementWiseUnaryOperatorType::Exp>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarExp(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Floor>(float X, float Alpha, float Beta, float Gamma) { return FMath::Floor(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::IsInf>(float X, float Alpha, float Beta, float Gamma) { return !FMath::IsFinite(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::IsNan>(float X, float Alpha, float Beta, float Gamma) { return FMath::IsNaN(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::HardSigmoid>(float X, float Alpha, float Beta, float Gamma) {
		//https://github.com/onnx/onnx/blob/main/docs/Operators.md#hardSigmoid
		return FMath::Max(0.0f, FMath::Min(1.0f, Alpha * X + Beta));
	}

	template<> float Apply<EElementWiseUnaryOperatorType::HardSwish>(float X, float Alpha, float Beta, float Gamma) {
		//https://github.com/onnx/onnx/blob/main/docs/Operators.md#hardSwish
		return Apply<EElementWiseUnaryOperatorType::HardSigmoid>(X, 1.0f / 6.0f, 0.5f, Gamma);
	}

	template<> float Apply<EElementWiseUnaryOperatorType::LeakyRelu>(float X, float Alpha, float Beta, float Gamma) { return (X >= 0.0f) ? X : Alpha * X; }

	template<> float Apply<EElementWiseUnaryOperatorType::Log>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarLog(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Neg>(float X, float Alpha, float Beta, float Gamma) { return -X; }

	template<> float Apply<EElementWiseUnaryOperatorType::Reciprocal>(float X, float Alpha, float Beta, float Gamma) { return 1.0f/X; }

	template<> float Apply<EElementWiseUnaryOperatorType::Relu>(float X, float Alpha, float Beta, float Gamma) { return FMath::Max(X, 0.0f); }

	template<> float Apply<EElementWiseUnaryOperatorType::Round>(float X, float Alpha, float Beta, float Gamma) { return FMath::RoundToFloat(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Selu>(float X, float Alpha, float Beta, float Gamma) {
		//https://github.com/onnx/onnx/blob/main/docs/Operators.md#Selu
		return (X > 0.0f) ? (Gamma * X) : (Gamma * Alpha * UE::MathChamp::ScalarExpm1(X));
	}
	
	template<> float Apply<EElementWiseUnaryOperatorType::Sigmoid>(float X, float Alpha, float Beta, float Gamma) { return 1.0f / (1.0f + UE::MathChamp::ScalarExp(-X)); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Sign>(float X, float Alpha, float Beta, float Gamma) { return FMath::Sign(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Sin>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarSin(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Sinh>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarSinh(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Softplus>(float X, float Alpha, float Beta, float Gamma) { return FMath::Max(X, 0.0f) + UE::MathChamp::ScalarLog1p(UE::MathChamp::ScalarExp(-FMath::Abs(X))); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Softsign>(float X, float Alpha, float Beta, float Gamma) { return X / (1.0f + FMath::Abs(X)); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Sqrt>(float X, float Alpha, float Beta, float Gamma) { return FMath::Sqrt(X); }
	
	template<> float Apply<EElementWiseUnaryOperatorType::Tan>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarTan(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Tanh>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarTanh(X); }

	template<> float Apply<EElementWiseUnaryOperatorType::Erf>(float X, float Alpha, float Beta, float Gamma) { return UE::MathChamp::ScalarErf(X); }

	template<EElementWiseUnaryOperatorType OpType>
	void ApplyFloatBatch(float* Out, const float* In, SIZE_T Num, float Alpha, float Beta, float Gamma)
	{
		if constexpr (OpType == EElementWiseUnaryOperatorType::Acos) { UE::MathChamp::BatchAcos(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Acosh) { UE::MathChamp::BatchAcosh(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Asin) { UE::MathChamp::BatchAsin(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Asinh) { UE::MathChamp::BatchAsinh(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Atan) { UE::MathChamp::BatchAtan(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Atanh) { UE::MathChamp::BatchAtanh(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Ceil) { UE::MathChamp::BatchCeil(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Cos) { UE::MathChamp::BatchCos(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Cosh) { UE::MathChamp::BatchCosh(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Elu) { UE::MathChamp::BatchElu(Out, In, Alpha, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Erf) { UE::MathChamp::BatchErf(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Exp) { UE::MathChamp::BatchExp(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Floor) { UE::MathChamp::BatchFloor(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Log) { UE::MathChamp::BatchLog(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Round) { UE::MathChamp::BatchRound(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Selu) { UE::MathChamp::BatchSelu(Out, In, Alpha, Gamma, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Sigmoid) { UE::MathChamp::BatchSigmoid(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Sin) { UE::MathChamp::BatchSin(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Sinh) { UE::MathChamp::BatchSinh(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Softplus) { UE::MathChamp::BatchSoftplus(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Tan) { UE::MathChamp::BatchTan(Out, In, Num); }
		else if constexpr (OpType == EElementWiseUnaryOperatorType::Tanh) { UE::MathChamp::BatchTanh(Out, In, Num); }
		else
		{
			for (SIZE_T i = 0; i < Num; ++i)
			{
				Out[i] = Apply<OpType>(In[i], Alpha, Beta, Gamma);
			}
		}
	}

	template<EElementWiseUnaryOperatorType OpType> void Apply(const FTensor& Tensor, float Alpha, float Beta, float Gamma, FTensor& OutputTensor)
	{
		//Heuristic to avoid unexpected performance hit. This helper being intended for shape related arithmetic only.
		static constexpr int32 MaxItemInInputTensors = NNE::FTensorShape::MaxRank * 2;

		if (Tensor.HasPreparedData() && (Tensor.GetVolume() <= MaxItemInInputTensors))
		{
			switch (Tensor.GetDataType())
			{
				case ENNETensorDataType::Float:
				{
					TConstArrayView<float> TensorData = Tensor.GetPreparedData<float>();
					TArray<float> OutputData;
					OutputData.SetNumUninitialized(TensorData.Num());
					ApplyFloatBatch<OpType>(OutputData.GetData(), TensorData.GetData(), static_cast<SIZE_T>(TensorData.Num()), Alpha, Beta, Gamma);
					OutputTensor.SetPreparedData<float>(OutputData);
				} break;
				case ENNETensorDataType::Half:
				{
					TConstArrayView<FFloat16> TensorData = Tensor.GetPreparedData<FFloat16>();
					TArray<FFloat16> OutputData;
					OutputData.Reserve(TensorData.Num());
					for (FFloat16 elem : TensorData)
					{
						OutputData.Add(Apply<OpType>(elem, Alpha, Beta, Gamma));
					}
					OutputTensor.SetPreparedData<FFloat16>(OutputData);
				} break;
				default:
					break;
			}
		}
	}

	void Apply(EElementWiseUnaryOperatorType OpType, const FTensor& Tensor, float Alpha, float Beta, float Gamma, FTensor& OutputTensor)
	{
		switch (OpType)
		{
		case EElementWiseUnaryOperatorType::Abs:
			Apply<EElementWiseUnaryOperatorType::Abs>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Acos:
			Apply<EElementWiseUnaryOperatorType::Acos>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Acosh:
			Apply<EElementWiseUnaryOperatorType::Acosh>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Asin:
			Apply<EElementWiseUnaryOperatorType::Asin>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Asinh:
			Apply<EElementWiseUnaryOperatorType::Asinh>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Atan:
			Apply<EElementWiseUnaryOperatorType::Atan>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Atanh:
			Apply<EElementWiseUnaryOperatorType::Atanh>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Ceil:
			Apply<EElementWiseUnaryOperatorType::Ceil>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Clip:
			Apply<EElementWiseUnaryOperatorType::Clip>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Cos:
			Apply<EElementWiseUnaryOperatorType::Cos>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Cosh:
			Apply<EElementWiseUnaryOperatorType::Cosh>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Elu:
			Apply<EElementWiseUnaryOperatorType::Elu>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Erf:
			Apply<EElementWiseUnaryOperatorType::Erf>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Exp:
			Apply<EElementWiseUnaryOperatorType::Exp>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Floor:
			Apply<EElementWiseUnaryOperatorType::Floor>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::IsInf:
			Apply<EElementWiseUnaryOperatorType::IsInf>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::IsNan:
			Apply<EElementWiseUnaryOperatorType::IsNan>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::HardSigmoid:
			Apply<EElementWiseUnaryOperatorType::HardSigmoid>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::HardSwish:
			Apply<EElementWiseUnaryOperatorType::HardSwish>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::LeakyRelu:
			Apply<EElementWiseUnaryOperatorType::LeakyRelu>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Log:
			Apply<EElementWiseUnaryOperatorType::Log>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Neg:
			Apply<EElementWiseUnaryOperatorType::Neg>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Reciprocal:
			Apply<EElementWiseUnaryOperatorType::Reciprocal>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Relu:
			Apply<EElementWiseUnaryOperatorType::Relu>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Round:
			Apply<EElementWiseUnaryOperatorType::Round>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Selu:
			Apply<EElementWiseUnaryOperatorType::Selu>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Sigmoid:
			Apply<EElementWiseUnaryOperatorType::Sigmoid>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Sign:
			Apply<EElementWiseUnaryOperatorType::Sign>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Sin:
			Apply<EElementWiseUnaryOperatorType::Sin>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Sinh:
			Apply<EElementWiseUnaryOperatorType::Sinh>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Softplus:
			Apply<EElementWiseUnaryOperatorType::Softplus>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Softsign:
			Apply<EElementWiseUnaryOperatorType::Softsign>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Sqrt:
			Apply<EElementWiseUnaryOperatorType::Sqrt>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Tan:
			Apply<EElementWiseUnaryOperatorType::Tan>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		case EElementWiseUnaryOperatorType::Tanh:
			Apply<EElementWiseUnaryOperatorType::Tanh>(Tensor, Alpha, Beta, Gamma, OutputTensor);
			break;
		default:
			break;
		}
	}
	
} // UE::NNERuntimeRDG::Private::CPUHelper::ElementWiseUnary
