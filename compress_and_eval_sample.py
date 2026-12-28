# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import numpy as np
import openvino as ov
from openvino import opset13 as opset

import nncf
from nncf.parameters import CompressWeightsMode
from nncf.quantization.algorithms.weight_compression.weight_lowering import WeightCompressionConfig
from nncf.quantization.algorithms.weight_compression.weight_lowering import integer_quantize_dequantize_weight
from nncf.tensor import Tensor


def get_ov_model(weights_data: np.ndarray) -> ov.Model:
    input_node = opset.parameter(weights_data.shape, dtype=np.float32, name="input")
    w = opset.constant(weights_data)
    out_node = opset.matmul(input_node, w, transpose_a=False, transpose_b=True)

    result = opset.result(out_node, name="Result")
    result.get_output_tensor(0).set_names({"Result"})
    return ov.Model([result], [input_node])


def get_compressed_decompressed_ov_weights(
    weights_data: np.ndarray, compression_config: WeightCompressionConfig, output_dir: str = "double_compressed_model"
) -> np.ndarray:
    model = get_ov_model(weights_data)
    model = nncf.compress_weights(
        model,
        mode=compression_config.mode,
        group_size=compression_config.group_size,
        all_layers=True if compression_config.num_bits < 8 else None,
    )

    ov.save_model(
        model,
        f"{output_dir}/openvino_model_{compression_config.mode}_{compression_config.group_size}.xml",
        compress_to_fp16=False,
    )

    compiled_model = ov.compile_model(model, "CPU")
    input_data = np.eye(weights_data.shape[0], dtype=np.float32)
    out = compiled_model(input_data)
    return np.transpose(out[0])


def run_compression_and_estimate_error():
    np.random.seed(42)
    weights_np = np.random.randn(512, 512).astype(np.float32)
    weights = Tensor(weights_np)

    threshold = 0.001
    print(f"  Weights below {threshold}: {np.sum(np.abs(weights_np) < threshold)}")

    output_dir = "double_compressed_model"

    configs = [
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=256),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_ASYM, group_size=256),
    ]

    eps = 1e-8
    for config in configs:
        quantized_dequantized, compressed_weight = integer_quantize_dequantize_weight(
            weights, config, reduction_axes=1, return_compressed_weight=True
        )
        y_pred = quantized_dequantized.reshape(weights.shape).data
        mre = np.mean(np.abs((weights_np - y_pred) / (weights_np + eps)))
        rmse = np.sqrt(np.mean((weights_np - y_pred) ** 2))

        ov_out = get_compressed_decompressed_ov_weights(weights_np, config, output_dir)
        ov_mre = np.mean(np.abs((weights_np - ov_out) / (weights_np + eps)))

        if config.mode == CompressWeightsMode.INT4_ASYM:
            # compressed_weights = weight / scale
            # if zero_point is not None:
            #   compressed_weights += zero_point.astype(weight.dtype)
            # the inversion formula is x = (q - zp) \cdot \delta, thus the min number that can be represented is
            # -zp * \delta and the max is (2^{bits} - 1 - zp) * \delta
            #
            zp = compressed_weight.zero_point.data.squeeze(-1)
            scale = compressed_weight.scale.data.squeeze(-1)
            min_repr = -(zp * scale)
            max_repr = (2**config.num_bits - 1 - zp) * scale

            print("Min representable mean:", min_repr.mean())
            print("Max representable mean:", max_repr.mean())

            # TODO(_): look for which elements the highest relative error occurs.
            # As AI hypothesizes the error is accumulated for the elements with
            # absolute value being close to zero as the zero cannot be
            # precisely represented with double quantization

        print(f"Config: {config.mode} (group_size={config.group_size})")
        print(f"  Direct MRE: {mre:.6f}")
        print(f"  Direct RMSE: {rmse:.6f}")
        print(f"  OV     MRE: {ov_mre:.6f}")
        print("-" * 50)


if __name__ == "__main__":
    run_compression_and_estimate_error()
