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

import os

import numpy as np
import openvino as ov
from openvino import opset13 as opset

import nncf
from nncf.parameters import CompressWeightsMode
from nncf.quantization.algorithms.weight_compression.weight_lowering import WeightCompressionConfig
from nncf.quantization.algorithms.weight_compression.weight_lowering import float_quantize_dequantize_weight
from nncf.quantization.algorithms.weight_compression.weight_lowering import integer_quantize_dequantize_weight
from nncf.tensor import Tensor


def get_ov_model(weights_data):
    input_node = opset.parameter(weights_data.shape, dtype=np.float32, name="input")
    w = opset.constant(weights_data)

    out_node = opset.matmul(input_node, w, transpose_a=False, transpose_b=True)

    result = opset.result(out_node, name="Result")
    result.get_output_tensor(0).set_names(set(["Result"]))
    model = ov.Model([result], [input_node])

    return model


def get_compressed_decompressed_ov_weights(weights_data, compression_config):
    model = get_ov_model(weights_data)
    os.makedirs("double_compressed_model", exist_ok=True)
    if not os.path.exists("double_compressed_model/openvino_model_fp32.xml"):
        ov.save_model(model, "double_compressed_model/openvino_model_fp32.xml", compress_to_fp16=False)
    # Apply compression based on the mode
    model = nncf.compress_weights(
        model,
        mode=compression_config.mode,
        group_size=compression_config.group_size,
        all_layers=True if compression_config.num_bits < 8 else None,
    )

    ov.save_model(
        model,
        f"double_compressed_model/openvino_model_{compression_config.mode}_{compression_config.group_size}.xml",
        compress_to_fp16=False,
    )

    model = ov.compile_model(model, "CPU")

    input_data = np.eye(weights_data.shape[0], dtype=np.float32)

    out = model(input_data)
    return np.transpose(out[0])


def run_compression_and_estimate_error(run_ov_sample=False):
    weights = np.random.randn(512, 512).astype(np.float32)

    weights = Tensor(weights)
    configs = [
        WeightCompressionConfig(mode=CompressWeightsMode.INT2_SYM, group_size=64),
        WeightCompressionConfig(mode=CompressWeightsMode.INT3_SYM, group_size=64),
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_SYM, group_size=64),
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=64),
        WeightCompressionConfig(mode=CompressWeightsMode.NF4, group_size=64),
        WeightCompressionConfig(mode=CompressWeightsMode.INT8_SYM, group_size=-1),
        WeightCompressionConfig(mode=CompressWeightsMode.INT8_ASYM, group_size=-1),
    ]

    for config in configs:
        if config.is_integer:
            quantized_dequantized, _ = integer_quantize_dequantize_weight(
                weights, config, reduction_axes=1, return_compressed_weight=True
            )
        else:
            quantized_dequantized, _ = float_quantize_dequantize_weight(
                weights, config, reduction_axes=1, return_compressed_weight=True
            )

        quantized_dequantized = quantized_dequantized.reshape(weights.shape)

        eps = 1e-8
        y_true = weights.data
        y_pred = quantized_dequantized.data
        mre = np.mean(np.abs((y_true - y_pred) / (y_true + eps)))

        print(f"\tConfig: {config.mode}, Mean Relative Error:\n", mre)
        if run_ov_sample:
            ov_out = get_compressed_decompressed_ov_weights(weights.data, config)
            ov_mre = np.mean(np.abs((weights.data - ov_out) / (weights.data + 1e-8)))
            print(f"\tConfig: {config.mode}, OV Mean Relative Error:\n", ov_mre)
        print("\t" + "-" * 50)


if __name__ == "__main__":
    for i in range(2):
        print(f"===Iteration {i} run.===")
        run_compression_and_estimate_error(i == 0)
