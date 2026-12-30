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


import matplotlib.pyplot as plt
import numpy as np
import openvino as ov
import pandas as pd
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


def run_compression_and_estimate_error(weights_np, mu=0):
    weights = Tensor(weights_np)

    threshold = 0.001
    print(f"Abs Weights below {threshold}: {np.sum(np.abs(weights_np) < threshold)}")

    output_dir = "double_compressed_model"

    configs = [
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.INT4_ASYM, group_size=256),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_SYM, group_size=128),
        WeightCompressionConfig(mode=CompressWeightsMode.DC_INT4_ASYM, group_size=256),
    ]

    eps = 1e-8
    mode_list = []
    mre_dir_list = []
    rmse_dir_ist = []
    mre_ov_list = []

    dc_asym_error = []
    dc_asym_params = {}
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

            zp = compressed_weight.zero_point.data.squeeze(-1)
            scale = compressed_weight.scale.data.squeeze(-1)
            min_repr = -(zp * scale)
            max_repr = (2**config.num_bits - 1 - zp) * scale

            print("Min representable mean:", min_repr.mean())
            print("Max representable mean:", max_repr.mean())

            # decompressed_weight = tensor.astype(TensorDataType.int32) - zero_point
            # zero can be represented exactly as zero_point in Z. Thus
            # for the values close to zero MRE is approximately 1
            # scale * subscale * tensor - min_scale * submin
            # so since scale and min_scale are fp16 the left summand cannot match the right one exactly
        elif config.mode == CompressWeightsMode.DC_INT4_ASYM:
            dc_asym_error = np.abs((weights_np - y_pred) / (weights_np + eps))
            dc_asym_params["scale"] = np.array((compressed_weight.scale * compressed_weight.subscale).data)
            dc_asym_params["zero_point"] = np.array(
                (compressed_weight.submin * compressed_weight.min_scale / dc_asym_params["scale"]).data
            )
            dc_asym_params["sub"] = np.array((compressed_weight.submin * compressed_weight.min_scale).data)

        mode_list.append(f"{config.mode} (group_size={config.group_size})")
        mre_dir_list.append(f"{mre:.6f}")
        rmse_dir_ist.append(f"{rmse:.6f}")
        mre_ov_list.append(f"{ov_mre:.6f}")
    df = pd.DataFrame(
        {"Config": mode_list, "MRE direct": mre_dir_list, "RMSE direct": rmse_dir_ist, "MRE OV": mre_ov_list}
    )
    print(df.to_markdown(index=False))
    return weights_np, dc_asym_error, dc_asym_params


if __name__ == "__main__":
    np.random.seed(42)
    mu = 3
    weights_normal_center = np.random.normal(loc=0, size=(512, 512)).astype(np.float32)
    weights_normal_offset = weights_normal_center + mu
    # sliced groups get the exact same arrays
    weights_linspace_center = np.tile(np.linspace(-3, 3, 32, dtype=np.float32), 8).reshape(1, 256).repeat(256, axis=0)
    # for the offset of 3 (min = 0, so the zero clipping does not affect the submin)
    # the scale difference is zero which shows the translation invariance
    weights_linspace_offset = weights_linspace_center + 3

    weights_center, dc_asym_error_center, dc_asym_params_center = run_compression_and_estimate_error(
        weights_normal_center
    )
    weights_offset, dc_asym_error_offset, dc_asym_params_offset = run_compression_and_estimate_error(
        weights_normal_offset, mu=mu
    )

    for weights, error, params, mean, lim in [
        (weights_center, dc_asym_error_center, dc_asym_params_center, 0, 0.01),
        (weights_offset, dc_asym_error_offset, dc_asym_params_offset, mu, 1),
    ]:
        plt.scatter(
            weights.flatten(),
            error.flatten(),
            s=1,
        )
        plt.xlim((-lim + mean, lim + mean))
        plt.title(f"$\\mathcal{{N}}({mean}, 1)$")
        plt.ylabel("MRE")
        plt.xlabel("Weight")
        plt.savefig(f"diagnostics_mu_{mean}.png")
        plt.close()

    scale_center = dc_asym_params_center["scale"]
    zp_center = dc_asym_params_center["zero_point"]
    sub = dc_asym_params_center["sub"]
    print("Mean dequantized zero (floor zp):", np.mean(np.floor(zp_center) * scale_center - sub))
    print("Mean dequantized zero (ceil zp):", np.mean(np.ceil(zp_center) * scale_center - sub))
    print(
        "Mean effective scale shift (MAD):",
        np.mean(np.abs(dc_asym_params_center["scale"] - dc_asym_params_offset["scale"])),
    )
    print(
        "Mean effective scale (mu=0):",
        np.mean(dc_asym_params_center["scale"]),
    )
