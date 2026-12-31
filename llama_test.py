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

import ctypes

import numpy as np
import torch

lib = ctypes.CDLL("./libq4_k.so")

lib.quantize_q4_K.argtypes = [
    ctypes.c_void_p,  # src (float*)
    ctypes.c_void_p,  # dst (block_q4_K*)
    ctypes.c_int64,  # nrow
    ctypes.c_int64,  # n_per_row (divisible by 256)
    ctypes.c_void_p,  # quant_weights (float* or None)
]
lib.quantize_q4_K.restype = ctypes.c_size_t

lib.dequantize_row_q4_K.argtypes = [
    ctypes.c_void_p,  # x (block_q4_K*)
    ctypes.c_void_p,  # y (float*)
    ctypes.c_int64,  # k (total number of elements)
]
lib.dequantize_row_q4_K.restype = None


def reshape_2d(w: torch.Tensor, reduction_axis: int = -1) -> torch.Tensor:
    w_transposed = torch.swapaxes(w, reduction_axis, -1)
    return w_transposed.reshape(-1, w_transposed.shape[-1]).contiguous()


def reshape_original(
    w_2d: torch.Tensor, shape: torch.Size | list[int] | tuple[int, ...], reduction_axis: int = -1
) -> torch.Tensor:
    shape_transposed = [*shape]
    shape_transposed[reduction_axis], shape_transposed[-1] = (
        shape_transposed[-1],
        shape_transposed[reduction_axis],
    )
    w_reshaped = w_2d.reshape(shape_transposed)
    return torch.swapaxes(w_reshaped, -1, reduction_axis).contiguous()


def q4_k_quantize_dequantize(x: torch.Tensor, reduction_axes: int | tuple[int, ...] = -1) -> torch.Tensor:
    axis = reduction_axes[0] if isinstance(reduction_axes, (tuple, list)) else reduction_axes

    orig_shape = x.shape
    orig_dtype = x.dtype

    x_2d = reshape_2d(x.to(dtype=torch.float32), reduction_axis=axis)

    nrow, n_per_row = x_2d.shape
    assert n_per_row % 256 == 0, f"Size along reduction axis ({n_per_row}) must be divisible by 256"
    num_blocks = x_2d.numel() // 256

    packed = torch.empty((num_blocks, 144), dtype=torch.uint8)
    out_2d = torch.empty_like(x_2d)

    lib.quantize_q4_K(x_2d.data_ptr(), packed.data_ptr(), nrow, n_per_row, None)
    lib.dequantize_row_q4_K(packed.data_ptr(), out_2d.data_ptr(), x_2d.numel())

    out = reshape_original(out_2d, orig_shape, reduction_axis=axis)
    return out.to(dtype=orig_dtype)


def test_reshape():
    x = torch.from_numpy(np.arange(2 * 4 * 3).reshape(2, 4, 3))
    axis = 1
    x_2d = reshape_2d(x, reduction_axis=axis)
    print(f"Original shape: {x.shape} -> 2D shape: {x_2d.shape}\n")

    for i in range(x.shape[0]):
        for k in range(x.shape[2]):
            orig_slice = x[i, :, k]
            assert any(torch.equal(orig_slice, row) for row in x_2d), f"Slice {orig_slice} not found!"

    y_2d = x_2d - torch.amax(x_2d, dim=-1, keepdim=True)
    y_restored = reshape_original(y_2d, x.shape, reduction_axis=axis)

    y_expected = x - torch.amax(x, dim=axis, keepdim=True)
    assert torch.equal(y_restored, y_expected)

    x_back = reshape_original(x_2d, x.shape, reduction_axis=axis)
    assert torch.equal(x, x_back)


if __name__ == "__main__":
    np.random.seed(42)
    weights_normal_center = np.random.normal(loc=0, size=(512, 512)).astype(np.float32)

    weights_np = weights_normal_center
    weights_tensor = torch.from_numpy(weights_np)

    y_pred_tensor = q4_k_quantize_dequantize(weights_tensor, reduction_axes=1)
    y_pred = y_pred_tensor.numpy()

    eps = 1e-8
    mre = np.mean(np.abs((weights_np - y_pred) / (weights_np + eps)))
    mse = np.mean((weights_np - y_pred) ** 2)

    print(f"MRE: {mre:.6f}")
    print(f"MSE: {mse:.6f}")
