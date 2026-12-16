import numpy as np
import torch

import torch.nn.functional as F

from test_utils import print_timing
from test_utils import conv2d_torch
from conv2d import conv2d


def conv2d_test():
    np.random.seed(0)
    height = 6
    width = 7
    out_channels = 4
    kernel_height = 3
    kernel_width = 2

    function_under_test = conv2d

    for batch_size in [1, 2]:
        for in_channels in [1, 3]:
            for stride in [1, 2, 3]:
                for padding in [0, 1, 2]:
                    for use_bias in [False, True]:
                        test_case = dict(
                            function=function_under_test.__name__,
                            batch_size=batch_size,
                            in_channels=in_channels,
                            stride=stride,
                            padding=padding,
                            use_bias=use_bias,
                        )
                        print(f"Testing {test_case=} ...")


                        x = np.random.randn(batch_size, in_channels, height, width)
                        weight = np.random.randn(out_channels, in_channels, kernel_height, kernel_width)
                        if use_bias:
                            bias = np.random.randn(out_channels)
                        else:
                            bias = None
                        x_before = x.copy()
                        weight_before = weight.copy()

                        x_torch = torch.from_numpy(x)
                        weight_torch = torch.from_numpy(weight)
                        if bias is None:
                            bias_torch = None
                        else:
                            bias_torch = torch.from_numpy(bias)

                        expected = conv2d_torch(x_torch, weight_torch, bias_torch, stride, padding).numpy()

                        result = function_under_test(x_torch, weight_torch, bias=bias_torch, stride=stride, padding=padding).numpy()

                        assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
                        assert result.dtype == x.dtype, (test_case, result.dtype, x.dtype)
                        assert np.allclose(result, expected), (test_case, float(np.max(np.abs(result - expected))))
                        assert np.array_equal(x, x_before), (test_case, "input was modified")
                        assert np.array_equal(weight, weight_before), (test_case, "weight was modified")
                        print("... Ok, passed!")

        float32_x = torch.from_numpy(np.random.randn(2, 3, height, width).astype(np.float32))
        float32_weight = torch.from_numpy(np.random.randn(out_channels, 3, kernel_height, kernel_width).astype(np.float32))
        float32_expected = conv2d_torch(float32_x, float32_weight, None, 1, 0).numpy()
        float32_result = function_under_test(float32_x, float32_weight).numpy()
        assert float32_result.dtype == np.float32, "float32 input should give float32 output"
        assert np.allclose(float32_result, float32_expected, atol=1e-6), "float32 values"

        print(f"All {function_under_test.__name__} tests passed!")

def conv2d_timeit():
    """
    Time each implementation on stride 1, padding 0.
    A wrong result aborts timing, same as softmax_timeit.
    Shapes use a different size on every axis.
    """
    np.random.seed(0)

    channel_weight = np.random.randn(16, 3, 3, 2)
    channel_bias = np.random.randn(16)
    channel_weight_torch = torch.from_numpy(channel_weight)
    channel_bias_torch = torch.from_numpy(channel_bias)

    batch_x = np.random.randn(8, 3, 32, 34)
    batch_x_torch = torch.from_numpy(batch_x)
    batch_expected = F.conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch).numpy()
    batch_result = conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch).numpy()
    assert np.allclose(batch_result, batch_expected), "conv2d_batch gives wrong numbers, fix before timing"

    def run_conv():
        conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch)

    def run_torch_batch():
        F.conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch)

    print("batch  x (8, 3, 32, 34), weight (16, 3, 3, 2), bias (16,)")
    my = print_timing("conv2d", run_conv)
    gt = print_timing("F.conv2d    ", run_torch_batch)
    print(f"{my / gt:.2f} times our implementation is slower than original torch.\n")


if __name__ == "__main__":
    # check correctness
    conv2d_test()

    # measure performance
    conv2d_timeit()
