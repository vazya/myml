from ast import Gt
import numpy as np
import torch

import torch.nn.functional as F

from test_utils import print_timing
from conv2d_np import conv2d_np_single
from conv2d_np import conv2d_np_channels
from conv2d_np import conv2d_np_batch
from conv2d_np import conv2d_np_fast
from conv2d_np import conv2d_np_fast2


def conv2d_torch(x, weight, bias, stride, padding):
    """
    x:      numpy (N, C_in, H, W), float
    weight: numpy (C_out, C_in, kH, kW), same dtype as x
    bias:   numpy (C_out,) or None
    returns numpy (N, C_out, H_out, W_out), the F.conv2d result
    """
    x_torch = torch.from_numpy(x)
    weight_torch = torch.from_numpy(weight)
    if bias is None:
        bias_torch = None
    else:
        bias_torch = torch.from_numpy(bias)
    expected_torch = F.conv2d(
        x_torch,
        weight_torch,
        bias_torch,
        stride=stride,
        padding=padding,
    )
    expected = expected_torch.numpy()
    return expected

def conv2d_np_single_test():
    """
    conv2d_np_single is one image, one kernel, stride 1, no padding.
    Compared with F.conv2d on shapes (1, 1, H, W) and (1, 1, kH, kW).
    """
    function_under_test = conv2d_np_single
    np.random.seed(0)

    for height, width, kernel_height, kernel_width in [
        (6, 7, 3, 2),
        (6, 7, 1, 1),
        (1, 2, 1, 1),
    ]:
        test_case = dict(
            height=height,
            width=width,
            kernel_height=kernel_height,
            kernel_width=kernel_width,
        )
        print(f"Testing {function_under_test.__name__} {test_case=} ...")

        x = np.random.randn(height, width)
        kernel = np.random.randn(kernel_height, kernel_width)
        x_before = x.copy()
        kernel_before = kernel.copy()

        expected = conv2d_torch(
            x[None, None, :, :],
            kernel[None, None, :, :],
            None,
            stride=1,
            padding=0,
        )[0, 0]

        result = function_under_test(x, kernel)

        assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
        assert result.dtype == x.dtype, (test_case, result.dtype, x.dtype)
        assert np.allclose(result, expected), (test_case, float(np.max(np.abs(result - expected))))
        assert np.array_equal(x, x_before), (test_case, "input was modified")
        assert np.array_equal(kernel, kernel_before), (test_case, "kernel was modified")
        print("... Ok, passed!")

    float32_x = np.random.randn(6, 7).astype(np.float32)
    float32_kernel = np.random.randn(3, 2).astype(np.float32)
    float32_expected = conv2d_torch(
        float32_x[None, None, :, :],
        float32_kernel[None, None, :, :],
        None,
        stride=1,
        padding=0,
    )[0, 0]
    float32_result = function_under_test(float32_x, float32_kernel)
    assert float32_result.dtype == np.float32, "float32 input should give float32 output"
    assert np.allclose(float32_result, float32_expected, atol=1e-6), "float32 values"

    small_x = np.zeros((2, 7), dtype=np.float64)
    small_kernel = np.zeros((3, 2), dtype=np.float64)
    small_raised = False
    try:
        function_under_test(small_x, small_kernel)
    except AssertionError:
        small_raised = True
    assert small_raised, "expected AssertionError when the image is smaller than the kernel"

    mismatch_x = np.zeros((6, 7), dtype=np.float32)
    mismatch_kernel = np.zeros((3, 2), dtype=np.float64)
    mismatch_raised = False
    try:
        function_under_test(mismatch_x, mismatch_kernel)
    except AssertionError:
        mismatch_raised = True
    assert mismatch_raised, "expected AssertionError when dtypes differ"

    print(f"All {function_under_test.__name__} tests passed!")

def conv2d_np_channels_test():
    """
    conv2d_np_channels takes x (C_in, H, W) and weight (C_out, C_in, kH, kW).
    F.conv2d needs a batch axis, so the reference uses x[None].
    """
    height = 6
    width = 7
    out_channels = 4
    kernel_height = 3
    kernel_width = 2

    function_under_test = conv2d_np_channels
    np.random.seed(0)
    for in_channels in [1, 3]:
        for stride in [1, 2, 3]:
            for padding in [0, 1, 2]:
                for use_bias in [False, True]:
                    test_case = dict(
                        function=function_under_test.__name__,
                        in_channels=in_channels,
                        stride=stride,
                        padding=padding,
                        use_bias=use_bias,
                    )
                    print(f"Testing {test_case=} ...")

                    x = np.random.randn(in_channels, height, width)
                    weight = np.random.randn(out_channels, in_channels, kernel_height, kernel_width)
                    if use_bias:
                        bias = np.random.randn(out_channels)
                    else:
                        bias = None
                    x_before = x.copy()
                    weight_before = weight.copy()
                    if bias is None:
                        bias_before = None
                    else:
                        bias_before = bias.copy()

                    expected = conv2d_torch(
                        x[None, :, :, :],
                        weight,
                        bias,
                        stride,
                        padding,
                    )[0]

                    padded_height = height + 2 * padding
                    padded_width = width + 2 * padding
                    height_starts = 0
                    for window_start in range(0, padded_height - kernel_height + 1, stride):
                        height_starts = height_starts + 1
                    width_starts = 0
                    for window_start in range(0, padded_width - kernel_width + 1, stride):
                        width_starts = width_starts + 1
                    assert expected.shape[-2] == height_starts, (test_case, expected.shape[-2], height_starts)
                    assert expected.shape[-1] == width_starts, (test_case, expected.shape[-1], width_starts)

                    result = function_under_test(x, weight, bias=bias, stride=stride, padding=padding)

                    assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
                    assert result.dtype == x.dtype, (test_case, result.dtype, x.dtype)
                    assert np.allclose(result, expected), (test_case, float(np.max(np.abs(result - expected))))
                    assert np.array_equal(x, x_before), (test_case, "input was modified")
                    assert np.array_equal(weight, weight_before), (test_case, "weight was modified")
                    if bias_before is not None:
                        assert np.array_equal(bias, bias_before), (test_case, "bias was modified")
                    print("... Ok, passed!")

        size1_x = np.random.randn(1, 1, 2)
        size1_weight = np.random.randn(1, 1, 1, 1)
        size1_expected = conv2d_torch(size1_x[None, :, :, :], size1_weight, None, 1, 0)[0]
        size1_result = function_under_test(size1_x, size1_weight)
        assert size1_result.shape == (1, 1, 2), (function_under_test.__name__, size1_result.shape)
        assert np.allclose(size1_result, size1_expected), function_under_test.__name__

        float32_x = np.random.randn(3, height, width).astype(np.float32)
        float32_weight = np.random.randn(out_channels, 3, kernel_height, kernel_width).astype(np.float32)
        float32_expected = conv2d_torch(float32_x[None, :, :, :], float32_weight, None, 1, 0)[0]
        float32_result = function_under_test(float32_x, float32_weight)
        assert float32_result.dtype == np.float32, "float32 input should give float32 output"
        assert np.allclose(float32_result, float32_expected, atol=1e-6), function_under_test.__name__

        small_x = np.zeros((3, 2, width), dtype=np.float64)
        small_weight = np.zeros((out_channels, 3, kernel_height, kernel_width), dtype=np.float64)
        small_raised = False
        try:
            function_under_test(small_x, small_weight)
        except AssertionError:
            small_raised = True
        assert small_raised, "expected AssertionError when the image is smaller than the kernel"

        mismatch_x = np.zeros((3, height, width), dtype=np.float32)
        mismatch_weight = np.zeros((out_channels, 3, kernel_height, kernel_width), dtype=np.float64)
        mismatch_raised = False
        try:
            function_under_test(mismatch_x, mismatch_weight)
        except AssertionError:
            mismatch_raised = True
        assert mismatch_raised, "expected AssertionError when dtypes differ"

        bad_stride_x = np.zeros((3, height, width), dtype=np.float64)
        bad_stride_weight = np.zeros((out_channels, 3, kernel_height, kernel_width), dtype=np.float64)
        bad_stride_raised = False
        try:
            function_under_test(bad_stride_x, bad_stride_weight, stride=0)
        except AssertionError:
            bad_stride_raised = True
        assert bad_stride_raised, "expected AssertionError when stride is 0"

        print(f"All {function_under_test.__name__} tests passed!")

def conv2d_np_batch_test():
    """
    conv2d_batch takes x (N, C_in, H, W), the same layout as F.conv2d.
    """
    function_under_test = conv2d_np_batch
    np.random.seed(0)
    height = 6
    width = 7
    out_channels = 4
    kernel_height = 3
    kernel_width = 2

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

                        expected = conv2d_torch(x, weight, bias, stride, padding)

                        padded_height = height + 2 * padding
                        padded_width = width + 2 * padding
                        height_starts = 0
                        for window_start in range(0, padded_height - kernel_height + 1, stride):
                            height_starts = height_starts + 1
                        width_starts = 0
                        for window_start in range(0, padded_width - kernel_width + 1, stride):
                            width_starts = width_starts + 1
                        assert expected.shape[-2] == height_starts, (test_case, expected.shape[-2], height_starts)
                        assert expected.shape[-1] == width_starts, (test_case, expected.shape[-1], width_starts)

                        result = function_under_test(x, weight, bias=bias, stride=stride, padding=padding)

                        assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
                        assert result.dtype == x.dtype, (test_case, result.dtype, x.dtype)
                        assert np.allclose(result, expected), (test_case, float(np.max(np.abs(result - expected))))
                        assert np.array_equal(x, x_before), (test_case, "input was modified")
                        assert np.array_equal(weight, weight_before), (test_case, "weight was modified")
                        print("... Ok, passed!")

    float32_x = np.random.randn(2, 3, height, width).astype(np.float32)
    float32_weight = np.random.randn(out_channels, 3, kernel_height, kernel_width).astype(np.float32)
    float32_expected = conv2d_torch(float32_x, float32_weight, None, 1, 0)
    float32_result = function_under_test(float32_x, float32_weight)
    assert float32_result.dtype == np.float32, "float32 input should give float32 output"
    assert np.allclose(float32_result, float32_expected, atol=1e-6), "float32 values"

    print(f"All {function_under_test.__name__} tests passed!")

def conv2d_np_fast_test():
    """
    conv2d_batch takes x (N, C_in, H, W), the same layout as F.conv2d.
    """
    function_under_test = conv2d_np_fast
    np.random.seed(0)
    height = 6
    width = 7
    out_channels = 4
    kernel_height = 3
    kernel_width = 2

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

                        expected = conv2d_torch(x, weight, bias, stride, padding)

                        padded_height = height + 2 * padding
                        padded_width = width + 2 * padding
                        height_starts = 0
                        for window_start in range(0, padded_height - kernel_height + 1, stride):
                            height_starts = height_starts + 1
                        width_starts = 0
                        for window_start in range(0, padded_width - kernel_width + 1, stride):
                            width_starts = width_starts + 1
                        assert expected.shape[-2] == height_starts, (test_case, expected.shape[-2], height_starts)
                        assert expected.shape[-1] == width_starts, (test_case, expected.shape[-1], width_starts)

                        result = function_under_test(x, weight, bias=bias, stride=stride, padding=padding)

                        assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
                        assert result.dtype == x.dtype, (test_case, result.dtype, x.dtype)
                        assert np.allclose(result, expected), (test_case, float(np.max(np.abs(result - expected))))
                        assert np.array_equal(x, x_before), (test_case, "input was modified")
                        assert np.array_equal(weight, weight_before), (test_case, "weight was modified")
                        print("... Ok, passed!")

    float32_x = np.random.randn(2, 3, height, width).astype(np.float32)
    float32_weight = np.random.randn(out_channels, 3, kernel_height, kernel_width).astype(np.float32)
    float32_expected = conv2d_torch(float32_x, float32_weight, None, 1, 0)
    float32_result = function_under_test(float32_x, float32_weight)
    assert float32_result.dtype == np.float32, "float32 input should give float32 output"
    assert np.allclose(float32_result, float32_expected, atol=1e-6), "float32 values"

    print(f"All {function_under_test.__name__} tests passed!")

def conv2d_np_fast2_test():
    """
    conv2d_batch takes x (N, C_in, H, W), the same layout as F.conv2d.
    """
    function_under_test = conv2d_np_fast2
    np.random.seed(0)
    height = 6
    width = 7
    out_channels = 4
    kernel_height = 3
    kernel_width = 2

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

                        expected = conv2d_torch(x, weight, bias, stride, padding)

                        padded_height = height + 2 * padding
                        padded_width = width + 2 * padding
                        height_starts = 0
                        for window_start in range(0, padded_height - kernel_height + 1, stride):
                            height_starts = height_starts + 1
                        width_starts = 0
                        for window_start in range(0, padded_width - kernel_width + 1, stride):
                            width_starts = width_starts + 1
                        assert expected.shape[-2] == height_starts, (test_case, expected.shape[-2], height_starts)
                        assert expected.shape[-1] == width_starts, (test_case, expected.shape[-1], width_starts)

                        result = function_under_test(x, weight, bias=bias, stride=stride, padding=padding)

                        assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
                        assert result.dtype == x.dtype, (test_case, result.dtype, x.dtype)
                        assert np.allclose(result, expected), (test_case, float(np.max(np.abs(result - expected))))
                        assert np.array_equal(x, x_before), (test_case, "input was modified")
                        assert np.array_equal(weight, weight_before), (test_case, "weight was modified")
                        print("... Ok, passed!")

    float32_x = np.random.randn(2, 3, height, width).astype(np.float32)
    float32_weight = np.random.randn(out_channels, 3, kernel_height, kernel_width).astype(np.float32)
    float32_expected = conv2d_torch(float32_x, float32_weight, None, 1, 0)
    float32_result = function_under_test(float32_x, float32_weight)
    assert float32_result.dtype == np.float32, "float32 input should give float32 output"
    assert np.allclose(float32_result, float32_expected, atol=1e-6), "float32 values"

    print(f"All {function_under_test.__name__} tests passed!")


def conv2d_np_single_timeit():
    """
    Time implementation on stride 1, padding 0.
    A wrong result aborts timing.
    Shapes use a different size on every axis.
    """
    np.random.seed(0)

    single_x = np.random.randn(32, 34)
    single_kernel = np.random.randn(3, 2)
    single_x_torch = torch.from_numpy(single_x[None, None, :, :])
    single_kernel_torch = torch.from_numpy(single_kernel[None, None, :, :])
    single_expected = F.conv2d(single_x_torch, single_kernel_torch).numpy()[0, 0]
    single_result = conv2d_np_single(single_x, single_kernel)
    assert np.allclose(single_result, single_expected), "conv2d_np_single gives wrong numbers, fix before timing"

    def run_single():
        conv2d_np_single(single_x, single_kernel)

    def run_torch_single():
        F.conv2d(single_x_torch, single_kernel_torch)

    print("\nsingle  x (32, 34), kernel (3, 2)")
    my = print_timing("conv2d_np_single", run_single)
    gt = print_timing("F.conv2d       ", run_torch_single)
    print(f"{my / gt:.2f} times our implementation is slower than original torch")

def conv2d_np_channels_timeit():
    """
    Time conv2d_np_channels implementation on different strides, paddings and amount of channels.
    A wrong result aborts timing.
    Shapes use a different size on every axis.
    """
    channel_x = np.random.randn(3, 32, 34)
    channel_weight = np.random.randn(16, 3, 3, 2)
    channel_bias = np.random.randn(16)
    channel_x_torch = torch.from_numpy(channel_x[None, :, :, :])
    channel_weight_torch = torch.from_numpy(channel_weight)
    channel_bias_torch = torch.from_numpy(channel_bias)
    channel_expected = F.conv2d(channel_x_torch, channel_weight_torch, channel_bias_torch).numpy()[0]

    channels_result = conv2d_np_channels(channel_x, channel_weight, channel_bias)
    assert np.allclose(channels_result, channel_expected), "conv2d_channels_full gives wrong numbers, fix before timing"

    def run_channels():
        conv2d_np_channels(channel_x, channel_weight, channel_bias)

    def run_torch_channels():
        F.conv2d(channel_x_torch, channel_weight_torch, channel_bias_torch)

    print("\nchannels  x (3, 32, 34), weight (16, 3, 3, 2), bias (16,)")
    my = print_timing("conv2d_channels_full         ", run_channels)
    gt = print_timing("F.conv2d                     ", run_torch_channels)
    print(f"{my / gt:.2f} times our implementation is slower than original torch.\n")

def conv2d_np_batch_timeit():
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
    batch_result = conv2d_np_batch(batch_x, channel_weight, channel_bias)
    assert np.allclose(batch_result, batch_expected), "conv2d_batch gives wrong numbers, fix before timing"

    def run_batch():
        conv2d_np_batch(batch_x, channel_weight, channel_bias)

    def run_torch_batch():
        F.conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch)

    print("batch  x (8, 3, 32, 34), weight (16, 3, 3, 2), bias (16,)")
    my = print_timing("conv2d_np_batch", run_batch)
    gt = print_timing("F.conv2d    ", run_torch_batch)
    print(f"{my / gt:.2f} times our implementation is slower than original torch.\n")

def conv2d_np_fast_timeit():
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
    batch_result = conv2d_np_batch(batch_x, channel_weight, channel_bias)
    assert np.allclose(batch_result, batch_expected), "conv2d_batch gives wrong numbers, fix before timing"

    def run_fast():
        conv2d_np_fast(batch_x, channel_weight, channel_bias)

    def run_torch_batch():
        F.conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch)

    print("batch  x (8, 3, 32, 34), weight (16, 3, 3, 2), bias (16,)")
    my = print_timing("conv2d_np_fast", run_fast)
    gt = print_timing("F.conv2d    ", run_torch_batch)
    print(f"{my / gt:.2f} times our implementation is slower than original torch.\n")

def conv2d_np_fast2_timeit():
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
    batch_result = conv2d_np_batch(batch_x, channel_weight, channel_bias)
    assert np.allclose(batch_result, batch_expected), "conv2d_batch gives wrong numbers, fix before timing"

    def run_fast2():
        conv2d_np_fast2(batch_x, channel_weight, channel_bias)

    def run_torch_batch():
        F.conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch)

    print("batch  x (8, 3, 32, 34), weight (16, 3, 3, 2), bias (16,)")
    my = print_timing("conv2d_np_fast2", run_fast2)
    gt = print_timing("F.conv2d    ", run_torch_batch)
    print(f"{my / gt:.2f} times our implementation is slower than original torch.\n")


if __name__ == "__main__":
    # check correctness
    conv2d_np_single_test()
    conv2d_np_channels_test()
    conv2d_np_batch_test()
    conv2d_np_fast_test()
    conv2d_np_fast2_test()


    # measure performance
    conv2d_np_single_timeit()
    conv2d_np_channels_timeit()
    conv2d_np_batch_timeit()
    conv2d_np_fast_timeit()
    conv2d_np_fast2_timeit()
