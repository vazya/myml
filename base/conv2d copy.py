import numpy as np
import torch

import torch.nn.functional as F


def conv2d_np_naive(x, k):
    """
    x: 2D numpy array, shape (H, W)
    k: 2D numpy array, shape (kH, kW)
    returns: 2D numpy array, only positions where the kernel fully fits
    (no padding), stride 1
    """
    h, w = x.shape[:2]
    kh, kw = k.shape[:2]

    assert h >= kh, f"{x.shape[0]=} < {k.shape[0]=}!"
    assert w >= kw, f"{x.shape[1]=} < {k.shape[1]=}!"
    assert x.dtype == k.dtype, f"{x.dtype=} not matching {k.dtype=}!"

    new_h = h - kh + 1
    new_w = w - kw + 1

    y = np.zeros((new_h, new_w), dtype=x.dtype)

    for row in range(new_h):
        for col in range(new_w):
            v = 0
            for i in range(kh):
                for j in range(kw):
                    v += x[row + i, col + j] * k[i, j]
            y[row, col] = v
    return y


def conv2d_channels_reuse(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (C_out, H_out, W_out)
    """
    assert x.shape[0] == weight.shape[1], f"{x.shape[0]=} input channels does not match {weight.shape[1]=}"
    assert x.dtype == weight.dtype, f"{x.dtype=} should match {weight.dtype=}"
    assert stride > 0, f"{stride=} should be positive integer"
    assert padding >= 0, f"{padding=} should be non-negative integer"
    assert x.dtype == weight.dtype, f"{x.dtype=} should match {weight.dtype=}"

    c_in, h_in, w_in = x.shape
    if padding > 0:
        h_in += 2 * padding
        w_in += 2 * padding

    c_out, _, k_h, k_w = weight.shape

    h_out = (h_in - k_h) // stride + 1
    w_out = (w_in - k_w) // stride + 1


    y_out = np.zeros((c_out, h_out, w_out), dtype=x.dtype)

    for cho in range(c_out):
        v = 0.0 if bias is None else bias[cho]
        for chi in range(c_in):
            v += conv2d_np_naive(x[chi], weight[cho, chi], stride, padding)
        y_out[cho, ...] = v 
    
    return y_out


def conv2d_channels_reuse_compact(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (C_out, H_out, W_out)
    """
    return np.stack([
        sum((conv2d_np_naive(x_c, w_c, stride, padding) for x_c, w_c in zip(x, w_o)), start=b_o)
        for w_o, b_o in zip(weight, np.zeros(weight.shape[0], dtype=x.dtype) if bias is None else bias)
    ])


def conv2d_channels_full(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (C_out, H_out, W_out)
    """
    assert x.shape[0] == weight.shape[1], f"{x.shape[0]=} input channels does not match {weight.shape[1]=}"
    assert x.dtype == weight.dtype, f"{x.dtype=} should match {weight.dtype=}"
    assert stride > 0, f"{stride=} should be positive integer"
    assert padding >= 0, f"{padding=} should be non-negative integer"
    assert x.dtype == weight.dtype, f"{x.dtype=} should match {weight.dtype=}"

    c_in, h_in, w_in = x.shape

    if padding > 0:
        x_pad = np.zeros((c_in, h_in + 2 * padding, w_in + 2 * padding), dtype=x.dtype)
        x_pad[:, padding:-padding, padding:-padding] = x
        x = x_pad
        c_in, h_in, w_in = x.shape

    c_out, _, k_h, k_w = weight.shape

    assert h_in >= k_h, f"{x.shape[1]=} height is lower than kernel size {weight.shape[2]=}"
    assert w_in >= k_w, f"{x.shape[2]=} width is lower than kernel size {weight.shape[3]=}"

    if bias is not None:
        assert bias.shape[0] == c_out, f"{bias.shape=} output channels does not match {weight.shape[0]=}"

    h_out = (h_in - k_h) // stride + 1
    w_out = (w_in - k_w) // stride + 1


    y_out = np.zeros((c_out, h_out, w_out), dtype=x.dtype)

    # does order matter? - yes, all data compacted in LAST! (w) channel - faster memory access

    # outer loop for output
    for cho in range(c_out):
        for row in range(h_out):
            for col in range(w_out):
                # set 0 or bias 
                v = 0.0 if bias is None else bias[cho]
                
                # convolve input with kernel
                for chi in range(c_in):
                    for i in range(k_h):
                        for j in range(k_w):
                            v += x[chi, stride * row + i, stride * col + j] * weight[cho, chi, i, j]

                y_out[cho, row, col] = v

    return y_out


def conv2d_batch(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (N, C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (N, C_out, H_out, W_out)
    """

    return np.stack([
            conv2d_channels_reuse_compact(x_n, w, bias, stride, padding) for x_n in x
    ])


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


def conv2d_np_naive_test():
    """
    conv2d_np_naive is one image, one kernel, stride 1, no padding.
    Compared with F.conv2d on shapes (1, 1, H, W) and (1, 1, kH, kW).
    """
    function_under_test = conv2d_np_naive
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


def conv2d_channels_test():
    """
    Channel functions take x (C_in, H, W) and weight (C_out, C_in, kH, kW).
    F.conv2d needs a batch axis, so the reference uses x[None].
    """
    channel_functions = [
        conv2d_channels_full,
        conv2d_channels_reuse,
        conv2d_channels_reuse_compact,
    ]
    height = 6
    width = 7
    out_channels = 4
    kernel_height = 3
    kernel_width = 2

    for function_under_test in channel_functions:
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


def conv2d_batch_test():
    """
    conv2d_batch takes x (N, C_in, H, W), the same layout as F.conv2d.
    """
    function_under_test = conv2d_batch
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


def conv2d_test():
    conv2d_np_naive_test()
    conv2d_channels_test()
    conv2d_batch_test()
    print("All tests passed!")


def conv2d_print_timing(name, function):
    """Print milliseconds per call. function takes no arguments."""
    import timeit

    timer = timeit.Timer(function)
    loop_count, total_seconds = timer.autorange()
    seconds_per_loop = total_seconds / loop_count
    print(f"{name}: {seconds_per_loop * 1e3:.3f} ms per loop ({loop_count} loops)")


def conv2d_timeit():
    """
    Time each implementation on stride 1, padding 0.
    A wrong result aborts timing, same as softmax_timeit.
    Shapes use a different size on every axis.
    """
    np.random.seed(0)

    single_x = np.random.randn(32, 34)
    single_kernel = np.random.randn(3, 2)
    single_x_torch = torch.from_numpy(single_x[None, None, :, :])
    single_kernel_torch = torch.from_numpy(single_kernel[None, None, :, :])
    single_expected = F.conv2d(single_x_torch, single_kernel_torch).numpy()[0, 0]
    single_result = conv2d_np_naive(single_x, single_kernel)
    assert np.allclose(single_result, single_expected), "conv2d_np_naive gives wrong numbers, fix before timing"

    def run_naive():
        conv2d_np_naive(single_x, single_kernel)

    def run_torch_single():
        F.conv2d(single_x_torch, single_kernel_torch)

    print("single  x (32, 34), kernel (3, 2)")
    conv2d_print_timing("conv2d_np_naive", run_naive)
    conv2d_print_timing("F.conv2d       ", run_torch_single)

    channel_x = np.random.randn(3, 32, 34)
    channel_weight = np.random.randn(16, 3, 3, 2)
    channel_bias = np.random.randn(16)
    channel_x_torch = torch.from_numpy(channel_x[None, :, :, :])
    channel_weight_torch = torch.from_numpy(channel_weight)
    channel_bias_torch = torch.from_numpy(channel_bias)
    channel_expected = F.conv2d(channel_x_torch, channel_weight_torch, channel_bias_torch).numpy()[0]

    channels_full_result = conv2d_channels_full(channel_x, channel_weight, channel_bias)
    assert np.allclose(channels_full_result, channel_expected), "conv2d_channels_full gives wrong numbers, fix before timing"

    def run_channels_full():
        conv2d_channels_full(channel_x, channel_weight, channel_bias)

    def run_torch_channels():
        F.conv2d(channel_x_torch, channel_weight_torch, channel_bias_torch)

    print("channels  x (3, 32, 34), weight (16, 3, 3, 2), bias (16,)")
    conv2d_print_timing("conv2d_channels_full         ", run_channels_full)

    channels_reuse_result = conv2d_channels_reuse(channel_x, channel_weight, channel_bias)
    assert np.allclose(channels_reuse_result, channel_expected), "conv2d_channels_reuse gives wrong numbers, fix before timing"

    def run_channels_reuse():
        conv2d_channels_reuse(channel_x, channel_weight, channel_bias)

    conv2d_print_timing("conv2d_channels_reuse        ", run_channels_reuse)

    channels_compact_result = conv2d_channels_reuse_compact(channel_x, channel_weight, channel_bias)
    assert np.allclose(channels_compact_result, channel_expected), "conv2d_channels_reuse_compact gives wrong numbers, fix before timing"

    def run_channels_reuse_compact():
        conv2d_channels_reuse_compact(channel_x, channel_weight, channel_bias)

    conv2d_print_timing("conv2d_channels_reuse_compact", run_channels_reuse_compact)
    conv2d_print_timing("F.conv2d                     ", run_torch_channels)

    batch_x = np.random.randn(8, 3, 32, 34)
    batch_x_torch = torch.from_numpy(batch_x)
    batch_expected = F.conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch).numpy()
    batch_result = conv2d_batch(batch_x, channel_weight, channel_bias)
    assert np.allclose(batch_result, batch_expected), "conv2d_batch gives wrong numbers, fix before timing"

    def run_batch():
        conv2d_batch(batch_x, channel_weight, channel_bias)

    def run_torch_batch():
        F.conv2d(batch_x_torch, channel_weight_torch, channel_bias_torch)

    print("batch  x (8, 3, 32, 34), weight (16, 3, 3, 2), bias (16,)")
    conv2d_print_timing("conv2d_batch", run_batch)
    conv2d_print_timing("F.conv2d    ", run_torch_batch)


if __name__ == "__main__":
    conv2d_test()
    conv2d_timeit()