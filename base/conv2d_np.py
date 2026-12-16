import numpy as np
import torch

import torch.nn.functional as F

from test_utils import print_timing


def conv2d_np_single(x, k):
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

    # with no padding and stride 1 we can fit kernel this many times:
    new_h = h - kh + 1
    new_w = w - kw + 1

    y = np.zeros((new_h, new_w), dtype=x.dtype)

    # for each new left-top kernel position in image
    for row in range(new_h):
        for col in range(new_w):
            v = 0.0

            # now go through kernel size and add values
            for i in range(kh):
                for j in range(kw):
                    v += x[row + i, col + j] * k[i, j]
            y[row, col] = v
    return y


def conv2d_np_channels(x, weight, bias=None, stride=1, padding=0):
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
        # create a new array with padding
        x_pad = np.zeros((c_in, h_in + 2 * padding, w_in + 2 * padding), dtype=x.dtype)
        # copy the original array into the padded array
        x_pad[:, padding:-padding, padding:-padding] = x
        # replace the original array with the padded array
        x = x_pad
        # update the shape of the array
        c_in, h_in, w_in = x.shape

    # kernel shape
    c_out, _, k_h, k_w = weight.shape

    assert h_in >= k_h, f"{x.shape[1]=} height is lower than kernel size {weight.shape[2]=}"
    assert w_in >= k_w, f"{x.shape[2]=} width is lower than kernel size {weight.shape[3]=}"

    if bias is not None:
        assert bias.shape[0] == c_out, f"{bias.shape=} output channels does not match {weight.shape[0]=}"

    # to identify ouptut size we need to know how many times we can fit the kernel into the image
    # for that we have H - K possible indexes for top-left kernel corner, e.g. 0, K, 2*K ... till H - K <- with stride 1
    # in other words, we have (H - K) unique positions for kernel to start divided by stride == 1
    # stride defines the shift, if it is 2 instead of 1, then we have twice less positions for kernel top-lefr corner
    # with stride 3 we have 3 times less possible indexes for top-left kernel postition
    # so by // stride we identifying how many times we can move the kernel
    # +1 in the end shows how many times kernel will be applied, e.g. if H == K and stride is 1
    # that means we can perfectly fit only one kernel, but since we cound indexes (starting from 0) we need to add one
    # to get amount of the kernels which fits
    h_out = (h_in - k_h) // stride + 1
    w_out = (w_in - k_w) // stride + 1

    # output buffer
    y_out = np.zeros((c_out, h_out, w_out), dtype=x.dtype)

    # does order matter? - yes, all data compacted in LAST! (w) channel - faster memory access

    # outer loop for output
    for cho in range(c_out):  # all output channels
        for row in range(h_out):  # all output rows
            for col in range(w_out):  # all output cols
                v = 0.0 if bias is None else bias[cho]  # 0 or bias
                
                # convolve input with kernel
                for chi in range(c_in):  # kernel channels
                    for i in range(k_h):  # kernel rows
                        for j in range(k_w):  # kernel cols
                            # stride * row gives position in input image
                            v += x[chi, stride * row + i, stride * col + j] * weight[cho, chi, i, j]

                y_out[cho, row, col] = v

    return y_out











def conv2d_np_batch(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (N, C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (N, C_out, H_out, W_out)
    """

    # for each elemnt in batch we stack results from previous channels implementation
    return np.stack([
            conv2d_np_channels(x_n, weight, bias, stride, padding) for x_n in x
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


def conv2d_test():
    conv2d_np_base_test()
    # conv2d_channels_test()
    # conv2d_batch_test()
    print("All tests passed!")


def conv2d_print_timing(name, function):
    """Print milliseconds per call. function takes no arguments."""
    import timeit

    timer = timeit.Timer(function)
    loop_count, total_seconds = timer.autorange()
    seconds_per_loop = total_seconds / loop_count
    print(f"{name}: {seconds_per_loop * 1e3:.3f} ms per loop ({loop_count} loops)")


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
    my = print_timing("conv2d_batch", run_batch)
    gt = print_timing("F.conv2d    ", run_torch_batch)
    print(f"{my / gt:.2f} times our implementation is slower than original torch.\n")



if __name__ == "__main__":
    # conv2d_np_base_test()
    # conv2d_np_base_timeit()

    # conv2d_np_channels_test()
    # conv2d_np_channels_timeit()

    conv2d_np_batch_test()
    conv2d_np_batch_timeit()