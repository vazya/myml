import numpy as np
from padding import pad_np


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

def conv2d_np_fast(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (N, C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (N, C_out, H_out, W_out)
    """
    assert padding >= 0
    x = pad_np(x, padding=padding)
    
    b, c_in, h_in, w_in = x.shape
    k_out, k_in, k_h, k_w = weight.shape

    assert c_in == k_in
    assert x.device == weight.device
    assert h_in >= k_h
    assert w_in >= k_w
    assert stride >= 1

    h_out = (h_in - k_h) // stride + 1
    w_out = (w_in - k_w) // stride + 1

    y_out = np.zeros([b, k_out, h_out, w_out], dtype=x.dtype)
    if bias is not None:
        y_out += bias[None, :, None, None]

    for i in range(k_h):
        for j in range(k_w):
            # x: B x C_in x H x W
            # weight: C_out x C_in x KH x KW
            # bias: C_out

            # x[:, None]: B x C_in x H x W -> B x 1 C_in x H x W
            # weight[:, :, i:i+1, j:j+1] : C_out x C_in x 1 x 1

            # x[..., i:(h_in - k_h + i + 1):stride, j:(w_in - k_w + j + 1):stride] 
            # selects all pixels positions from x to be convolved with i, j positions of kernel
            # H_IDX: i, i + stride, i + 2 * stride, .., H - KH + 1 -> (H - KH) // stride + 1 values
            # W_IDX: j, j + stride, j + 2 * stride, .., W - KW + 1 -> (W - KW) // stride + 1 values

            # *: B x 1 x C_in x H_IDX x W_IDX * C_out x C_in x 1 x 1
            # -> broadcasted ->
            # B x C_out x C_in x H_IDX x B W_IDX * C_out x C_in x H_IDX x W_IDX
            # weights got repeated in h and w dimension to match H_IDX and W_IDX because
            # kernel value is the smae for this input pixels. Also it got batch dimension.
            # x got repeated in second dimension to C_out where each input channel convolution result will be stored
            # np.sum(..., axis=2) - all input channels single channel convolution is there and 
            # what remains is to sum all of them into one single value for each C_out

            # x_idx = x[:, :, i:(h_in - k_h + i + 1):stride, j:(w_in - k_w + j+ 1):stride]
            # k = weight[:, :, i:i+1, j:j+1]

            # x_idx: B x C_in x HIDX x WIDX
            # x_idx[:, None]: B x C_in x HIDX x WIDX -> B x 1 x C_in x HIDX x WIDX
            # k: C_out x C_in x 1 x 1
            # *: B x 1 x C_in x HIDX x WIDX * C_out x C_in x 1 x 1 ->
            # -> broadcast ->
            # B x C_out x C_in x HIDX x WIDX * B x C_out x C_in x HIDX x WIDX ->
            # B x C_out x C_in x HIDX x WIDX
            # np.sum(..., axis=2): B x C_out x C_in x HIDX x WIDX -> B x C_out x HIDX x WIDX

            # y_out += np.sum(x_idx[:, None] * k, axis=2)

            y_out += np.sum(
                x[:, None, :, i:(h_in - k_h + i + 1):stride, j:(w_in - k_w + j+ 1):stride] * weight[:, :, i:i+1, j:j+1], axis = 2
            )

    return y_out

def conv2d_np_fast2(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (N, C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (N, C_out, H_out, W_out)
    """
    from numpy.lib.stride_tricks import sliding_window_view

    assert padding >= 0
    x = pad_np(x, padding=padding)
    
    b, c_in, h_in, w_in = x.shape
    k_out, k_in, k_h, k_w = weight.shape

    assert c_in == k_in
    assert x.device == weight.device
    assert h_in >= k_h
    assert w_in >= k_w
    assert stride >= 1    

    # (N, C_in, H_in - kH + 1, W_in - kW + 1, kH, kW) -> (N, C_in, H_out, W_out, kH, kW)
    windows = sliding_window_view(x, (k_h, k_w), axis=(2, 3))[:, :, ::stride, ::stride]

    n, _, h_out, w_out, _, _ = windows.shape
    # (N, H_out, W_out, C_in, kH, kW) -> (N * H_out * W_out, C_in * kH * kW)

    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, c_in * k_h * k_w)

    # (N * H_out * W_out, C_out) -> (N, H_out, W_out, C_out) -> (N, C_out, H_out, W_out)
    y_out = (cols @ weight.reshape(k_out, -1).T).reshape(n, h_out, w_out, k_out).transpose(0, 3, 1, 2)

    if bias is not None:
        y_out += bias[None, :, None, None]

    return y_out


if __name__ == "__main__":
    pass
