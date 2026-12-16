import torch

print(torch.__version__)
print(torch.cuda.is_available())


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



if __name__ == "__main__":
    import numpy as np
    import torch
    import torch.nn.functional as F
    import itertools

    for N, (stride, padding) in itertools.product([1, 2, 5], [(1, 0), (2, 1), (3, 2)]):
        for use_bias in [False, True]:
            case = dict(N=N, bias=use_bias, stride=stride, padding=padding)
            print(f"Testing {case=} ...")

            x = np.random.randn(N, 3, 6, 7)
            w = np.random.randn(4, 3, 3, 2)
            b = np.random.randn(4) if use_bias else None
            out = conv2d_batch(x, w, b, stride=stride, padding=padding)
            ref = F.conv2d(
                torch.from_numpy(x), torch.from_numpy(w),
                None if b is None else torch.from_numpy(b),
                stride=stride, padding=padding,
            ).numpy()

            assert out.shape == ref.shape, (case, out.shape, ref.shape)
            assert np.allclose(out, ref), case
            print(f"... Ok, passed!")


    print("All test passsed!")
