import torch
from padding import pad

def conv2d(x, weight, bias=None, stride=1, padding=0):
    """
    x:      (N, C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    bias:   (C_out,) or None
    returns (N, C_out, H_out, W_out)
    """
    assert padding >= 0
    x = pad(x, padding)

    b, c_in, h_in, w_in = x.shape
    k_out, k_in, k_h, k_w = weight.shape

    h_out = (h_in - k_h) // stride + 1
    w_out = (w_in - k_w) // stride + 1

    y_out = torch.zeros([b, k_out, h_out, w_out], dtype=x.dtype, device=x.device)
    if bias is not None:
        y_out += bias[None, :, None, None]


    for i in range(k_h):
        for j in range(k_w):
            # y_out += torch.sum(x[:, None, :, i:(h_in - k_h + i + 1):stride, j:(w_in - k_w + j + 1):stride] * weight[:, :, i:i+1, j:j+1],
            #             dim=2
            #         )
            # or different indexing ensuring exact h_out and w_out values in output
            y_out += torch.sum(x[:, None, :, i:i + stride * h_out:stride, j:j + stride * w_out:stride] * weight[:, :, i:i+1, j:j+1], dim=2)
    return y_out
