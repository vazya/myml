import timeit

import torch
import torch.nn.functional as F


def print_timing(name, function):
    """Print milliseconds per call. function takes no arguments."""

    timer = timeit.Timer(function)
    loop_count, total_seconds = timer.autorange()
    seconds_per_loop = total_seconds / loop_count
    print(f"{name}: {seconds_per_loop * 1e3:.3f} ms per loop ({loop_count} loops)")

    return seconds_per_loop


def conv2d_torch(x, weight, bias, stride, padding):
    """
    x:      torch (N, C_in, H, W), float
    weight: torch (C_out, C_in, kH, kW), same dtype as x
    bias:   torch (C_out,) or None
    returns torch (N, C_out, H_out, W_out), the F.conv2d result
    """

    expected = F.conv2d(
        torch.tensor(x),
        torch.tensor(weight),
        torch.tensor(bias) if bias is not None else bias,
        stride=stride,
        padding=padding,
    )
    return expected