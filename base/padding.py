import numpy as np
import torch


def pad_np(x, padding=0):
    if padding == 0:
        return x

    h, w = x.shape[-2:]
    x_pad = np.zeros([*x.shape[:-2], h + 2 * padding, w + 2 * padding], dtype=x.dtype)
    x_pad[..., padding:-padding, padding:-padding] = x

    return x_pad


def pad(x, padding=0):
    if padding == 0:
        return x

    h, w  = x.shape[-2:]
    x_pad = torch.zeros([*x.shape[:-2], h + 2 * padding, w + 2 * padding], dtype=x.dtype, device=x.device)
    x_pad[..., padding:-padding, padding:-padding] = x

    return x_pad