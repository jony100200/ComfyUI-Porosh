"""Bounded, allocation-light CPU reference validation shared by cache/import.
One native reduction, no per-element masks or unconditional dtype conversion.
"""
import math

def validate_cpu_values(tensor, *, rgb=False):
    import torch
    if (tensor.device.type != "cpu" or tensor.layout != torch.strided
            or tensor.numel() == 0 or not tensor.is_contiguous()):
        raise ValueError("Expected nonempty contiguous CPU tensor")
    if not tensor.is_floating_point():
        if rgb and tensor.dtype != torch.uint8:
            raise ValueError("Unsupported RGB dtype")
        return
    if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Unsupported reference dtype")
    # aminmax propagates NaNs and returns both extrema in one native reduction.
    # A finite pair proves every element is finite; RGB also needs [0,1].
    lo, hi = torch.aminmax(tensor.detach())
    lo, hi = lo.item(), hi.item()
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError("Nonfinite reference data")
    if rgb and (lo < 0 or hi > 1):
        raise ValueError("Vision data outside RGB range")
