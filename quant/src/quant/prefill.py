"""Opt-in FP16 scratch prefill for an INT8 model on one CUDA stream."""

from contextlib import contextmanager

import torch

from quant.quantized_linear import QuantizedLinear


@contextmanager
def fp16_prefill_scratch(model):
    """Share one weight buffer across the model's sequential projection calls.

    The caller owns the model exclusively while this context is active. Each
    projection rounds its dequantized weights to FP16 before the dot product.
    The reference and single-vector paths retain their existing arithmetic.
    """
    layers = [m for m in model.modules() if isinstance(m, QuantizedLinear)]
    if not layers:
        raise ValueError("FP16 scratch prefill requires a quantized model")
    device = layers[0].qweight.device
    if device.type != "cuda" or any(m.qweight.device != device for m in layers):
        raise ValueError("FP16 scratch prefill requires all quantized weights on one CUDA device")
    if any(m._prefill_scratch is not None for m in layers):
        raise RuntimeError("FP16 scratch prefill is already active on this model")
    scratch = torch.empty(max(m.qweight.numel() for m in layers), dtype=torch.float16, device=device)
    stream = torch.cuda.current_stream(device)
    try:
        for layer in layers:
            layer._prefill_scratch = (scratch, stream)
        yield scratch
    finally:
        for layer in layers:
            layer._prefill_scratch = None
