"""Python wrapper for the graph-safe Split-KV GQA decode kernel."""

import math

import torch


def _ext():
    from quant import ext

    return ext.gqa_decode_ext()


def gqa_decode_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    live_len: torch.Tensor,
    scaling: float | None = None,
) -> torch.Tensor:
    """Compute batch-1 causal/prefix GQA attention over `live_len` valid cache slots."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key_cache, value_cache)):
        raise RuntimeError("gqa_decode_attention is inference-only")
    scale = (1.0 / math.sqrt(query.shape[-1])) if scaling is None else float(scaling)
    return _ext().gqa_decode_attention(query, key_cache, value_cache, live_len, scale)
