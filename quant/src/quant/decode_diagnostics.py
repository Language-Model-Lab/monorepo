"""Reference-only BF16 diagnostics. Hooks and precision controls are always restored."""

from contextlib import contextmanager

import torch

from quant.decode import cached_decode_logits, full_prefix_logits
from quant.decode_validation import compare_rows, rel_l2, summarize_rows


@contextmanager
def bf16_reduction(enabled):
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    if enabled is not None:
        matmul.allow_bf16_reduced_precision_reduction = enabled
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


def row_diagnostics(a, b, prompt_length):
    metrics = compare_rows(a, b)
    results = []
    for metric, left, right in zip(metrics, a, b):
        if metric["top1_agree"]:
            continue
        entry = {**metric, "query_position": prompt_length - 1 + metric["row"]}
        for name, values in (("cached", left), ("full", right)):
            top = values.float().topk(min(5, values.numel()))
            entry[name] = {"token_ids": top.indices.tolist(), "logits": top.values.tolist(),
                           "top2_margin": (top.values[0] - top.values[1]).item()}
        results.append(entry)
    return {"summary": summarize_rows(metrics), "disagreements": results}


def mask_summary(mask, query_index, query_position, key_count):
    """Check actual materialized masks; None denotes the backend's implicit causal handling."""
    if mask is None:
        return {"kind": "implicit", "query_position": query_position, "key_count": key_count,
                "expected_allowed": min(query_position + 1, key_count)}
    row = mask[0, 0, query_index].detach().cpu()
    allowed = row if row.dtype == torch.bool else row >= 0
    expected = torch.arange(row.numel()) <= query_position
    return {"kind": "explicit", "query_position": query_position, "key_count": row.numel(),
            "allowed": int(allowed.sum()), "matches_causal": bool(torch.equal(allowed, expected)),
            "future_allowed": int(allowed[query_position + 1:].sum())}


@contextmanager
def capture_queries(model, prompt_length, rows, cached):
    """Keep only selected query vectors, never complete sequence activations. Diagnostic use only."""
    vectors, calls, handles = {}, [], []
    state = {"step": -1, "queries": {}, "attention_calls": 0}
    original_sdpa = torch.nn.functional.scaled_dot_product_attention

    def recording_sdpa(query, key, value, *args, **kwargs):
        if state["attention_calls"] == 0 and state["queries"]:
            mask = kwargs.get("attn_mask", args[0] if args else None)
            causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
            summaries = {}
            for r, q in state["queries"].items():
                pos = prompt_length - 1 + r
                if mask is None:
                    allowed = (torch.arange(key.shape[2]) <= q if causal
                               else torch.ones(key.shape[2], dtype=torch.bool))
                    expected = torch.arange(key.shape[2]) <= pos
                    summaries[str(r)] = {"kind": "implicit", "is_causal": bool(causal),
                                         "query_count": query.shape[2], "key_count": key.shape[2],
                                         "matches_causal": bool(torch.equal(allowed, expected))}
                else:
                    summaries[str(r)] = mask_summary(mask, q, pos, key.shape[2])
            calls[-1]["sdpa_masks"] = summaries
        state["attention_calls"] += 1
        return original_sdpa(query, key, value, *args, **kwargs)

    def start(module, args, kwargs):
        state["step"] += 1
        state["attention_calls"] = 0
        ids = kwargs["input_ids"]
        cache = kwargs.get("past_key_values")
        calls.append({"input_ids": ids[0].tolist(), "cache_before": 0 if cache is None else cache.get_seq_length(),
                      "use_cache": kwargs.get("use_cache")})
        state["queries"] = ({state["step"]: ids.shape[1] - 1} if cached and state["step"] in rows else
                            {} if cached else {r: prompt_length - 1 + r for r in rows})

    def layer_start(module, args, kwargs):
        positions = kwargs["position_ids"][0]
        cache = kwargs.get("past_key_values")
        past = 0 if cache is None else cache.get_seq_length()
        calls[-1]["positions"] = positions.tolist()
        calls[-1]["masks"] = {str(r): mask_summary(kwargs.get("attention_mask"), q,
                                                       int(positions[q]), past + positions.numel())
                                for r, q in state["queries"].items()}

    def save(name):
        def hook(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            for r, query in state["queries"].items():
                vectors[(r, name)] = tensor[0, query].detach().float().cpu().flatten()
        return hook

    try:
        torch.nn.functional.scaled_dot_product_attention = recording_sdpa
        handles.append(model.register_forward_pre_hook(start, with_kwargs=True))
        handles.append(model.model.layers[0].register_forward_pre_hook(layer_start, with_kwargs=True))
        handles.append(model.model.embed_tokens.register_forward_hook(save("embedding")))
        for i, layer in enumerate(model.model.layers):
            for name in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp"):
                handles.append(getattr(layer, name).register_forward_hook(save(f"layer.{i}.{name}")))
            handles.append(layer.register_forward_hook(save(f"layer.{i}.output")))
        yield vectors, calls
    finally:
        torch.nn.functional.scaled_dot_product_attention = original_sdpa
        for handle in handles:
            handle.remove()


@torch.no_grad()
def trace_disagreements(model, prompt, continuation, rows):
    with capture_queries(model, prompt.numel(), rows, True) as (cached, cached_calls):
        cached_decode_logits(model, prompt, continuation)
    with capture_queries(model, prompt.numel(), rows, False) as (full, full_calls):
        full_prefix_logits(model, prompt, continuation)
    results = []
    for row in rows:
        comparisons = []
        for (r, name), a in cached.items():
            if r != row:
                continue
            b = full[(r, name)]
            comparisons.append({"module": name, "bitwise_equal": bool(torch.equal(a, b)),
                                "rel_l2": rel_l2(a, b), "max_abs_err": (a-b).abs().max().item()})
        first = next((c["module"] for c in comparisons if not c["bitwise_equal"]), None)
        results.append({"row": row, "first_divergence": first, "modules": comparisons})
    expected_inputs = [prompt.tolist()] + [[t] for t in continuation[:-1].tolist()]
    alignment = ([c["input_ids"] for c in cached_calls] == expected_inputs
                 and full_calls[0]["input_ids"] == prompt.tolist() + continuation[:-1].tolist())
    positions_ok = all(c["positions"] == (list(range(prompt.numel())) if i == 0 else [prompt.numel()+i-1])
                       and c["cache_before"] == (0 if i == 0 else prompt.numel()+i-1)
                       for i, c in enumerate(cached_calls))
    positions_ok &= full_calls[0]["positions"] == list(range(prompt.numel()+continuation.numel()-1))
    masks_ok = all(m.get("matches_causal", False) for c in cached_calls + full_calls
                   for m in c.get("sdpa_masks", c.get("masks", {})).values())
    return {"input_alignment_passed": alignment, "positions_and_cache_passed": positions_ok,
            "causal_masks_passed": masks_ok,
            "cached_calls": cached_calls, "full_calls": full_calls, "rows": results}
