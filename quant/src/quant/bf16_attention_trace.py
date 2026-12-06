"""Scoped Qwen3 attention tracing and numerical controls for K3-005."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
import math
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.qwen3 import modeling_qwen3

from quant.decode_diagnostics import row_diagnostics
from quant.decode_validation import compare_rows


def tensor_difference(a, b, sequence_dim=None):
    if a.shape != b.shape:
        raise ValueError(f"cannot align {tuple(a.shape)} and {tuple(b.shape)}")
    a32, b32 = a.float(), b.float()
    delta = a32 - b32
    norm = float(b32.norm())
    absolute = float(delta.abs().max())
    relative = float(delta.norm()) / norm if norm else (0.0 if absolute == 0 else math.inf)
    if not all(math.isfinite(x) for x in (absolute, relative)):
        raise ValueError("non-finite attention trace error")
    result = {"bitwise_equal": bool(torch.equal(a, b)), "max_abs_err": absolute, "rel_l2": relative}
    if sequence_dim is not None:
        changed = (a != b).movedim(sequence_dim, 0).flatten(1).any(1).nonzero().flatten().tolist()
        result.update(changed_positions=len(changed), first_changed_position=changed[0] if changed else None)
    return result


def tensor_layout(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()), "dtype": str(tensor.dtype)}


def causal_row(mask, causal, query, position, key_count, device):
    expected = torch.arange(key_count, device=device) <= position
    if mask is None:
        actual = (torch.arange(key_count, device=device) <= query if causal
                  else torch.ones_like(expected))
    else:
        row = mask[..., query if mask.shape[-2] > 1 else 0, :]
        actual = row if row.dtype == torch.bool else row == 0
        if row.dtype != torch.bool and not torch.all((row == 0) | (row <= torch.finfo(row.dtype).min)):
            raise ValueError("unexpected non-causal additive bias in SDPA")
    if not torch.all(actual == expected):
        raise ValueError("traced SDPA query does not see exactly its causal prefix")


@contextmanager
def capture_attention(model, position, layer_indices=(0, 1)):
    """Capture the selected query and the K/V prefix, only for the requested decoder layers."""
    stages, layouts, attention = defaultdict(list), {}, {}
    state = {"begin": 0, "end": 0, "layer": None}
    original_sdpa = F.scaled_dot_product_attention
    original_rope = modeling_qwen3.apply_rotary_pos_emb

    def start(_module, _args, kwargs):
        cache = kwargs.get("past_key_values")
        state["begin"] = cache.get_seq_length() if cache is not None else 0
        state["end"] = state["begin"] + kwargs["input_ids"].shape[-1]

    def save(name, tensor, seq_dim, all_visible=False):
        begin = state["begin"]
        length = min(position + 1, state["end"]) - begin
        if length <= 0 or (not all_visible and position >= state["end"]):
            return
        key = (state["layer"], name)
        layouts.setdefault(key, [])
        layout = tensor_layout(tensor)
        if layout not in layouts[key]:
            layouts[key].append(layout)
        selected = (tensor.narrow(seq_dim, 0, length) if all_visible
                    else tensor.narrow(seq_dim, position - begin, 1))
        stages[key].append((seq_dim, selected.detach().clone()))

    def hook(name, all_visible=False):
        def record(_module, _args, result):
            save(name, result, 1, all_visible)
        return record

    def rope(*args, **kwargs):
        q, k = original_rope(*args, **kwargs)
        if state["layer"] is not None:
            save("rope_q", q, 2)
            save("rope_k", k, 2, True)
        return q, k

    def sdpa(q, k, v, **kwargs):
        result = original_sdpa(q, k, v, **kwargs)
        layer = state["layer"]
        if layer is not None and state["begin"] <= position < state["end"]:
            query = position - state["begin"]
            causal_row(kwargs.get("attn_mask"), kwargs.get("is_causal", False), query,
                       position, k.shape[-2], q.device)
            if kwargs.get("dropout_p", 0.0) != 0.0:
                raise ValueError("attention trace requires dropout disabled")
            for name, tensor in (("sdpa_q", q), ("sdpa_k", k), ("sdpa_v", v), ("sdpa_output", result)):
                layouts[(layer, name)] = [tensor_layout(tensor)]
            attention[layer] = {"q": q.detach(), "k": k.detach(), "v": v.detach(),
                                "output": result[..., query:query+1, :].detach().clone(),
                                "query": query, "scale": kwargs.get("scale"),
                                "enable_gqa": kwargs.get("enable_gqa", False)}
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", sdpa))
        stack.enter_context(patch.object(modeling_qwen3, "apply_rotary_pos_emb", rope))

        def register(handle):
            stack.callback(handle.remove)

        register(model.register_forward_pre_hook(start, with_kwargs=True))
        for index in layer_indices:
            attn = model.model.layers[index].self_attn
            register(attn.register_forward_pre_hook(
                lambda *_args, index=index: state.update(layer=index)))
            register(attn.register_forward_hook(lambda *_: state.update(layer=None)))
            for name in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"):
                register(getattr(attn, name).register_forward_hook(
                    hook(name, all_visible=name in ("k_proj", "v_proj", "k_norm"))))
        yield stages, layouts, attention


@torch.no_grad()
def capture_run(model, prompt, continuation, row, *, cached, suffix=0, create_cache=False, historical_full=False):
    position = prompt.numel() + row - 1
    prompt = prompt.to(model.device)
    continuation = continuation.to(model.device)
    with capture_attention(model, position) as (stages, layouts, attention):
        if cached:
            out = model(input_ids=prompt[None], use_cache=True, logits_to_keep=1)
            for i in range(row):
                out = model(input_ids=continuation[i:i+1][None], past_key_values=out.past_key_values,
                            use_cache=True, logits_to_keep=1)
            logits = out.logits[0, -1]
        else:
            if row + suffix > continuation.numel() - 1:
                raise ValueError("requested suffix extends beyond the replay workload")
            ids = torch.cat((prompt, continuation[:row + suffix]))
            keep = 0 if historical_full else torch.tensor([position], device=ids.device)
            out = model(input_ids=ids[None], use_cache=create_cache, logits_to_keep=keep)
            logits = out.logits[0, position if historical_full else 0].clone()
    expected_layers = {0, 1}
    if set(attention) != expected_layers:
        raise ValueError("missing SDPA trace")
    combined = {key: torch.cat([value for _, value in parts], dim=parts[0][0])
                for key, parts in stages.items()}
    return {"stages": combined, "layouts": layouts, "attention": attention, "logits": logits}


def fp32_attention(query, key, value, scale=None):
    """Single selected query over exactly its visible K/V prefix."""
    group = query.size(1) // key.size(1)
    if group * key.size(1) != query.size(1):
        raise ValueError("incompatible query and key head groups")
    q = query.float()
    k = key.float().repeat_interleave(group, dim=1)
    v = value.float().repeat_interleave(group, dim=1)
    scale = scale if scale is not None else query.size(-1) ** -0.5
    return ((q @ k.transpose(-2, -1)) * scale).softmax(-1) @ v


def selected(tensor, query):
    return tensor[..., query:query+1, :]


def replay_shapes(canonical, other, position):
    """Use one set of Q/K/V values in both input shapes and check the resulting selected output."""
    q, k, v = (canonical[key] for key in ("q", "k", "v"))
    s = canonical["query"]
    shared_q = selected(q, s)
    shared_k, shared_v = k[..., :position+1, :], v[..., :position+1, :]
    if canonical["enable_gqa"] != other["enable_gqa"] or canonical["scale"] != other["scale"]:
        # Expand grouped K/V uniformly so the replay changes shape only.
        groups = q.size(1) // k.size(1)
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        shared_k, shared_v = k[..., :position+1, :], v[..., :position+1, :]
        gqa = False
    else:
        gqa = canonical["enable_gqa"]
    kwargs = {"scale": canonical["scale"], "enable_gqa": gqa}
    canonical_output = selected(F.scaled_dot_product_attention(q, k, v, is_causal=True, **kwargs), s)
    other_length = other["q"].size(-2)
    if other_length == 1:
        replay_out = F.scaled_dot_product_attention(shared_q, shared_k, shared_v, **kwargs)
    else:
        replay_out = selected(F.scaled_dot_product_attention(q[..., :other_length, :],
                              k[..., :other["k"].size(-2), :], v[..., :other["v"].size(-2), :],
                              is_causal=True, **kwargs), other["query"])
    oracle = fp32_attention(shared_q, shared_k, shared_v, canonical["scale"])
    return {"identical_input_shape_replay": tensor_difference(replay_out, canonical_output),
            "short_shape_vs_fp32": tensor_difference(replay_out, oracle),
            "long_shape_vs_fp32": tensor_difference(canonical_output, oracle)}


def compare_traces(left, right, position):
    rows = compare_rows(left["logits"][None], right["logits"][None])
    disagreement = row_diagnostics(left["logits"][None], right["logits"][None], position + 1)
    if set(left["stages"]) != set(right["stages"]):
        raise ValueError("attention instrumentation missed a stage")
    reports = []
    for index, a in left["attention"].items():
        b = right["attention"][index]
        summaries = {}
        for key, tensor in left["stages"].items():
            layer, stage = key
            if layer == index:
                seq_dim = {"k_proj": 1, "v_proj": 1, "k_norm": 1, "rope_k": 2}.get(stage)
                summaries[stage] = {**tensor_difference(tensor, right["stages"][key], seq_dim),
                                    "cached_or_prefix_layouts": left["layouts"][key],
                                    "full_or_suffix_layouts": right["layouts"][key]}
        for name in ("q", "k", "v", "output"):
            x, y = a[name], b[name]
            if name == "q":
                x, y = selected(x, a["query"]), selected(y, b["query"])
            elif name in ("k", "v"):
                x, y = x[..., :position+1, :], y[..., :position+1, :]
                heads = max(x.size(1), y.size(1))
                x, y = x.repeat_interleave(heads//x.size(1), dim=1), y.repeat_interleave(heads//y.size(1), dim=1)
            key = (index, f"sdpa_{name}")
            summaries[key[1]] = {**tensor_difference(x, y, 2 if name in ("k", "v") else None),
                                 "cached_or_prefix_layouts": left["layouts"][key],
                                 "full_or_suffix_layouts": right["layouts"][key]}
        reports.append({"layer": index, "stages": summaries, "causal_visibility_verified": True,
                        "controls": replay_shapes(b, a, position)})
    return {"query_position": position, "logits": rows[0], "disagreements": disagreement["disagreements"],
            "layers": reports}
