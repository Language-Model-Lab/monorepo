import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

from quant.attention import gqa_decode_attention
from quant.graph_decode import AblationMasks, StaticDecode
from quant.prefill import fp16_prefill_scratch
from quant.quantized_linear import QuantizedLinear
from quant.surgery import quantize_model_


pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


@pytest.mark.parametrize("backend", ["fp16", "cuda_v1"])
def test_replayed_ablation_masks_and_cache_reset(tiny_model, backend):
    model = tiny_model.cuda()
    if backend != "fp16":
        quantize_model_(model, backend=backend)
    model.half()
    model.config._attn_implementation = "sdpa"
    masks = AblationMasks(model)
    eager = StaticDecode(model, 12, masks=masks)
    graph = StaticDecode(model, 12, masks=masks, capture=True)
    prompt = torch.tensor([1, 2, 3, 4, 5], device="cuda")
    tokens = torch.tensor([6, 7, 8], device="cuda")

    def run(session, ids=prompt):
        return torch.cat([session.prefill(ids)[0]] + [session.step(t)[0].clone() for t in tokens])

    baseline = run(graph)
    torch.testing.assert_close(baseline, run(StaticDecode(model, 12)), atol=0, rtol=0)
    for kind in ("head", "kv", "mlp"):
        masks.reset()
        masks.set(kind, 0, [0])
        actual = run(graph)
        torch.testing.assert_close(actual, run(eager), atol=1e-3, rtol=1e-3)
        assert not torch.equal(actual, baseline), kind
        if kind == "kv":
            masks.reset()
            masks.set("head", 0, [0, 1])
            torch.testing.assert_close(actual, run(graph), atol=1e-3, rtol=1e-3)
    masks.reset()
    torch.testing.assert_close(run(graph, prompt[:3]), run(eager, prompt[:3]), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(run(graph), baseline, atol=0, rtol=0)

    handle = model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda _, args: args)
    try:
        with pytest.raises(RuntimeError, match="external forward hooks"):
            graph.prefill(prompt)
        run(eager)
    finally:
        handle.remove()


@pytest.mark.parametrize("backend", ["cuda", "cuda_v1"])
def test_scratch_prefill_is_shared_and_preserves_decode(backend):
    first = QuantizedLinear.from_linear(torch.nn.Linear(33, 17, device="cuda"), backend).half()
    second = QuantizedLinear.from_linear(torch.nn.Linear(17, 11, device="cuda"), backend).half()
    model = torch.nn.Sequential(first, second)
    prompt = torch.randn(1, 4, 33, device="cuda", dtype=torch.float16)
    token = prompt[:, :1]
    baseline = model(token)
    with fp16_prefill_scratch(model) as scratch:
        assert scratch.numel() == 33 * 17
        assert first._prefill_scratch[0] is second._prefill_scratch[0]
        expected = prompt
        for layer in model:
            weight = (layer.qweight.float() * layer.scales[:, None]).half()
            expected = F.linear(expected, weight, layer.bias)
        torch.testing.assert_close(model(prompt), expected, atol=0, rtol=0)
        torch.testing.assert_close(model(token), baseline, atol=0, rtol=0)
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="different CUDA stream"):
            model(prompt)
    assert first._prefill_scratch is None and second._prefill_scratch is None


def test_single_token_prompt_matches_eager(tiny_model):
    model = tiny_model.cuda()
    quantize_model_(model, backend="cuda_v1")
    model.half()
    model.config._attn_implementation = "sdpa"
    prompt = torch.tensor([4], device="cuda")
    tokens = torch.tensor([6, 7, 8], device="cuda")
    eager = StaticDecode(model, 8)
    graph = StaticDecode(model, 8, capture=True)

    with torch.inference_mode():
        out_dyn = model(prompt[None], use_cache=True, logits_to_keep=1)
        dyn_rows = [out_dyn.logits[0, -1].clone()]
        past = out_dyn.past_key_values
        for tok in tokens:
            out_dyn = model(tok.view(1, 1), use_cache=True, past_key_values=past, logits_to_keep=1)
            dyn_rows.append(out_dyn.logits[0, -1].clone())
            past = out_dyn.past_key_values
        expected = torch.stack(dyn_rows)

    def run(session):
        return torch.cat([session.prefill(prompt)[0]] + [session.step(t)[0].clone() for t in tokens])

    actual_eager = run(eager)
    actual_graph = run(graph)
    torch.testing.assert_close(actual_graph, actual_eager, atol=0, rtol=0)
    torch.testing.assert_close(actual_graph, expected, atol=2e-3, rtol=2e-3)


@torch.inference_mode()
def test_interleaved_static_sessions_and_ordinary_sdpa(tiny_model):
    model = tiny_model.cuda().half()
    model.set_attn_implementation("sdpa")
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    first = StaticDecode(model, 8)
    second = StaticDecode(model, 8)
    prompt = torch.arange(1, 8, device="cuda")
    token = prompt[:1]

    first.prefill(prompt[:1])
    second.prefill(prompt[:4])
    expected_first = first.step(token)
    expected_second = second.step(token)
    first.prefill(prompt[:1])
    second.prefill(prompt[:4])

    # The ordinary forward reaches the same KV shape as the static caches.
    dynamic = model(prompt[None], use_cache=True)
    expected_dynamic = model(token[None], past_key_values=dynamic.past_key_values, use_cache=True).logits
    dynamic = model(prompt[None], use_cache=True)
    interleaved = []

    def overlap(_, args, kwargs):
        assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa
        if kwargs.get("past_key_values") is first.cache:
            interleaved.append(second.step(token))
            interleaved.append(model(token[None], past_key_values=dynamic.past_key_values, use_cache=True).logits)

    with model.register_forward_pre_hook(overlap, with_kwargs=True):
        torch.testing.assert_close(first.step(token), expected_first, atol=0, rtol=0)
    actual_second, actual_dynamic = interleaved
    torch.testing.assert_close(actual_second, expected_second, atol=0, rtol=0)
    torch.testing.assert_close(actual_dynamic, expected_dynamic, atol=0, rtol=0)
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(4, 4, 65, 32), (4, 2, 65, 64), (16, 8, 513, 128), (8, 2, 65, 256)])
def test_gqa_decode_attention_matches_sdpa_and_ignores_poisoned_tail(dtype, shape):
    torch.manual_seed(0)
    h_q, h_kv, capacity, head_dim = shape
    k_base = torch.randn(1, h_kv, capacity, head_dim, device="cuda", dtype=dtype)
    v_base = torch.randn(1, h_kv, capacity, head_dim, device="cuda", dtype=dtype)
    live_len = torch.tensor([1], device="cuda", dtype=torch.int64)
    tol = 2e-3 if dtype == torch.float16 else 2e-2
    lengths = (1, 7, 15, 16, 17, 31, 32, 33, 64, capacity - 1, capacity)
    for length in dict.fromkeys(lengths):
        k = k_base.clone()
        v = v_base.clone()
        k[:, :, length:, :] = float("nan")
        v[:, :, length:, :] = float("nan")
        q = torch.randn(1, 1, h_q, head_dim, device="cuda", dtype=dtype).transpose(1, 2)
        live_len.fill_(length)
        actual = gqa_decode_attention(q, k, v, live_len)
        expected = F.scaled_dot_product_attention(
            q.float(), k[:, :, :length, :].float(), v[:, :, :length, :].float(), enable_gqa=True
        ).transpose(1, 2).to(dtype)
        assert torch.isfinite(actual).all()
        rel = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert rel.item() < tol


@pytest.mark.parametrize("operand", [0, 1, 2])
def test_gqa_decode_rejects_misaligned_contiguous_inputs(operand):
    shapes = ((1, 16, 1, 128), (1, 8, 32, 128), (1, 8, 32, 128))
    inputs = [torch.zeros(shape, device="cuda", dtype=torch.float16) for shape in shapes]
    size = inputs[operand].numel()
    offset = torch.empty(size + 1, device="cuda", dtype=torch.float16)[1:]
    inputs[operand] = offset.view(shapes[operand])
    assert inputs[operand].is_contiguous()
    with pytest.raises(RuntimeError, match="aligned to 16 bytes"):
        gqa_decode_attention(*inputs, torch.tensor(1, device="cuda"))


@pytest.mark.parametrize("shape, message", [
    ((1, 8, 32, 64), "cache head dimension must match q"),
    ((1, 8, 0, 128), "cache capacity must be positive"),
])
def test_gqa_decode_rejects_invalid_cache_shape(shape, message):
    q = torch.zeros(1, 16, 1, 128, device="cuda", dtype=torch.float16)
    cache = q.new_empty(shape)
    with pytest.raises(RuntimeError, match=message):
        gqa_decode_attention(q, cache, cache.clone(), torch.tensor(1, device="cuda"))


def test_scaled_mask_multiplication_matches_eager_scalar(tiny_model):
    model = tiny_model.cuda().half()
    masks = AblationMasks(model)
    projection = model.model.layers[0].self_attn.o_proj
    inputs = torch.randn((2, projection.in_features), device=model.device, dtype=model.dtype)
    baseline = projection(inputs)
    for scale in (0, 1, 0.1, -0.3, 1.25, 1e-4, 1e-6):
        masks.set("head", 0, [0], scale=scale)
        expected = inputs.clone()
        expected[..., :masks.head_dim] *= scale
        with masks.apply():
            actual = projection(inputs)
        assert torch.equal(actual, projection(expected))
    masks.set("head", 0, [0], enabled=True)
    with masks.apply():
        assert torch.equal(projection(inputs), baseline)
