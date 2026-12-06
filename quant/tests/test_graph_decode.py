import pytest
import torch
import torch.nn.functional as F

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
