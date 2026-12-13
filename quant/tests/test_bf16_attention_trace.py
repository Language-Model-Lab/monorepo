import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3 import modeling_qwen3

from quant.bf16_attention_trace import (capture_attention, capture_run, causal_row, compare_traces,
                                      fp32_attention, replay_shapes)
from quant.precision import ieee_fp32_matmul, matmul_policy


def test_fp32_oracle_grouped_heads_and_equivalent_causal_shapes():
    torch.manual_seed(3)
    q = torch.randn(1, 4, 8, 4)
    k, v = torch.randn(2, 1, 2, 8, 4)
    pos = 5
    expected = F.scaled_dot_product_attention(q, k, v, enable_gqa=True, is_causal=True)
    torch.testing.assert_close(fp32_attention(q[:, :, pos:pos+1], k[:, :, :pos+1], v[:, :, :pos+1]),
                               expected[:, :, pos:pos+1])
    canonical = dict(q=q, k=k, v=v, query=pos, scale=None, enable_gqa=True)
    short = dict(q=q[:, :, pos:pos+1], k=k[:, :, :pos+1], v=v[:, :, :pos+1],
                 query=0, scale=None, enable_gqa=True)
    d = replay_shapes(canonical, short, pos)
    assert all(s["max_abs_err"] < 1e-6 for s in d.values())
    causal_row(None, True, pos, pos, 8, q.device)
    with pytest.raises(ValueError, match="causal prefix"):
        causal_row(None, False, pos, pos, 8, q.device)


def test_hooks_and_precision_restore_on_error(tiny_model):
    sdpa = F.scaled_dot_product_attention
    rope = modeling_qwen3.apply_rotary_pos_emb
    hooks = {m: (len(m._forward_hooks), len(m._forward_pre_hooks)) for m in tiny_model.modules()}
    policy = matmul_policy()
    with pytest.raises(RuntimeError, match="failure"):
        with ieee_fp32_matmul(), capture_attention(tiny_model, 5):
            assert F.scaled_dot_product_attention is not sdpa
            assert modeling_qwen3.apply_rotary_pos_emb is not rope
            raise RuntimeError("failure")
    assert F.scaled_dot_product_attention is sdpa
    assert modeling_qwen3.apply_rotary_pos_emb is rope
    assert matmul_policy() == policy
    assert hooks == {m: (len(m._forward_hooks), len(m._forward_pre_hooks)) for m in tiny_model.modules()}


def test_real_tiny_replay_collects_visible_keys_and_aligned_selected_query(tiny_model):
    model = tiny_model.float()
    model.config._attn_implementation = "sdpa"
    prompt = torch.tensor([1, 2, 3, 4, 5])
    continuation = torch.tensor([6, 7, 8, 9])
    with ieee_fp32_matmul():
        cached = capture_run(model, prompt, continuation, 2, cached=True)
        full = capture_run(model, prompt, continuation, 2, cached=False, suffix=1, historical_full=True)
        trace = compare_traces(cached, full, 6)
    assert trace["logits"]["rel_l2"] < 1e-5
    for index in range(2):
        assert cached["stages"][(index, "k_proj")].shape[1] == 7
        assert full["stages"][(index, "k_proj")].shape[1] == 7
        assert cached["stages"][(index, "rope_k")].shape[-2] == 7
        assert trace["layers"][index]["causal_visibility_verified"]
