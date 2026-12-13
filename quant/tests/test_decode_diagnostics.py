import pytest
import torch

from quant.decode_diagnostics import (bf16_reduction, capture_queries, mask_summary, row_diagnostics,
                                      trace_disagreements)
from quant.surgery import quantize_model_


def test_row_positions_top_tokens_and_margins():
    a = torch.tensor([[5., 4., 0., -1., -2.], [1., 3., 2., 0., -1.]])
    b = a.clone()
    b[1, 0] = 4
    result = row_diagnostics(a, b, 7)
    row, = result["disagreements"]
    assert row["row"] == 1 and row["query_position"] == 7
    assert row["cached"]["token_ids"][0] == 1 and row["full"]["token_ids"][0] == 0
    assert row["cached"]["top2_margin"] == 1 and row["full"]["top2_margin"] == 1
    assert row["rel_l2"] > 0


def test_masks_detect_future_access_and_blocked_history():
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))[None, None]
    assert mask_summary(mask, 2, 2, 4)["matches_causal"]
    mask[0, 0, 2, 3] = True
    assert mask_summary(mask, 2, 2, 4)["future_allowed"] == 1
    assert not mask_summary(mask, 2, 2, 4)["matches_causal"]
    assert mask_summary(None, 0, 3, 4)["kind"] == "implicit"


def test_precision_and_hooks_restored_after_exception(tiny_model):
    original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    hooks = [(m, len(m._forward_hooks), len(m._forward_pre_hooks)) for m in tiny_model.modules()]
    with pytest.raises(RuntimeError, match="abort"):
        with bf16_reduction(not original), capture_queries(tiny_model, 3, [0], True):
            assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction != original
            raise RuntimeError("abort")
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == original
    assert torch.nn.functional.scaled_dot_product_attention is original_sdpa
    assert all(len(m._forward_hooks) == a and len(m._forward_pre_hooks) == b for m, a, b in hooks)


def test_trace_checks_alignment_positions_cache_and_selected_queries(tiny_model):
    quantize_model_(tiny_model)
    tiny_model.float()
    trace = trace_disagreements(tiny_model, torch.tensor([10, 11, 12]), torch.tensor([20, 21, 22]), [0, 2])
    assert trace["input_alignment_passed"] and trace["positions_and_cache_passed"]
    assert trace["causal_masks_passed"]
    assert len(trace["cached_calls"]) == 3 and len(trace["full_calls"]) == 1
    assert [r["row"] for r in trace["rows"]] == [0, 2]
    assert len(trace["rows"][0]["modules"]) == 11


def test_matrix_holds_bf16_tokens_fixed_for_fp16_control(monkeypatch, tmp_path):
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[1] / "scripts/diagnose_bf16_decode.py"
    spec = importlib.util.spec_from_file_location("diagnose_bf16_decode", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hist = tmp_path / "hist"
    hist.mkdir()
    (hist / "independent_bfloat16.json").write_text("{}")
    monkeypatch.setattr("sys.argv", [str(path), "--out-dir", str(tmp_path), "--historical-dir", str(hist)])
    monkeypatch.setattr(module, "source_identity", lambda: {"aggregate_sha256": "test"})
    monkeypatch.setattr(module, "environment", lambda: {})
    monkeypatch.setattr(module, "load_int8_model", lambda dtype, **k: (SimpleNamespace(dtype=dtype), None))

    def workload(model, tokenizer, dtype, *args):
        token = 20 if dtype == "bfloat16" else 30
        return {"dtype": dtype, "sha256": dtype, "prompts": [
            {"id": name, "input_ids": [1, 2], "continuation": [token]*64}
            for name in ("stress_memory", "stress_notes")]}

    monkeypatch.setattr(module, "historical_workload", workload)
    observed = []

    def cached(model, prompt, continuation):
        observed.append((model.dtype, continuation.tolist()))
        return torch.arange(5).float().expand(64, -1)

    monkeypatch.setattr(module, "cached_decode_logits", cached)
    monkeypatch.setattr(module, "full_prefix_logits", lambda *a: torch.arange(5).float().expand(64, -1))
    monkeypatch.setattr(module, "trace_disagreements", lambda *a: {
        "input_alignment_passed": True, "positions_and_cache_passed": True, "causal_masks_passed": True})
    assert module.main() == 0
    assert len(observed) == 10
    assert all(ids == [20]*64 for _, ids in observed)
    assert observed[-1][0] == torch.float16
    report = json.loads((tmp_path / "bf16_diagnosis.json").read_text())
    assert len({c["workload_sha256"] for c in report["configurations"]}) == 1
