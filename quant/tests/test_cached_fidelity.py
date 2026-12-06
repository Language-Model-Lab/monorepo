import json
from types import SimpleNamespace

import pytest
import torch

from quant import gemv
from quant.cached_fidelity import (CACHED, FULL, PAIRS, cached_window, check_dispatch, count_variants,
                                   evaluate_window, load_windows, pair_id, save_window, score_logits,
                                   summarize, windows)
from quant.decode_validation import _qweight_paths
from quant.precision import ieee_fp32_matmul
from quant.surgery import quantize_model_


def test_windows_align_every_target_and_match_historical_counts():
    plan = list(windows(20, ctx=8, stride=5))
    assert [(w.begin, w.end, w.first_target, w.prefill) for w in plan] == [
        (0, 8, 1, 1), (5, 13, 8, 3), (10, 18, 13, 3), (15, 20, 18, 3)]
    assert [i for w in plan for i in range(w.first_target, w.end)] == list(range(1, 20))
    assert [w.single_token_calls for w in plan] == [7, 4, 4, 1]
    full = list(windows(299078))
    assert len(full) == 584 and sum(w.scored for w in full) == 299077
    assert sum(w.single_token_calls for w in full) * 196 == 58504824


class RecordingModel:
    def __init__(self):
        self.sizes = []
        self.starts = 0

    def __call__(self, input_ids, *, use_cache, logits_to_keep, past_key_values=None):
        assert use_cache and logits_to_keep == 1
        if past_key_values is None:
            self.starts += 1
            past_key_values = torch.empty(1, 0, dtype=torch.int64)
        self.sizes.append(input_ids.shape[1])
        prefix = torch.cat((past_key_values, input_ids), dim=1)
        return SimpleNamespace(logits=prefix.sum(1).view(1, 1, 1).float(), past_key_values=prefix)


def test_cached_window_fresh_cache_feed_and_partial_alignment():
    ids = torch.arange(10, 30)
    model = RecordingModel()
    plan = list(windows(len(ids), ctx=8, stride=5))
    for w in plan:
        scores = cached_window(model, ids[w.begin:w.end], w.prefill).flatten()
        expected = torch.stack([ids[w.begin:i].sum() for i in range(w.first_target, w.end)]).float()
        torch.testing.assert_close(scores, expected)
    assert model.starts == 4
    assert model.sizes == [1] * 7 + [3, 1, 1, 1, 1] * 2 + [3, 1]


def test_chunked_likelihood_and_pairwise_metrics_against_direct_computation():
    a = torch.tensor([[1., 2., 3.], [3., 0., 2.], [2., 1., 0.]])
    b = a.flip((0,)).contiguous()
    targets = torch.tensor([2, 0, 1])
    models, vs = score_logits({"a": a, "b": b}, targets, (("a", "b"),), chunk_rows=2)
    ap, bp = a.log_softmax(-1), b.log_softmax(-1)
    assert models["a"]["nll_sum"] == pytest.approx(torch.nn.functional.cross_entropy(a, targets, reduction="sum"))
    d = vs["b_vs_a"]
    assert d["kl_sum"] == pytest.approx((ap.exp() * (ap-bp)).sum().item())
    assert d["top1_count"] == 1
    assert d["abs_logit_diff_sum"] == (a-b).abs().sum()
    bad = b.clone()
    bad[2, 2] = float("nan")  # This logit is not the target.
    with pytest.raises(ValueError, match="non-finite"):
        score_logits({"a": a, "b": bad}, targets, (("a", "b"),), chunk_rows=2)


def test_mixed_kernel_versions_missing_calls_and_hook_restoration(tiny_model, monkeypatch):
    quantize_model_(tiny_model)
    p = next(p for p in tiny_model.modules() if hasattr(p, "qweight"))
    monkeypatch.setattr(gemv, "int8_gemv_v1", lambda *args: 17)
    original = gemv.int8_gemv_v1
    with pytest.raises(RuntimeError, match="stop"):
        with count_variants(tiny_model) as counts:
            assert gemv.int8_gemv_v1(None, p.qweight, p.scales) == 17
            name = _qweight_paths(tiny_model)[p.qweight.data_ptr()]
            assert check_dispatch(counts, [name], 1)["v1"] == 1
            with pytest.raises(ValueError, match="incorrect kernel"):
                check_dispatch(counts, [name], 2)
            counts["int8_gemv"][name] += 1
            with pytest.raises(ValueError, match="incorrect kernel"):
                check_dispatch(counts, [name], 1)
            raise RuntimeError("stop")
    assert gemv.int8_gemv_v1 is original


def test_checkpoints_resume_only_with_matching_identity_and_complete_coverage(tmp_path):
    plan = list(windows(20, ctx=8, stride=5))
    window = plan[0]
    identity = {"source": {"root": "/old/checkout", "aggregate_sha256": "snapshot"},
                "model": "revision", "policy": "ieee"}
    zero = {"v0": 0, "v1": 0, "v1_paths": 0, "v1_calls_per_path": 0}
    one = {"v0": 0, "v1": 7, "v1_paths": 1, "v1_calls_per_path": 7}
    metrics = {"scored": window.scored,
               "coverage": {**dict.fromkeys((*CACHED, *FULL), zero), "int8_v1": one},
               "models": {name: {"nll_sum": 7.} for name in (*CACHED, *FULL)},
               "comparisons": {pair_id(a, b): {"kl_sum": 0., "kl_max": 0., "top1_count": 7,
                                              "abs_logit_diff_sum": 0., "max_abs_logit_diff": 0.}
                               for a, b in PAIRS}}
    saved = save_window(tmp_path, 0, window, identity, metrics)
    assert load_windows(tmp_path, plan, identity, ["proj"]) == [saved]
    assert load_windows(tmp_path, plan, {**identity, "source": {"aggregate_sha256": "snapshot"}}, ["proj"]) == [saved]
    with pytest.raises(ValueError, match="incompatible"):
        load_windows(tmp_path, plan, {**identity, "source": {"aggregate_sha256": "drift"}}, ["proj"])
    assert summarize([saved], 32)["v1_calls"] == 7
    with pytest.raises(ValueError, match="incompatible"):
        load_windows(tmp_path, plan, {**identity, "policy": "tf32"}, ["proj"])
    path = tmp_path / "0000.json"
    document = json.loads(path.read_text())
    path.write_text(json.dumps({**document, "scored": 6}))
    with pytest.raises(ValueError, match="invalid"):
        load_windows(tmp_path, plan, identity, ["proj"])
    path.rename(tmp_path / "0001.json")
    with pytest.raises(ValueError, match="noncontiguous"):
        load_windows(tmp_path, plan, identity, ["proj"])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_real_tiny_cached_dispatch_and_multi_token_controls(tiny_model):
    import copy

    fp = tiny_model.cuda()
    q = copy.deepcopy(fp)
    quantize_model_(q)
    fp.half()
    q.half()
    ids = torch.tensor([10, 11, 21, 31, 41, 51, 61, 71, 81], device="cuda")
    paths = sorted(_qweight_paths(q).values())
    plan = list(windows(len(ids), ctx=5, stride=3))
    with ieee_fp32_matmul():
        for w in plan:
            r = evaluate_window(fp, q, ids, w, paths)
            assert r["coverage"]["int8_v1"]["v1"] == 14 * w.single_token_calls
            for name in ("fp16", "fp16_full", "int8_ref", "int8_ref_full"):
                assert not r["coverage"][name]["v1"]
            assert r["comparisons"]["int8_v1_vs_int8_ref"]["max_abs_logit_diff"] < .005
