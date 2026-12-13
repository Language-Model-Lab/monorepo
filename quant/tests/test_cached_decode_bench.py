import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from quant.bench.e2e import teacher_forced_run
from quant.bench.cached_decode import finite_run, summarize_runs


class RecordingModel:
    device = torch.device("cpu")

    def __init__(self, events):
        self.events, self.calls = events, []

    def __call__(self, input_ids, use_cache, past_key_values=None, **kwargs):
        self.events.append("model")
        cache = SimpleNamespace(length=(0 if past_key_values is None else past_key_values.length) + input_ids.numel())
        self.calls.append((input_ids.clone(), past_key_values, cache))
        return SimpleNamespace(past_key_values=cache)


def test_teacher_forcing_fresh_cache_phase_boundaries_and_denominator(monkeypatch):
    order = []

    class Event:
        def record(self):
            order.append("event")

        def elapsed_time(self, other):
            return 2.0

    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: Event())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: order.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args: 123)
    ticks = iter([0., .002, .003, .009, .010, .012, .013, .019])
    monkeypatch.setattr("quant.bench.e2e.time.perf_counter", lambda: next(ticks))
    model = RecordingModel(order)
    for _ in range(2):
        run = teacher_forced_run(model, torch.tensor([10, 11]), torch.tensor([20, 21, 22, 23]))
        assert run["decode_steps"] == 3
        assert run["decode_ms_per_step"] == pytest.approx(2)
        assert run["decode_tok_s"] == pytest.approx(500)
        assert run["peak_allocated_bytes"] == 123
    assert [c[0].tolist() for c in model.calls[:4]] == [[[10, 11]], [[20]], [[21]], [[22]]]
    assert model.calls[0][1] is None and model.calls[4][1] is None
    assert model.calls[2][1] is model.calls[1][2]
    # Ignore four event priming records and inspect the two measured phases.
    assert order[:16] == ["event"]*4 + ["sync", "event", "model", "event", "sync", "event",
                                        "model", "model", "model", "event", "sync", "event"]


def run_result():
    return {"prefill_wall_ms": 10., "prefill_cuda_ms": 9., "decode_wall_ms": 30., "decode_cuda_ms": 29.,
            "decode_ms_per_step": 10., "decode_tok_s": 100., "decode_steps": 3,
            "peak_allocated_bytes": 123, "t0": 0., "t1": 1.}


@pytest.mark.parametrize("bad", [0., -1., float("nan"), float("inf")])
def test_invalid_phase_times_rejected(bad):
    run = run_result()
    run["prefill_cuda_ms"] = bad
    assert not finite_run(run)


@pytest.mark.parametrize("failure", [None, "preflight", "unstable", "nonfinite", "source"])
def test_cli_failclosed_rotation_and_stale_reports(monkeypatch, tmp_path, failure):
    path = Path(__file__).resolve().parents[1] / "scripts/bench_cached_decode.py"
    spec = importlib.util.spec_from_file_location("bench_cached_decode", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr("sys.argv", [str(path), "--runs", "2", "--warmup", "0", "--max-attempts", "2",
                                     "--out-dir", str(tmp_path)])
    identities = iter([{"aggregate_sha256": "one"}])
    monkeypatch.setattr(module, "source_identity", lambda: next(identities, {
        "aggregate_sha256": "two" if failure == "source" else "one"}))
    monkeypatch.setattr(module, "environment", lambda: {})
    monkeypatch.setattr(module, "load_int8_model", lambda *a, **k: (SimpleNamespace(device="cpu"), None))
    workload = {"sha256": "workload", "revision": "revision", "tokens": 64,
                "prompts": [{"id": "test", "input_ids": [1, 2], "continuation": list(range(64))}]}
    monkeypatch.setattr(module, "load_or_create_workload", lambda *a, **k: workload)
    monkeypatch.setattr(module, "preflight", lambda *a: {"passed": failure != "preflight", "checks": {}})
    order = []
    monkeypatch.setattr(module, "set_backend_", lambda m, b: order.append(b))
    run = run_result()
    if failure == "nonfinite":
        run["decode_wall_ms"] = float("nan")
    monkeypatch.setattr(module, "teacher_forced_run", lambda *a: run.copy())

    class Sampler:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def samples(self): return []
        def wait_until(self, *a): pass

    monkeypatch.setattr(module, "TelemetrySampler", Sampler)
    monkeypatch.setattr(module, "stability", lambda *a: {"n_samples": 2, "sm_spread": .5 if failure == "unstable" else 0})
    # A prior success must never survive a failed rerun.
    (tmp_path / "cached_decode_float16.json").write_text('{"valid":true}')
    (tmp_path / "cached_decode_float16.csv").write_text("stale headline")
    code = module.main()
    result = json.loads((tmp_path / "cached_decode_float16.json").read_text())
    assert (code == 0) == (failure is None)
    assert result["valid"] == (failure is None)
    if failure:
        assert result["summary"] == [] and result["headline"] is None
        assert "stale" not in (tmp_path / "cached_decode_float16.csv").read_text()
    else:
        assert order[-6:] == ["reference", "cuda", "cuda_v1", "cuda", "cuda_v1", "reference"]
        assert len(result["summary"]) == 3


def test_summary_requires_all_requested_runs():
    workload = {"tokens": 4, "prompts": [{"id": "test", "input_ids": [1]}]}
    with pytest.raises(ValueError, match="insufficient"):
        summarize_runs([], workload, ["reference"], 1)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("backend", ["reference", "cuda", "cuda_v1"])
@torch.no_grad()
def test_tiny_model_fixed_preflight_and_timed_dispatch(tiny_model, dtype, backend):
    from quant.bench.cached_decode import preflight
    from quant.decode_validation import kernel_call_counter, coverage_check
    from quant.quantized_linear import QuantizedLinear
    from quant.surgery import quantize_model_, set_backend_

    model = tiny_model.cuda()
    quantize_model_(model)
    model.to(dtype)
    workload = {"tokens": 4, "prompts": [{"input_ids": [10, 11, 12, 13, 14], "continuation": [20, 21, 22, 23]}]}
    report = preflight(model, workload, backend, dtype)
    assert report["passed"], report
    set_backend_(model, backend)
    with kernel_call_counter(model) as counts:
        run = teacher_forced_run(model, torch.tensor(workload["prompts"][0]["input_ids"], device="cuda"),
                                 torch.tensor(workload["prompts"][0]["continuation"], device="cuda"))
    paths = [name for name, m in model.named_modules() if isinstance(m, QuantizedLinear)]
    assert (coverage_check(counts, paths, 3)["passed"] if backend != "reference" else not counts)
    assert finite_run(run) and run["decode_steps"] == 3
