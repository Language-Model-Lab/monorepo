"""Exercise CLI failure paths without CUDA; rejected measurements must never publish a headline."""

import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path

import pytest

from quant.bench.runner import accepted_attempt


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attempt(accepted=True, times=None):
    return {"accepted": accepted, "times_ms": [0.01, 0.02] if times is None else times,
            "attempt": 0, "block_s": 1, "stability": {}}


@pytest.mark.parametrize("attempts", [[], [attempt(False)], [attempt(times=[])],
                                     [attempt(times=[float("nan")])], [attempt(times=[0])]])
def test_rejected_or_invalid_times_cannot_be_selected(attempts):
    with pytest.raises(ValueError, match="no accepted"):
        accepted_attempt(attempts)


@pytest.mark.parametrize("rejected", ["linear", "matched_read", "neither", "peak"])
def test_linear_cli_validity_and_exit_status(monkeypatch, tmp_path, rejected):
    module = script("bench_linear")
    peak = tmp_path / "peak.json"
    peak.write_text(json.dumps({"valid": rejected != "peak", "environment": {"gpu_uuid": "test"},
                                "headline": {"peak_read_gbs": 100}}))
    monkeypatch.setattr("sys.argv", ["bench_linear", "--out-dir", str(tmp_path), "--peak-file", str(peak)])
    monkeypatch.setattr(module, "environment", lambda: {"gpu_uuid": "test", "l2_bytes": 1,
                                                       "gpu": "test", "power_profile": "performance",
                                                       "on_ac_power": True})
    monkeypatch.setattr(module, "source_identity", lambda: {})
    monkeypatch.setattr(module, "TelemetrySampler", lambda: nullcontext(None))
    monkeypatch.setattr(module, "SHAPES", {"test": (2, 2)})
    monkeypatch.setattr(module, "make_call", lambda *args: lambda: None)
    monkeypatch.setattr(module.torch, "randint", lambda *args, **kwargs: None)
    blocks = iter([[attempt(rejected != "linear")], [attempt(rejected != "matched_read")]])
    monkeypatch.setattr(module, "timed_block", lambda *args, **kwargs: next(blocks))
    code = module.main()
    result = json.loads((tmp_path / "bench_linear_cublas_fp16.json").read_text())
    assert (code == 0) == (rejected == "neither")
    assert result["valid"] == (rejected == "neither")
    if code:
        assert result["summary"] == [] and result["headline"] is None
        assert "Invalid benchmark" in (tmp_path / "bench_linear_cublas_fp16.md").read_text()
    else:
        assert result["summary"][0]["accepted"]
        assert result["peak_artifact"]["sha256"]


def test_peak_cli_exhausted_retries_has_no_headline(monkeypatch, tmp_path):
    module = script("peak_bandwidth")
    monkeypatch.setattr("sys.argv", ["peak_bandwidth", "--sizes-mib", "1", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(module, "environment", lambda: {"l2_bytes": 1})
    monkeypatch.setattr(module, "source_identity", lambda: {})
    monkeypatch.setattr(module, "TelemetrySampler", lambda: nullcontext(None))
    monkeypatch.setattr(module.torch, "randint", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "timed_block", lambda *args, **kwargs: [attempt(False)])
    assert module.main() == 1
    result = json.loads((tmp_path / "peak_bandwidth.json").read_text())
    assert result["valid"] is False and result["headline"] is None and result["summary"] == []
    assert result["measurements"][0]["attempts"][0]["accepted"] is False
