import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from quant.bench import fp16_comparison as comparison
from quant.bench.e2e import teacher_forced_run
from quant.decode_validation import coverage_check, kernel_call_counter
from quant.precision import matmul_policy
from quant.provenance import source_identity
from quant.quantized_linear import QuantizedLinear
from quant.surgery import quantize_model_

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = (ROOT / "documentation/artifacts/2026-11-24-k-plan-003/diagnosis/"
            "workload_extended_float16_64.json")


def script():
    path = ROOT / "quant/scripts/bench_fp16_comparison.py"
    spec = importlib.util.spec_from_file_location("bench_fp16_comparison", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def workload():
    return comparison.read_workload(WORKLOAD)


def attempt(prompt_id="p", backend="fp16", block=0, index=0):
    # Known ratios: all INT8 variants take half the FP16 latency and 60% of its memory.
    scale = 1 if backend == "fp16" else .5
    resident = 100 if backend == "fp16" else 60
    return {"prompt_id": prompt_id, "backend": backend, "block": block, "attempt": index,
            "prefill_wall_ms": 10*scale, "prefill_cuda_ms": 9*scale, "decode_wall_ms": 126*scale,
            "decode_cuda_ms": 120*scale, "decode_ms_per_step": 2*scale, "decode_tok_s": 500/scale,
            "decode_steps": 63, "resident_allocated_bytes": resident, "peak_allocated_bytes": resident*2,
            "peak_growth_bytes": resident, "t0": 0., "t1": 1., "accepted": True,
            "stability": {"n_samples": 2, "sm_spread": 0}}


def rows():
    return [attempt(backend=c, block=b) for b, c in comparison.schedule()]


def report(source, workload_hash, campaign_id="campaign", phase="measure", candidate="fp16", block=0):
    env = dict(zip(comparison.ENVIRONMENT_KEYS, ("gpu", "driver", "torch", "cuda", "transformers")))
    return {"valid": True, "campaign_id": campaign_id, "phase": phase, "candidate": candidate,
            "block": block, "source_start": source, "source_end": source, "workload_sha256": workload_hash,
            "revision": comparison.PINNED_REVISION, "dtype": "float16", "attn_implementation": "sdpa",
            "environment_start": env, "environment_end": env.copy(),
            "matmul_policy": {"cuda_matmul_fp32_precision": "ieee"},
            "matmul_policy_end": {"cuda_matmul_fp32_precision": "ieee"}, "preflight": {"passed": True}}


@pytest.mark.parametrize("candidate", comparison.CANDIDATES)
def test_original_and_quantized_loading_are_distinct(monkeypatch, tiny_model, candidate):
    calls = []
    for loader in ("load_model", "load_int8_model"):
        monkeypatch.setattr(comparison, loader, lambda *a, _name=loader, **kw: (calls.append((_name, a, kw)), None))
    comparison.load_candidate(candidate)
    name, args, kwargs = calls[0]
    assert name == ("load_model" if candidate == "fp16" else "load_int8_model")
    assert args == (torch.float16,)
    assert kwargs == {"revision": comparison.PINNED_REVISION, "attn_implementation": "sdpa",
                      **({} if candidate == "fp16" else {"backend": candidate})}
    if candidate != "fp16":
        quantize_model_(tiny_model, backend=candidate)
    tiny_model.to(torch.float16)
    checks = comparison.verify_candidate(tiny_model, candidate)
    assert checks["quantized_linears"] == (0 if candidate == "fp16" else 14)
    assert checks["tied_embeddings"]


def test_model_checks_refuse_wrong_representation_and_broken_tie(tiny_model):
    tiny_model.half()
    with pytest.raises(ValueError, match="quantized module"):
        comparison.verify_candidate(tiny_model, "cuda_v1")
    with pytest.raises(ValueError, match="every original"):
        comparison.verify_candidate(tiny_model, "fp16", expected_linears=196)
    tiny_model.lm_head.weight = torch.nn.Parameter(tiny_model.lm_head.weight.detach().clone())
    with pytest.raises(RuntimeError, match="shares"):
        comparison.verify_candidate(tiny_model, "fp16")


@pytest.mark.parametrize("candidate", comparison.CANDIDATES)
def test_extension_preparation_does_not_depend_on_warmup(monkeypatch, candidate):
    calls = []
    monkeypatch.setattr("quant.ext.gemv_ext", lambda: calls.append("load"))
    comparison.prepare_runtime(candidate)
    assert calls == (["load"] if candidate in ("cuda", "cuda_v1") else [])


@pytest.mark.parametrize("mutation", ["hash", "revision", "dtype", "prompt", "tokens", "ids"])
def test_workload_is_read_only_and_incompatible_inputs_fail(tmp_path, workload, mutation):
    before = WORKLOAD.read_bytes()
    path = tmp_path / "workload.json"
    if mutation == "hash":
        workload["sha256"] = "bad"
    elif mutation in ("revision", "dtype"):
        workload[mutation] = "bad"
    elif mutation == "prompt":
        workload["prompts"][0]["text"] = "different"
    elif mutation == "tokens":
        workload["prompts"][0]["continuation"].pop()
    else:
        workload["prompts"][0]["input_ids"][0] = -1
    # Rehash structural corruptions so tests also exercise checks beyond the content hash.
    if mutation != "hash":
        for p in workload["prompts"]:
            p["sha256"] = comparison.content_hash({k: v for k, v in p.items() if k != "sha256"})
        workload["sha256"] = comparison.content_hash({k: v for k, v in workload.items() if k != "sha256"})
    path.write_text(json.dumps(workload))
    with pytest.raises(ValueError):
        comparison.read_workload(path)
    assert WORKLOAD.read_bytes() == before
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        comparison.read_workload(missing)
    assert not missing.exists()


def test_balanced_blocks_ratios_memory_and_positive_results():
    data = rows()
    workload = {"tokens": 64, "prompts": [{"id": "p", "input_ids": [1]}]}
    summary, blocks = comparison.summarize_comparison(data, workload, 2, 4, .05)
    assert comparison.schedule() == [(0, c) for c in comparison.CANDIDATES] + [
        (1, c) for c in comparison.CANDIDATES[::-1]]
    assert len(summary) == 4 and len(blocks) == 2
    v1 = next(s for s in summary if s["backend"] == "cuda_v1")
    assert v1["decode_speedup_vs_fp16"] == 2 and v1["prefill_speedup_vs_fp16"] == 2
    assert v1["speedup_vs_reference"] == 1 and v1["speedup_vs_v0"] == 1
    assert v1["resident_memory_saving_vs_fp16"] == pytest.approx(.4)
    assert v1["peak_memory_saving_vs_fp16"] == pytest.approx(.4)
    assert v1["peak_growth_bytes"] == 60
    assert all(s["runs"] == 1 for b in blocks for s in b["summary"])


@pytest.mark.parametrize("failure", ["missing", "unbalanced", "duplicate", "nonfinite", "denominator",
                                     "memory", "unstable", "unknown", "budget"])
def test_aggregation_rejects_invalid_cells(failure):
    data = rows()
    if failure == "missing":
        data.pop()
    elif failure == "unbalanced":
        data[-1]["block"] = 0
    elif failure == "duplicate":
        data.append(copy.deepcopy(data[0]))
    elif failure == "nonfinite":
        data[0]["prefill_wall_ms"] = float("nan")
    elif failure == "denominator":
        data[0]["decode_tok_s"] *= 2
    elif failure == "memory":
        data[0]["peak_growth_bytes"] = -1
    elif failure == "unstable":
        data[0]["stability"]["sm_spread"] = .1
    elif failure == "unknown":
        data[0]["backend"] = "other"
    else:
        data[0]["attempt"] = 5
    with pytest.raises(ValueError):
        comparison.summarize_comparison(data, {"tokens": 64, "prompts": [{"id": "p", "input_ids": [1]}]},
                                        2, 4, .05)


@pytest.mark.parametrize("field", ["source_end", "workload_sha256", "campaign_id", "revision",
                                   "dtype", "candidate", "block", "phase", "gpu", "version", "policy",
                                   "policy_end"])
def test_worker_identity_mismatches_fail(field):
    source = {"aggregate_sha256": "source"}
    r = report(source, "workload")
    if field == "gpu":
        r["environment_end"]["gpu_uuid"] = "other"
    elif field == "version":
        r["environment_end"]["torch"] = "other"
    elif field == "policy":
        r["matmul_policy"]["cuda_matmul_fp32_precision"] = "tf32"
    elif field == "policy_end":
        r["matmul_policy_end"]["cuda_matmul_fp32_precision"] = "tf32"
    else:
        r[field] = "other"
    with pytest.raises(ValueError):
        comparison.check_worker(r, campaign_id="campaign", source=source, workload_hash="workload",
                                phase="measure", candidate="fp16", block=0)


@pytest.mark.parametrize("failure", [None, "preflight", "worker", "source", "gpu", "workload"])
def test_campaign_subprocess_order_failure_retention_and_stale_reports(monkeypatch, tmp_path, workload, failure):
    module = script()
    source = source_identity()
    monkeypatch.setattr(module, "source_identity", lambda: source)
    tasks = []

    def launch(args, *, campaign_id, phase, candidate, block, **kwargs):
        tasks.append((phase, block, candidate))
        r = report(source, workload["sha256"], campaign_id, phase, candidate, block)
        r["attempts"] = ([attempt(p["id"], candidate, block) for p in workload["prompts"]]
                         if phase == "measure" else [])
        if phase == "preflight" and failure == "preflight":
            r["preflight"]["passed"] = False
        if phase == "measure":
            if failure == "source":
                r["source_end"] = {}
            if failure == "gpu":
                r["environment_start"]["gpu_uuid"] = "other"
            if failure == "workload":
                r["workload_sha256"] = "other"
        return (1 if phase == "measure" and failure == "worker" else 0), r

    monkeypatch.setattr(module, "launch_worker", launch)
    for suffix in ("json", "md", "csv"):
        (tmp_path / f"fp16_comparison.{suffix}").write_text("stale accepted result")
    args = SimpleNamespace(workload_file=WORKLOAD, out_dir=tmp_path, expect_aggregate=None,
                           runs=2, warmup=0, max_attempts=4, threshold=.05)
    code = module.campaign(args)
    result = json.loads((tmp_path / "fp16_comparison.json").read_text())
    assert (code == 0) == (failure is None)
    assert result["valid"] == (failure is None)
    for suffix in ("json", "md", "csv"):
        assert "stale accepted result" not in (tmp_path / f"fp16_comparison.{suffix}").read_text()
    if failure is None:
        assert tasks == [("preflight", -1, c) for c in comparison.CANDIDATES] + [
            ("measure", b, c) for b, c in comparison.schedule()]
        assert len(result["attempts"]) == 80 and len(result["summary"]) == 40
    else:
        assert result["summary"] == [] and result["headline"] is None and result["blocks"] == []
        assert bool(result["attempts"]) == (failure != "preflight")


def test_worker_launch_uses_fresh_interpreter_and_captures_failed_report(monkeypatch, tmp_path):
    module = script()
    captured = []
    path = tmp_path / "worker.json"

    def run(command, **kwargs):
        captured.append(command)
        path.write_text('{"valid": false, "attempts": [{"accepted": false}]}')
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(module.subprocess, "run", run)
    args = SimpleNamespace(workload_file=WORKLOAD, runs=10, warmup=2, max_attempts=20, threshold=.05)
    code, r = module.launch_worker(args, campaign_id="id", phase="measure", candidate="fp16", block=0,
                                   report_path=path, source={"aggregate_sha256": "source"}, workload_hash="hash")
    assert code == 1 and r["attempts"] == [{"accepted": False}]
    assert captured[0][:2] == [module.sys.executable, str(Path(module.__file__).resolve())]
    assert captured[0][captured[0].index("--_candidate") + 1] == "fp16"


@pytest.mark.parametrize("options", [["--runs", "1"], ["--runs", "3"], ["--max-attempts", "11"],
                                     ["--runs", "12", "--max-attempts", "10"], ["--warmup", "-1"],
                                     ["--threshold", "nan"]])
def test_invalid_cli_counts_rejected(monkeypatch, options):
    module = script()
    monkeypatch.setattr(module.sys, "argv", [module.__file__, *options])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("failure", [None, "unstable", "nonfinite"])
def test_worker_warmup_retry_memory_and_precision_restoration(monkeypatch, tmp_path, workload, failure):
    module = script()
    source = source_identity()
    calls = []
    monkeypatch.setattr(module, "source_identity", lambda: source)
    monkeypatch.setattr(module, "environment", lambda: report(source, "hash")["environment_start"])
    monkeypatch.setattr(module, "load_candidate", lambda c: (SimpleNamespace(device="cpu"), None))
    monkeypatch.setattr(module, "verify_candidate", lambda *a, **k: {})
    monkeypatch.setattr(module, "prepare_runtime", lambda *a: calls.append("prepare"))
    monkeypatch.setattr(module, "read_workload", lambda *a: workload)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: calls.append("resident") or 100)

    def timed(*args):
        calls.append("forward")
        r = attempt()
        if failure == "nonfinite":
            r["decode_wall_ms"] = float("inf")
        return r

    monkeypatch.setattr(module, "teacher_forced_run", timed)

    class Sampler:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def samples(self): return []
        def wait_until(self, *a): pass

    monkeypatch.setattr(module, "TelemetrySampler", Sampler)
    monkeypatch.setattr(module, "stability", lambda *a: {"n_samples": 2,
                                                        "sm_spread": .5 if failure == "unstable" else 0})
    args = SimpleNamespace(_campaign_id="id", _phase="measure", _candidate="fp16", _block=0,
                           expect_aggregate=source["aggregate_sha256"], _workload_sha256=workload["sha256"],
                           workload_file=WORKLOAD, _report=tmp_path / "worker.json", runs=2, warmup=2,
                           max_attempts=4, threshold=.05)
    before = matmul_policy()
    code = module.worker(args)
    assert matmul_policy() == before
    result = json.loads(args._report.read_text())
    assert (code == 0) == (failure is None)
    assert calls[:4] == ["sync", "resident", "prepare", "forward"]
    if failure is None:
        assert calls.count("forward") == 30  # 2 warmups + 1 accepted, for each of ten prompts.
        assert all(r["resident_allocated_bytes"] == 100 and r["peak_growth_bytes"] == 100
                   for r in result["attempts"])
    else:
        assert len(result["attempts"]) == 2 and not any(r["accepted"] for r in result["attempts"])
        assert result["telemetry"] == [] and "exhausted retries" in result["reason"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("candidate", comparison.CANDIDATES)
@torch.no_grad()
def test_tiny_fp16_and_int8_preflight_and_dispatch(tiny_model, candidate):
    model = tiny_model.cuda()
    if candidate != "fp16":
        quantize_model_(model, backend=candidate)
    model.half()
    comparison.verify_candidate(model, candidate)
    workload = {"tokens": 4, "prompts": [{"input_ids": [10, 11, 12, 13, 14],
                                          "continuation": [20, 21, 22, 23]}]}
    preflight = comparison.candidate_preflight(model, workload, candidate)
    assert preflight["passed"], preflight
    # Preflight temporarily selects reference arithmetic; measurement uses a fresh load in production.
    from quant.surgery import set_backend_
    if candidate != "fp16":
        set_backend_(model, candidate)
    with kernel_call_counter(model) as counts:
        run = teacher_forced_run(model, torch.tensor([10, 11, 12, 13, 14], device="cuda"),
                                 torch.tensor([20, 21, 22, 23], device="cuda"))
    paths = [name for name, m in model.named_modules() if isinstance(m, QuantizedLinear)]
    if candidate in ("fp16", "reference"):
        assert not counts
    else:
        assert coverage_check(counts, paths, 3)["passed"]
    assert run["decode_steps"] == 3
