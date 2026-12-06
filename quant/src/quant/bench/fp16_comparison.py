"""Matched FP16/INT8 experiment: immutable workloads, model checks, and aggregation."""

import json
import math
from pathlib import Path

import torch
from torch import nn

from quant.bench.cached_decode import finite_run, preflight, summarize_runs
from quant.bench.stats import summarize
from quant.bench.telemetry import is_stable
from quant.data import load_prompts
from quant.decode_workloads import PINNED_REVISION, content_hash, validate_workload
from quant.loading import MODEL_ID, load_int8_model, load_model
from quant.quantized_linear import QuantizedLinear
from quant.surgery import verify_tied_embeddings

CANDIDATES = ("fp16", "reference", "cuda", "cuda_v1")
ENVIRONMENT_KEYS = ("gpu_uuid", "driver", "torch", "torch_cuda", "transformers")


def schedule():
    return [(block, candidate) for block, order in enumerate((CANDIDATES, CANDIDATES[::-1]))
            for candidate in order]


def read_workload(path, tokenizer=None):
    """Read only: this experiment must never silently generate or replace token sequences."""
    workload = json.loads(Path(path).read_text())
    expected = {"schema_version": 1, "model_id": MODEL_ID, "revision": PINNED_REVISION,
                "dtype": "float16", "tokens": 64, "prompt_set": "extended",
                "chat": {"enable_thinking": False, "add_generation_prompt": True}}
    if any(workload.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible FP16 comparison workload metadata")
    if workload.get("sha256") != content_hash({k: v for k, v in workload.items() if k != "sha256"}):
        raise ValueError("invalid workload hash")
    entries = workload.get("prompts", [])
    prompts = load_prompts("extended")
    if len(entries) != len(prompts):
        raise ValueError("incompatible workload prompt count")
    for entry, prompt in zip(entries, prompts):
        if any(entry.get(k) != v for k, v in prompt.items()):
            raise ValueError("incompatible workload prompt ID or text")
        if entry.get("sha256") != content_hash({k: v for k, v in entry.items() if k != "sha256"}):
            raise ValueError("invalid prompt hash")
        for field in ("input_ids", "continuation"):
            ids = entry.get(field)
            if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError(f"invalid workload {field}")
        if len(entry["continuation"]) != 64:
            raise ValueError("invalid workload continuation length")
    if tokenizer is not None:
        validate_workload(workload, tokenizer, "float16", PINNED_REVISION, 64, "extended")
    return workload


def verify_candidate(model, candidate, expected_linears=None):
    if candidate not in CANDIDATES:
        raise ValueError(f"unknown candidate {candidate}")
    if model.training:
        raise ValueError("comparison models must be in eval mode")
    verify_tied_embeddings(model)
    expected = expected_linears if expected_linears is not None else 7 * model.config.num_hidden_layers
    linears = [m for layer in model.model.layers for m in layer.modules() if isinstance(m, nn.Linear)]
    quantized = [m for m in model.modules() if isinstance(m, QuantizedLinear)]
    if candidate == "fp16":
        if quantized or len(linears) != expected:
            raise ValueError("FP16 baseline must retain every original decoder linear")
    elif len(quantized) != expected or linears or any(m.backend != candidate for m in quantized):
        raise ValueError("unexpected quantized module count or execution backend")
    if any(p.is_floating_point() and p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError("model parameters must be FP16")
    if any(m.qweight.dtype != torch.int8 or m.scales.dtype != torch.float32 for m in quantized):
        raise ValueError("INT8 weights and FP32 scales must be preserved")
    return {"decoder_linears": expected, "quantized_linears": len(quantized), "tied_embeddings": True}


def load_candidate(candidate):
    if candidate == "fp16":
        model, tokenizer = load_model(torch.float16, revision=PINNED_REVISION, attn_implementation="sdpa")
    elif candidate in CANDIDATES:
        model, tokenizer = load_int8_model(torch.float16, backend=candidate, revision=PINNED_REVISION,
                                           attn_implementation="sdpa")
    else:
        raise ValueError(f"unknown candidate {candidate}")
    return model, tokenizer


def prepare_runtime(candidate):
    """Load/build the extension before timing, including when the requested warmup count is zero."""
    if candidate in ("cuda", "cuda_v1"):
        from quant.ext import gemv_ext
        gemv_ext()


def candidate_preflight(model, workload, candidate):
    # The zero-quantized-module FP16 model uses exactly the existing reference G2/zero-call checks.
    return preflight(model, workload, "reference" if candidate == "fp16" else candidate, torch.float16)


def valid_attempt(row, tokens=64):
    if not finite_run(row) or row["decode_steps"] != tokens - 1:
        return False
    resident, peak = row["resident_allocated_bytes"], row["peak_allocated_bytes"]
    return (type(resident) is int and type(peak) is int and resident > 0 and peak >= resident
            and row["peak_growth_bytes"] == peak - resident
            and math.isclose(row["decode_ms_per_step"], row["decode_wall_ms"] / (tokens - 1))
            and math.isclose(row["decode_tok_s"], (tokens - 1) * 1000 / row["decode_wall_ms"]))


def check_worker(report, *, campaign_id, source, workload_hash, phase, candidate, block, environment=None,
                 policy=None):
    expected = {"campaign_id": campaign_id, "phase": phase, "candidate": candidate, "block": block,
                "workload_sha256": workload_hash, "revision": PINNED_REVISION,
                "dtype": "float16", "attn_implementation": "sdpa"}
    if not report.get("valid") or any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("failed or incompatible worker report")
    if report.get("source_start") != source or report.get("source_end") != source:
        raise ValueError("worker source identity mismatch")
    start, end = report["environment_start"], report["environment_end"]
    for key in ENVIRONMENT_KEYS:
        if (not start.get(key) or end.get(key) != start[key]
                or (environment is not None and start[key] != environment[key])):
            raise ValueError(f"worker environment mismatch: {key}")
    if not report.get("matmul_policy") or (policy is not None and report["matmul_policy"] != policy):
        raise ValueError("worker numerical policy mismatch")
    if report["matmul_policy"].get("cuda_matmul_fp32_precision") != "ieee":
        raise ValueError("IEEE FP32 matmul policy required")
    if report.get("matmul_policy_end") != report["matmul_policy"]:
        raise ValueError("worker numerical policy changed during execution")
    if phase == "preflight" and not report.get("preflight", {}).get("passed"):
        raise ValueError("correctness preflight failed")
    if phase == "measure" and any(r["backend"] != candidate or r["block"] != block
                                  for r in report.get("attempts", [])):
        raise ValueError("measurement rows belong to a different worker")


def summarize_comparison(rows, workload, runs, max_attempts, threshold):
    """Reject incomplete/unbalanced cells before producing either block or pooled summaries."""
    ids = {p["id"] for p in workload["prompts"]}
    for row in rows:
        if row["prompt_id"] not in ids or row["backend"] not in CANDIDATES or row["block"] not in (0, 1):
            raise ValueError("unknown measurement cell")
        accepted = valid_attempt(row) and is_stable(row["stability"], threshold)
        if type(row["accepted"]) is not bool or row["accepted"] != accepted:
            raise ValueError("inconsistent attempt acceptance")
    for block, candidate in schedule():
        for prompt_id in ids:
            cell = [r for r in rows if (r["block"], r["backend"], r["prompt_id"]) ==
                    (block, candidate, prompt_id)]
            if (len(cell) > max_attempts // 2 or [r["attempt"] for r in cell] != list(range(len(cell)))
                    or sum(r["accepted"] for r in cell) != runs // 2):
                raise ValueError(f"insufficient or invalid runs: block {block}/{prompt_id}/{candidate}")

    def aggregate(selected, count):
        summary = summarize_runs(selected, workload, CANDIDATES, count)
        for entry in summary:
            kept = [r for r in selected if r["accepted"] and r["prompt_id"] == entry["prompt_id"]
                    and r["backend"] == entry["backend"]]
            entry["resident_allocated_bytes"] = summarize([r["resident_allocated_bytes"] for r in kept])
            entry["peak_growth_bytes"] = max(r["peak_growth_bytes"] for r in kept)
        for entry in summary:
            fp16 = next(s for s in summary if s["prompt_id"] == entry["prompt_id"] and s["backend"] == "fp16")
            for phase in ("prefill", "decode"):
                entry[f"{phase}_speedup_vs_fp16"] = (fp16[f"{phase}_wall_ms"]["median"] /
                                                        entry[f"{phase}_wall_ms"]["median"])
            entry["resident_memory_saving_vs_fp16"] = (1 - entry["resident_allocated_bytes"]["median"] /
                                                          fp16["resident_allocated_bytes"]["median"])
            entry["peak_memory_saving_vs_fp16"] = 1 - entry["peak_allocated_bytes"] / fp16["peak_allocated_bytes"]
        return summary

    blocks = [{"block": block, "summary": aggregate([r for r in rows if r["block"] == block], runs // 2)}
              for block in (0, 1)]
    return aggregate(rows, runs), blocks
