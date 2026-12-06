"""Preflight and report logic for the controlled cached-decode experiment."""

import copy
import math

from quant.bench.stats import summarize
from quant.decode import cached_decode_logits, full_prefix_logits
from quant.decode_validation import (GATES, compare_rows, evaluate_gates, kernel_call_counter,
                                     run_decode_validation, summarize_rows)
from quant.decode_workloads import workload_tensors
from quant.precision import ieee_fp32_matmul
from quant.surgery import set_backend_


def preflight(model, workload, backend, dtype):
    prompts, continuations = workload_tensors(workload)
    set_backend_(model, "reference")
    if backend != "reference":
        twin = copy.deepcopy(model)
        set_backend_(twin, backend)
        return run_decode_validation(model, twin, prompts, workload["tokens"], GATES[dtype],
                                      continuations=continuations)
    comparisons, calls = [], 0
    with ieee_fp32_matmul():
        for prompt, continuation in zip(prompts, continuations):
            with kernel_call_counter(model) as counts:
                cached = cached_decode_logits(model, prompt, continuation)
                full = full_prefix_logits(model, prompt, continuation)
            calls += sum(counts.values())
            comparisons += compare_rows(cached, full)
    noise = summarize_rows(comparisons)
    checks, _ = evaluate_gates({"G1": noise, "G2": noise, "G3": noise}, GATES[dtype])
    checks = {"G2": checks["G2"], "coverage": calls == 0}
    return {"passed": all(checks.values()), "checks": checks, "pooled": {"G2": noise},
            "kernel_calls": calls}


def finite_run(run):
    metrics = ("prefill_wall_ms", "prefill_cuda_ms", "decode_wall_ms", "decode_cuda_ms",
               "decode_ms_per_step", "decode_tok_s")
    return all(math.isfinite(run[k]) and run[k] > 0 for k in metrics)


def summarize_runs(rows, workload, backends, runs):
    summary = []
    for prompt in workload["prompts"]:
        group = {}
        for backend in backends:
            kept = [r for r in rows if r["prompt_id"] == prompt["id"] and r["backend"] == backend
                    and r["accepted"]]
            if len(kept) != runs:
                raise ValueError(f"{prompt['id']}/{backend}: insufficient accepted runs ({len(kept)}/{runs})")
            entry = {"prompt_id": prompt["id"], "backend": backend, "runs": runs,
                     "prompt_tokens": len(prompt["input_ids"]), "decode_steps": workload["tokens"]-1}
            for metric in ("prefill_wall_ms", "prefill_cuda_ms", "decode_wall_ms", "decode_cuda_ms",
                           "decode_ms_per_step", "decode_tok_s"):
                entry[metric] = summarize([r[metric] for r in kept])
            entry["peak_allocated_bytes"] = max(r["peak_allocated_bytes"] for r in kept)
            group[backend] = entry
        for backend, entry in group.items():
            entry["speedup_vs_reference"] = (group["reference"]["decode_wall_ms"]["median"] /
                                              entry["decode_wall_ms"]["median"] if "reference" in group else None)
            entry["speedup_vs_v0"] = (group["cuda"]["decode_wall_ms"]["median"] /
                                      entry["decode_wall_ms"]["median"] if "cuda" in group else None)
            summary.append(entry)
    return summary
