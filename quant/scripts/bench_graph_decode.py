"""Matched FP16/v1 dynamic, static, and graphed teacher-forced decode."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from quant.bench.fp16_comparison import load_candidate, prepare_runtime, read_workload
from quant.bench.telemetry import TelemetrySampler, environment, is_stable, stability, window
from quant.cached_fidelity import atomic_json
from quant.decode_validation import GATES, compare_rows, summarize_rows
from quant.decode_workloads import content_hash
from quant.graph_decode import AblationMasks, StaticDecode
from quant.precision import ieee_fp32_matmul, matmul_policy
from quant.prefill import fp16_prefill_scratch
from quant.provenance import source_identity


CASES = (
    ("fp16", "dynamic", False),
    ("fp16", "static", False),
    ("fp16", "graph", False),
    ("cuda_v1", "dynamic", False),
    ("cuda_v1", "dynamic", True),
    ("cuda_v1", "static", False),
    ("cuda_v1", "graph", False),
    ("cuda_v1", "graph", True),
)
TIMING_FIELDS = ("prefill_ms", "decode_ms", "decode_tok_s", "prefill_event_ms", "decode_event_ms")


def summarize_telemetry(rows):
    """Report block/pooled power-cap, thermal, clock, and exclusion sensitivity statistics."""
    accepted = [r for r in rows if r["accepted"]]
    cpu_vals = [r["stability"]["cpu_mhz_median"] for r in accepted if r["stability"].get("cpu_mhz_median") is not None]
    sm_vals = [r["stability"]["sm_median_mhz"] for r in accepted if r["stability"].get("sm_median_mhz") is not None]
    mem_spreads = [r["stability"]["mem_spread"] for r in accepted if r["stability"].get("mem_spread") is not None]
    capped = [r for r in accepted if r["stability"].get("power_capped")]
    unflagged = [r for r in accepted if not r["stability"].get("power_capped")]
    return {
        "n_accepted": len(accepted),
        "n_power_capped": len(capped),
        "n_thermal_slowdown": sum(1 for r in accepted if r["stability"].get("thermal_slowdown")),
        "mem_spread_max": max(mem_spreads) if mem_spreads else None,
        "sm_mhz_range": [min(sm_vals), max(sm_vals)] if sm_vals else None,
        "cpu_mhz_median_range": [min(cpu_vals), max(cpu_vals)] if cpu_vals else None,
        "all_decode_tok_s_median": statistics.median([r["decode_tok_s"] for r in accepted]) if accepted else None,
        "unflagged_decode_tok_s_median": statistics.median([r["decode_tok_s"] for r in unflagged]) if unflagged else None,
        "all_prefill_ms_median": statistics.median([r["prefill_ms"] for r in accepted]) if accepted else None,
        "unflagged_prefill_ms_median": statistics.median([r["prefill_ms"] for r in unflagged]) if unflagged else None,
    }


def report_payload(value):
    if isinstance(value, dict):
        return {key: report_payload(entry) for key, entry in value.items()}
    if isinstance(value, (tuple, list)):
        return [report_payload(entry) for entry in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def execute(model, prompt, tokens, session, *, collect=False, scratch=False):
    times = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for event in times:
        event.record()
    torch.cuda.synchronize(model.device)
    torch.cuda.reset_peak_memory_stats(model.device)
    t0 = time.monotonic()
    times[0].record()
    with fp16_prefill_scratch(model) if scratch else nullcontext():
        if session is None:
            out = model(input_ids=prompt[None], use_cache=True, logits_to_keep=1)
            row, cache = out.logits, out.past_key_values
        else:
            row = session.prefill(prompt)
    times[1].record()
    torch.cuda.synchronize(model.device)
    after_prefill = time.monotonic()
    rows = [row[0, -1].float()] if collect else None
    times[2].record()
    for token in tokens:
        if session is None:
            out = model(input_ids=token.view(1, 1), use_cache=True, past_key_values=cache, logits_to_keep=1)
            row, cache = out.logits, out.past_key_values
        else:
            row = session.step(token)
        if collect:
            rows.append(row[0, -1].float().clone())
    times[3].record()
    torch.cuda.synchronize(model.device)
    t1 = time.monotonic()
    if collect:
        return torch.stack(rows)
    prefill = (after_prefill - t0) * 1000
    decode = (t1 - after_prefill) * 1000
    return dict(t0=t0, t1=t1, prefill_ms=prefill, decode_ms=decode, decode_tok_s=len(tokens) * 1000 / decode,
                prefill_event_ms=times[0].elapsed_time(times[1]), decode_event_ms=times[2].elapsed_time(times[3]),
                peak_bytes=torch.cuda.max_memory_allocated(model.device))


def quality(actual, expected, *, min_top1=None, max_rel_l2=None):
    gate = GATES[torch.float16]
    summary = summarize_rows(compare_rows(actual, expected))
    return {**summary, "passed": summary["all_finite"] and summary["max"] <= (
        gate.noise_bound if max_rel_l2 is None else max_rel_l2
    ) and summary["top1_agreement"] >= (gate.min_top1 if min_top1 is None else min_top1)}


def cache_quality(actual, expected, length):
    errors = []
    for left, right in zip(actual.layers, expected.layers, strict=True):
        for field in ("keys", "values"):
            x = getattr(left, field)[:, :, :length].float()
            y = getattr(right, field)[:, :, :length].float()
            error = (x - y).norm().item() / max(y.norm().item(), 1e-12)
            errors.append(error)
    limit = GATES[torch.float16].noise_bound
    return {"max_rel_l2": max(errors), "limit": limit, "passed": all(error <= limit for error in errors)}


@torch.inference_mode()
def worker(args, report):
    candidate, mode, scratch = CASES[args.worker]
    report.update(case=CASES[args.worker], environment=environment(), measurements=[])
    model, tokenizer = load_candidate(candidate)
    prepare_runtime(candidate)
    report["resident_model_bytes"] = torch.cuda.memory_allocated(model.device)
    workload = read_workload(args.workload_file, tokenizer)
    report["workload_sha256"] = workload["sha256"]
    entry = max(workload["prompts"], key=lambda p: len(p["input_ids"]))
    source = entry["input_ids"]
    tokens = torch.tensor(entry["continuation"][:-1], device=model.device)
    contexts = report["contexts"] = {}
    with ieee_fp32_matmul() as policy, TelemetrySampler(device_index=model.device.index) as sampler:
        report["policy"] = policy
        for length in args.contexts:
            # Extend the longest archived prompt deterministically. Retain the exact inputs in the report.
            ids = (source * ((length + len(source) - 1) // len(source)))[:length]
            prompt = torch.tensor(ids, device=model.device)
            capacity = length + len(tokens)
            masks = AblationMasks(model) if mode in ("static", "graph") else None
            session = (StaticDecode(model, capacity, masks=masks, capture=mode == "graph")
                       if mode != "dynamic" else None)
            record = contexts[str(length)] = {"input_sha256": content_hash(ids), "input_ids": ids,
                                              "continuation": entry["continuation"], "quality": {}, "summary": {}}
            reference = execute(model, prompt, tokens, None, collect=True)
            actual = execute(model, prompt, tokens, session, collect=True, scratch=scratch)
            record["quality"]["mode_vs_dynamic"] = quality(actual, reference)
            del reference
            if mode == "graph":
                eager = StaticDecode(model, capacity, masks=masks)
                expected = execute(model, prompt, tokens, eager, collect=True, scratch=scratch)
                record["quality"]["graph_vs_static_eager"] = quality(actual, expected, min_top1=1, max_rel_l2=1e-3)
                del eager, expected
            if scratch:
                fallback = execute(model, prompt, tokens, session, collect=True)
                record["quality"]["scratch_vs_reference_prefill"] = quality(actual, fallback)
                del fallback
                if session is not None:
                    eager = StaticDecode(model, capacity)
                    eager.prefill(prompt)
                    with fp16_prefill_scratch(model):
                        session.prefill(prompt)
                    record["quality"]["scratch_prefill_cache"] = cache_quality(session.cache, eager.cache, length)
                    del eager
            if not all(check["passed"] for check in record["quality"].values()):
                raise ValueError(f"{candidate}/{mode} failed numerical preflight at {length} tokens")
            del actual
            for _ in range(args.warmups):
                execute(model, prompt, tokens, session, scratch=scratch)
            accepted = []
            for attempt in range(args.runs * 3):
                row = execute(model, prompt, tokens, session, scratch=scratch)
                sampler.wait_until(row["t1"])
                telemetry = window(sampler.samples(), row["t0"], row["t1"])
                stats = stability(telemetry)
                usable = all(math.isfinite(row[k]) and row[k] > 0 for k in TIMING_FIELDS)
                row.update(context=length, attempt=attempt, accepted=usable and is_stable(stats), stability=stats,
                           telemetry=[asdict(sample) for sample in telemetry])
                report["measurements"].append(row)
                if row["accepted"]:
                    accepted.append(row)
                if len(accepted) == args.runs:
                    break
            if len(accepted) != args.runs:
                raise RuntimeError(f"telemetry rejected too many runs at {length} tokens")
            record["summary"] = {}
            for key in (*TIMING_FIELDS, "peak_bytes"):
                values = [r[key] for r in accepted]
                record["summary"][key] = statistics.median(values)
                record["summary"][key + "_range"] = [min(values), max(values)]
            record["telemetry_summary"] = summarize_telemetry([r for r in report["measurements"] if r["context"] == length])
            del session, masks
        if matmul_policy() != policy:
            raise RuntimeError("numerical policy changed during measurement")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workload-file", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--contexts", type=int, nargs="+", default=[512, 1024, 4096])
    p.add_argument("--runs", type=int, default=4, help="accepted runs per block and context")
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--worker", type=int, choices=range(len(CASES)), help=argparse.SUPPRESS)
    p.add_argument("--block", type=int, choices=[0, 1], help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.runs < 1 or args.warmups < 0 or min(args.contexts) < 2 or len(set(args.contexts)) != len(args.contexts):
        p.error("positive run count and distinct contexts of at least two tokens are required")
    path = args.out_dir / ("report.json" if args.worker is None else f"block-{args.block}-case-{args.worker}.json")
    report = {"valid": False}
    try:
        report["source"] = source_identity()
        if report["source"] is None:
            raise ValueError("graph comparison requires a workspace checkout")
        if args.worker is not None:
            worker(args, report)
        else:
            report["workers"] = []
            report["telemetry_by_block"] = []
            pooled_rows = {}
            read_workload(args.workload_file)
            atomic_json(path, report)
            identity = None
            for block, indices in enumerate((range(len(CASES)), reversed(range(len(CASES))))):
                for i in indices:
                    worker_path = args.out_dir / f"block-{block}-case-{i}.json"
                    atomic_json(worker_path, {"valid": False, "reason": "worker did not complete"})
                    child = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", str(i),
                                            "--block", str(block)], check=False)
                    result = json.loads(worker_path.read_text())
                    report["workers"].append(dict(block=block, path=worker_path.name, valid=result["valid"]))
                    if child.returncode or not result["valid"] or result["source"] != report["source"]:
                        raise RuntimeError(f"invalid worker evidence: {worker_path}")
                    context_hashes = {length: row["input_sha256"] for length, row in result["contexts"].items()}
                    current = (result["workload_sha256"], context_hashes, result["policy"], *(
                        result["environment"][k] for k in ("gpu_uuid", "driver", "torch", "transformers")))
                    if identity is not None and current != identity:
                        raise RuntimeError("worker workload, precision policy, or environment changed")
                    identity = current
                    for ctx_key, ctx_data in result["contexts"].items():
                        block_rows = [r for r in result["measurements"] if str(r["context"]) == ctx_key]
                        report["telemetry_by_block"].append({
                            "block": block,
                            "case": result["case"],
                            "context": int(ctx_key),
                            **summarize_telemetry(block_rows),
                        })
                        pooled_rows.setdefault((tuple(result["case"]), int(ctx_key)), []).extend(block_rows)
            report["power_cap_sensitivity"] = [
                {"case": list(case), "context": ctx, **summarize_telemetry(rows)}
                for (case, ctx), rows in sorted(pooled_rows.items())
            ]
        if source_identity() != report["source"]:
            raise RuntimeError("source changed during measurement")
        report["valid"] = True
    except (Exception, KeyboardInterrupt) as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        print(report["reason"], file=sys.stderr, flush=True)
    atomic_json(path, report_payload(report))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
