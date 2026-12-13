"""Bounded reference-only matrix; a completed diagnosis does not turn failed gates into acceptance."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import torch

from quant.bench.report import write_json
from quant.bench.telemetry import environment
from quant.decode import cached_decode_logits, full_prefix_logits
from quant.decode_diagnostics import bf16_reduction, row_diagnostics, trace_disagreements
from quant.decode_validation import GATES, compare_rows, evaluate_gates, summarize_rows
from quant.decode_workloads import (PINNED_REVISION, content_hash, make_workload, validate_workload,
                                    workload_tensors)
from quant.loading import load_int8_model
from quant.precision import ieee_fp32_matmul
from quant.provenance import source_identity


def historical_workload(model, tokenizer, dtype, revision, tokens, path, historical_dir):
    """New packaged prompts are greedy; the two stress continuations replay the original evidence exactly."""
    if path.exists():
        return validate_workload(json.loads(path.read_text()), tokenizer, dtype, revision, tokens)
    if tokens != 64 or revision != PINNED_REVISION:
        raise ValueError("historical reproduction requires the pinned revision and 64 tokens")
    historical_path = historical_dir / f"independent_{dtype}.json"
    old = json.loads(historical_path.read_text())
    if old["checkpoint"] != revision:
        raise ValueError("historical checkpoint differs")
    workload = make_workload(model, tokenizer, dtype, revision, tokens)
    for p, text, report in zip(workload["prompts"][-2:], old["texts"], old["report"]["prompts"]):
        if p["text"] != text or len(p["input_ids"]) != report["prompt_tokens"]:
            raise ValueError("historical prompt differs")
        # Match the original validation's int64 token hash, not only the text or length.
        token_hash = hashlib.sha256(torch.tensor(p["input_ids"], dtype=torch.int64).numpy().tobytes()).hexdigest()
        if token_hash != report["prompt_sha256"]:
            raise ValueError("historical tokenization differs")
        p["continuation"] = report["continuation"]
        p["historical_artifact_sha256"] = hashlib.sha256(historical_path.read_bytes()).hexdigest()
        p["sha256"] = content_hash({k: v for k, v in p.items() if k != "sha256"})
    workload["sha256"] = content_hash({k: v for k, v in workload.items() if k != "sha256"})
    validate_workload(workload, tokenizer, dtype, revision, tokens)
    write_json(path, workload)
    return workload


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--expect-aggregate")
    parser.add_argument("--historical-dir", type=Path, required=True,
                        help="directory containing historical independent_<dtype>.json artifacts")
    args = parser.parse_args()
    result = {"source_start": source_identity(), "configurations": [], "completed": False,
              "args": vars(args), "accepted": False}
    try:
        if args.expect_aggregate and result["source_start"]["aggregate_sha256"] != args.expect_aggregate:
            raise ValueError("unexpected source aggregate")
        if not args.historical_dir.is_dir():
            raise FileNotFoundError(f"historical artifact directory not found: {args.historical_dir}")
        saved_bf16 = args.out_dir / "workload_extended_bfloat16_64.json"
        historical_bf16 = args.historical_dir / "independent_bfloat16.json"
        if not (saved_bf16.is_file() or historical_bf16.is_file()):
            raise FileNotFoundError(f"missing BF16 historical artifact: {historical_bf16}")
        result["environment"] = environment()
        configurations = [("bf16_sdpa_1", "bfloat16", "sdpa", None),
                          ("bf16_sdpa_2", "bfloat16", "sdpa", None),
                          ("bf16_sdpa_no_reduced", "bfloat16", "sdpa", False),
                          ("bf16_eager", "bfloat16", "eager", None),
                          ("fp16_sdpa", "float16", "sdpa", None)]
        workloads = {}
        for name, dtype, attention, reduction in configurations:
            model, tokenizer = load_int8_model(getattr(torch, dtype), revision=args.revision,
                                               attn_implementation=attention)
            with bf16_reduction(reduction), ieee_fp32_matmul() as policy:
                if dtype not in workloads:
                    workloads[dtype] = historical_workload(model, tokenizer, dtype, args.revision, args.tokens,
                                                          args.out_dir / f"workload_extended_{dtype}_64.json",
                                                          args.historical_dir)
                # Hold token inputs constant across attention, reduction AND dtype controls.
                # The separate FP16 workload above is retained for FP16 benchmark preflight/replay.
                workload = workloads["bfloat16"]
                prompts, continuations = workload_tensors(workload)
                config = {"name": name, "dtype": dtype, "attention": attention, "policy": policy,
                          "workload_sha256": workload["sha256"], "replay_workload_dtype": workload["dtype"],
                          "prompts": []}
                pooled_rows = []
                for entry, prompt, continuation in zip(workload["prompts"][-2:], prompts[-2:], continuations[-2:]):
                    cached = cached_decode_logits(model, prompt, continuation)
                    full = full_prefix_logits(model, prompt, continuation)
                    details = row_diagnostics(cached, full, prompt.numel())
                    pooled_rows += compare_rows(cached, full)
                    details["cached_logits_sha256"] = hashlib.sha256(cached.cpu().numpy().tobytes()).hexdigest()
                    details["full_logits_sha256"] = hashlib.sha256(full.cpu().numpy().tobytes()).hexdigest()
                    noise = details["summary"]
                    checks, _ = evaluate_gates({"G1": noise, "G2": noise, "G3": noise}, GATES[getattr(torch, dtype)])
                    rows = sorted({d["row"] for d in details["disagreements"]}
                                  | ({14} if entry["id"] == "stress_memory" else {0, 12, 50}))
                    del cached, full
                    trace = trace_disagreements(model, prompt, continuation, rows)
                    config["prompts"].append({"id": entry["id"], **details, "G2_passed": checks["G2"],
                                               "trace": trace})
                    print(name, entry["id"], noise, flush=True)
                config["pooled"] = summarize_rows(pooled_rows)
                noise = config["pooled"]
                config["G2_passed"] = evaluate_gates({"G1": noise, "G2": noise, "G3": noise},
                                                      GATES[getattr(torch, dtype)])[0]["G2"]
                result["configurations"].append(config)
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            write_json(args.out_dir / "bf16_diagnosis.json", result)
        result["completed"] = True
        result["accepted"] = all(c["G2_passed"] and all(
            p["trace"]["input_alignment_passed"] and p["trace"]["positions_and_cache_passed"]
            and p["trace"]["causal_masks_passed"] for p in c["prompts"])
            for c in result["configurations"] if c["name"] in ("bf16_sdpa_1", "bf16_sdpa_2", "fp16_sdpa"))
        baseline = result["configurations"][:2]
        result["baseline_repeatable"] = (baseline[0]["prompts"] == baseline[1]["prompts"])
        result["finding"] = "K3-005 remains open pending interpretation; no thresholds or runtime policies changed"
        result["source_end"] = source_identity()
        if result["source_start"] != result["source_end"]:
            raise ValueError("source changed during diagnosis")
        write_json(args.out_dir / "bf16_diagnosis.json", result)
        return 0 if result["accepted"] else 1
    except Exception as exc:
        result.update({"error": str(exc), "accepted": False, "source_end": source_identity()})
        write_json(args.out_dir / "bf16_diagnosis.json", result)
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
