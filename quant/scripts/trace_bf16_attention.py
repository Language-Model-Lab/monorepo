"""Bounded follow-up to K3-005 on the retained BF16 stress workloads."""

import argparse
import copy
import json
from pathlib import Path
import sys

import torch

from quant.bench.telemetry import environment
from quant.bf16_attention_trace import capture_run, compare_traces
from quant.cached_fidelity import atomic_json
from quant.decode_validation import GATES, run_decode_validation
from quant.decode_workloads import PINNED_REVISION, validate_workload, workload_tensors
from quant.loading import MODEL_ID, load_int8_model
from quant.precision import ieee_fp32_matmul, matmul_policy
from quant.provenance import source_identity, workspace_root
from quant.surgery import set_backend_

DEFAULT_WORKLOAD = Path("documentation/artifacts/2026-11-24-k-plan-003/diagnosis/") / "workload_extended_bfloat16_64.json"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workload-file", type=Path, default=None)
    parser.add_argument("--expect-aggregate")
    args = parser.parse_args()
    if args.workload_file is None:
        root = workspace_root()
        if root is None:
            parser.error("--workload-file is required outside a workspace checkout")
        args.workload_file = root / DEFAULT_WORKLOAD
    path = args.out_dir / "bf16_attention_trace.json"
    source = source_identity()
    report = {"source_start": source, "completed": False, "accepted": False, "model": MODEL_ID,
              "checkpoint": PINNED_REVISION, "dtype": "bfloat16", "attention": "sdpa", "traces": []}
    try:
        if not source or (args.expect_aggregate and source["aggregate_sha256"] != args.expect_aggregate):
            raise ValueError("source does not match the requested aggregate")
        atomic_json(path, report)
        report["environment"] = environment()
        model, tokenizer = load_int8_model(torch.bfloat16, revision=PINNED_REVISION, attn_implementation="sdpa")
        workload = validate_workload(json.loads(args.workload_file.read_text()), tokenizer, "bfloat16",
                                     PINNED_REVISION, 64)
        report["workload_sha256"] = workload["sha256"]
        prompts, continuations = workload_tensors(workload)
        indices = {entry["id"]: i for i, entry in enumerate(workload["prompts"])}
        with ieee_fp32_matmul() as policy:
            report["policy"] = policy
            twin = copy.deepcopy(model)
            set_backend_(twin, "cuda_v1")
            selected = [indices[name] for name in STRESS_ROWS]
            gate_report = run_decode_validation(model, twin, [prompts[i] for i in selected], 64,
                                                GATES[torch.bfloat16],
                                                continuations=[continuations[i] for i in selected])
            report["stress_gates"] = gate_report
            del twin
            atomic_json(path, report)
            for name in ("stress_notes", "stress_memory"):
                i = indices[name]
                prompt, continuation = prompts[i], continuations[i]
                for row in STRESS_ROWS[name]:
                    position = prompt.numel() - 1 + row
                    cached = capture_run(model, prompt, continuation, row, cached=True)
                    full = capture_run(model, prompt, continuation, row, cached=False, suffix=63-row,
                                       historical_full=True)
                    trace = {"id": name, "row": row, "historical": compare_traces(cached, full, position)}
                    if row == 0:
                        prefix = capture_run(model, prompt, continuation, row, cached=False)
                        prefix_cache = capture_run(model, prompt, continuation, row, cached=False, create_cache=True)
                        trace["same_shape_cache_creation"] = compare_traces(prefix_cache, prefix, position)
                        trace["suffix_sweep"] = []
                        for suffix in (1, 8, 32, 63):
                            longer = capture_run(model, prompt, continuation, row, cached=False, suffix=suffix)
                            trace["suffix_sweep"].append({"suffix_tokens": suffix,
                                                          **compare_traces(prefix, longer, position)})
                    report["traces"].append(trace)
                    print(name, row, trace["historical"]["logits"], flush=True)
                    atomic_json(path, report)
            if matmul_policy() != policy:
                raise ValueError("numerical policy changed during trace")
        report["source_end"] = source_identity()
        if report["source_end"] != source:
            raise ValueError("source changed during trace")
        report.update(completed=True, accepted=gate_report["passed"])
        atomic_json(path, report)
        return 0 if report["accepted"] else 1
    except (Exception, KeyboardInterrupt) as exc:
        report.update(completed=False, accepted=False, source_end=source_identity(),
                      error=f"{type(exc).__name__}: {exc}")
        atomic_json(path, report)
        print(report["error"], file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
