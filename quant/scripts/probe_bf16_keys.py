"""Causal substitution of full-prefix layer-0 keys in the BF16 stress replay."""

import argparse
import json
from pathlib import Path

import torch

from quant.cached_fidelity import atomic_json
from quant.decode import cached_decode_logits, full_prefix_logits
from quant.decode_validation import compare_rows, summarize_rows
from quant.decode_workloads import PINNED_REVISION, read_workload_header, validate_workload, workload_tensors
from quant.loading import load_int8_model
from quant.precision import ieee_fp32_matmul
from quant.provenance import source_identity


@torch.inference_mode()
def probe(model, prompt, continuation):
    projection = model.model.layers[0].self_attn.k_proj
    captured = []
    with projection.register_forward_hook(lambda _, args, out: captured.append(out.detach().clone())):
        full = full_prefix_logits(model, prompt, continuation)
    if len(captured) != 1 or captured[0].shape[1] != prompt.numel() + continuation.numel() - 1:
        raise RuntimeError("unexpected full-prefix key projection inventory")
    baseline = cached_decode_logits(model, prompt, continuation)
    offset = 0

    def substitute(_, args, output):
        nonlocal offset
        end = offset + output.shape[1]
        result = captured[0][:, offset:end]
        if result.shape != output.shape:
            raise RuntimeError("misaligned key substitution")
        offset = end
        return result

    with projection.register_forward_hook(substitute):
        patched = cached_decode_logits(model, prompt, continuation)
    if offset != captured[0].shape[1]:
        raise RuntimeError("incomplete key substitution")
    restored = cached_decode_logits(model, prompt, continuation)
    if not torch.equal(baseline, restored):
        raise RuntimeError("baseline changed after removing the substitution")
    return {name: {"summary": summarize_rows(rows), "rows": rows} for name, rows in (
        ("baseline", compare_rows(baseline, full)), ("substituted", compare_rows(patched, full)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"completed": False, "source": source_identity(), "cases": {}}
    try:
        raw_workload = read_workload_header(
            args.workload_file, expected={"revision": PINNED_REVISION, "dtype": "bfloat16", "tokens": 64}
        )
        model, tokenizer = load_int8_model(torch.bfloat16, revision=PINNED_REVISION)
        workload = validate_workload(raw_workload, tokenizer, "bfloat16", PINNED_REVISION, 64)
        report["workload_sha256"] = workload["sha256"]
        prompts, continuations = workload_tensors(workload)
        with ieee_fp32_matmul() as policy:
            report["policy"] = policy
            for entry, prompt, continuation in zip(workload["prompts"], prompts, continuations):
                if entry["id"] in {"stress_notes", "stress_memory"}:
                    report["cases"][entry["id"]] = probe(model, prompt, continuation)
        if set(report["cases"]) != {"stress_notes", "stress_memory"} or report["source"] != source_identity():
            raise RuntimeError("incomplete stress pair or source changed")
        report["completed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    atomic_json(args.out, report)
    return 0 if report["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
