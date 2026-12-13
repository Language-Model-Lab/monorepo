"""Controlled teacher-forced model decode, with prefill reported separately (K-PLAN-003)."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import torch

from quant.bench.cached_decode import finite_run, preflight, summarize_runs
from quant.bench.e2e import teacher_forced_run
from quant.bench.report import RESULTS, write_csv, write_invalid_report, write_json
from quant.bench.telemetry import TelemetrySampler, environment, is_stable, stability, window
from quant.decode_workloads import DTYPES, PINNED_REVISION, load_or_create_workload, workload_tensors
from quant.loading import load_int8_model
from quant.precision import ieee_fp32_matmul
from quant.provenance import source_identity
from quant.surgery import set_backend_


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--backends", nargs="+", choices=["reference", "cuda", "cuda_v1"],
                        default=["reference", "cuda", "cuda_v1"])
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--prompt-set", choices=["packaged", "extended"], default="extended")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--workload-file", type=Path)
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    parser.add_argument("--expect-aggregate")
    args = parser.parse_args()
    if (args.tokens < 2 or args.runs < 1 or args.warmup < 0 or args.max_attempts < args.runs
            or not 0 <= args.threshold <= 1 or len(set(args.backends)) != len(args.backends)):
        parser.error("need tokens >= 2, runs >= 1, warmup >= 0, max-attempts >= runs, unique backends, threshold [0,1]")
    stem = f"cached_decode_{args.dtype}"
    result = {"label": "teacher-forced model decode", "args": vars(args), "attempts": [], "preflight": {},
              "source_start": source_identity()}
    rows = result["attempts"]
    sampler = None
    try:
        if args.expect_aggregate and result["source_start"]["aggregate_sha256"] != args.expect_aggregate:
            raise ValueError("source aggregate differs from --expect-aggregate")
        result["environment"] = environment()
        dtype = DTYPES[args.dtype]
        model, tokenizer = load_int8_model(dtype, revision=args.revision)
        path = args.workload_file or args.out_dir / f"workload_{args.prompt_set}_{args.dtype}_{args.tokens}.json"
        workload = load_or_create_workload(path, model, tokenizer, args.dtype, args.revision, args.tokens,
                                           args.prompt_set, replay=args.workload_file is not None)
        result["workload"] = {"path": str(path.resolve()), "sha256": workload["sha256"],
                              "revision": workload["revision"], "tokens": workload["tokens"]}
        for backend in args.backends:
            result["preflight"][backend] = preflight(model, workload, backend, dtype)
            print(f"preflight {backend}: {result['preflight'][backend]['checks']}", flush=True)
        if not all(r["passed"] for r in result["preflight"].values()):
            raise ValueError("correctness preflight failed; no timing summary is permitted")
        prompts, continuations = workload_tensors(workload)
        prepared = [(p.to(model.device), c.to(model.device)) for p, c in zip(prompts, continuations)]
        with ieee_fp32_matmul() as policy, TelemetrySampler() as sampler:
            result["matmul_policy"] = policy
            for entry, (prompt, continuation) in zip(workload["prompts"], prepared):
                for backend in args.backends:
                    set_backend_(model, backend)
                    for _ in range(args.warmup):
                        teacher_forced_run(model, prompt, continuation)
                counts = dict.fromkeys(args.backends, 0)
                for round_index in range(args.max_attempts):
                    offset = round_index % len(args.backends)
                    order = args.backends[offset:] + args.backends[:offset]
                    for backend in order:
                        if counts[backend] >= args.runs:
                            continue
                        set_backend_(model, backend)
                        run = teacher_forced_run(model, prompt, continuation)
                        sampler.wait_until(run["t1"])
                        stab = stability(window(sampler.samples(), run["t0"], run["t1"]))
                        accepted = finite_run(run) and is_stable(stab, args.threshold)
                        rows.append({"prompt_id": entry["id"], "backend": backend, "round": round_index,
                                     **run, "stability": stab, "accepted": accepted})
                        counts[backend] += int(accepted)
                        print(f"{entry['id']}/{backend}: {run['decode_tok_s']:.2f} tok/s, accepted {counts[backend]}",
                              flush=True)
                    if all(n >= args.runs for n in counts.values()):
                        break
                if any(n < args.runs for n in counts.values()):
                    raise ValueError(f"{entry['id']}: exhausted retries: {counts}")
        result["telemetry"] = [asdict(s) for s in sampler.samples()]
        summary = summarize_runs(rows, workload, args.backends, args.runs)
        result["source_end"] = source_identity()
        if result["source_end"] != result["source_start"]:
            raise ValueError("source changed during the run")
        write_json(args.out_dir / f"{stem}.json", {**result, "valid": True, "summary": summary})
        write_csv(args.out_dir / f"{stem}.csv", rows)
        lines = [f"# Teacher-forced model decode: {args.dtype}",
                 "Synchronized wall timing; separate prefill and cached decode. Fixed replay, no sampling. "
                 "Median [IQR]; CUDA-event timings and telemetry are retained in JSON.",
                 "| Prompt | Backend | Prefill ms | Decode ms/step | Decode tok/s | Speedup vs reference | vs v0 |",
                 "|---|---|---|---|---|---|---|"]
        for s in summary:
            metrics = [f"{s[k]['median']:.3f} [{s[k]['iqr']:.3f}]"
                       for k in ("prefill_wall_ms", "decode_ms_per_step", "decode_tok_s")]
            ratios = ["—" if s[k] is None else f"{s[k]:.3f}×"
                      for k in ("speedup_vs_reference", "speedup_vs_v0")]
            lines.append(f"| {s['prompt_id']} | {s['backend']} | " + " | ".join(metrics + ratios) + " |")
        (args.out_dir / f"{stem}.md").write_text("\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:]) + "\n")
        return 0
    except Exception as exc:
        result["source_end"] = source_identity()
        if sampler is not None:
            result["telemetry"] = [asdict(s) for s in sampler.samples()]
        print(f"INVALID: {exc}", file=sys.stderr)
        return write_invalid_report(args.out_dir, stem, str(exc), result)


if __name__ == "__main__":
    sys.exit(main())
