S"""Matched original-FP16 versus INT8 teacher-forced model decode (K-PLAN-004).

One fresh measurement process per candidate/block. All correctness preflights finish first.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import uuid

import torch

from quant.bench.e2e import teacher_forced_run
from quant.bench.fp16_comparison import (CANDIDATES, candidate_preflight, check_worker, load_candidate,
                                        prepare_runtime, read_workload, schedule, summarize_comparison, valid_attempt,
                                        verify_candidate)
from quant.bench.report import RESULTS, write_csv, write_invalid_report, write_json
from quant.bench.telemetry import TelemetrySampler, environment, is_stable, stability, window
from quant.decode_workloads import PINNED_REVISION, workload_tensors
from quant.precision import ieee_fp32_matmul, matmul_policy
from quant.provenance import source_identity

STEM = "fp16_comparison"
DEFAULT_WORKLOAD = (Path(__file__).resolve().parents[2] / "documentation/artifacts/2026-11-24-k-plan-003/"
                    "diagnosis/workload_extended_float16_64.json")


@torch.no_grad()
def worker(args):
    result = {"campaign_id": args._campaign_id, "phase": args._phase, "candidate": args._candidate,
              "block": args._block, "source_start": source_identity(), "revision": PINNED_REVISION,
              "dtype": "float16", "attn_implementation": "sdpa", "attempts": []}
    sampler = None
    try:
        if result["source_start"]["aggregate_sha256"] != args.expect_aggregate:
            raise ValueError("worker source differs from --expect-aggregate")
        result["environment_start"] = environment()
        model, tokenizer = load_candidate(args._candidate)
        torch.cuda.synchronize(model.device)
        # Capture the loaded model before validation, input preparation, or any forward pass.
        resident = torch.cuda.memory_allocated(model.device)
        result["resident_allocated_bytes"] = resident
        result["model_checks"] = verify_candidate(model, args._candidate, expected_linears=196)
        prepare_runtime(args._candidate)
        workload = read_workload(args.workload_file, tokenizer)
        result["workload_sha256"] = workload["sha256"]
        if workload["sha256"] != args._workload_sha256:
            raise ValueError("worker workload changed")
        with ieee_fp32_matmul() as policy:
            result["matmul_policy"] = policy
            if args._phase == "preflight":
                result["preflight"] = candidate_preflight(model, workload, args._candidate)
                if not result["preflight"]["passed"]:
                    raise ValueError("correctness preflight failed")
            else:
                prompts, continuations = workload_tensors(workload)
                prepared = [(p.to(model.device), c.to(model.device)) for p, c in zip(prompts, continuations)]
                with TelemetrySampler() as sampler:
                    for entry, (prompt, continuation) in zip(workload["prompts"], prepared):
                        for _ in range(args.warmup):
                            teacher_forced_run(model, prompt, continuation)
                        accepted = 0
                        for attempt in range(args.max_attempts // 2):
                            run = teacher_forced_run(model, prompt, continuation)
                            sampler.wait_until(run["t1"])
                            stab = stability(window(sampler.samples(), run["t0"], run["t1"]))
                            row = {"prompt_id": entry["id"], "backend": args._candidate,
                                   "block": args._block, "attempt": attempt, **run,
                                   "resident_allocated_bytes": resident,
                                   "peak_growth_bytes": run["peak_allocated_bytes"] - resident,
                                   "stability": stab}
                            row["accepted"] = valid_attempt(row) and is_stable(stab, args.threshold)
                            result["attempts"].append(row)
                            accepted += int(row["accepted"])
                            print(f"block {args._block}/{entry['id']}/{args._candidate}: "
                                  f"{run['decode_tok_s']:.2f} tok/s, accepted {accepted}/{args.runs // 2}",
                                  flush=True)
                            if accepted == args.runs // 2:
                                break
                        if accepted != args.runs // 2:
                            raise ValueError(f"{entry['id']}: exhausted retries ({accepted}/{args.runs // 2})")
            result["matmul_policy_end"] = matmul_policy()
        result["source_end"] = source_identity()
        result["environment_end"] = environment()
        check_worker({**result, "valid": True}, campaign_id=args._campaign_id, source=result["source_start"],
                     workload_hash=args._workload_sha256, phase=args._phase, candidate=args._candidate,
                     block=args._block)
        result["valid"] = True
        code = 0
    except (Exception, KeyboardInterrupt) as exc:
        result.update(valid=False, reason=f"{type(exc).__name__}: {exc}", source_end=source_identity())
        print(f"INVALID worker: {result['reason']}", file=sys.stderr, flush=True)
        code = 1
    if sampler is not None:
        result["telemetry"] = [asdict(s) for s in sampler.samples()]
    write_json(args._report, result)
    return code


def launch_worker(args, *, campaign_id, phase, candidate, block, report_path, source, workload_hash):
    command = [sys.executable, str(Path(__file__).resolve()), "--workload-file", str(args.workload_file.resolve()),
               "--runs", str(args.runs), "--warmup", str(args.warmup), "--max-attempts", str(args.max_attempts),
               "--threshold", str(args.threshold), "--expect-aggregate", source["aggregate_sha256"],
               "--_campaign-id", campaign_id, "--_phase", phase, "--_candidate", candidate,
               "--_block", str(block), "--_report", str(report_path.resolve()),
               "--_workload-sha256", workload_hash]
    with report_path.with_suffix(".log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    # Even a failed worker's attempts must survive in the campaign report.
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    return completed.returncode, report


def markdown(summary):
    lines = ["# Original FP16 versus INT8: teacher-forced model decode", "",
             "Synchronized wall timing; ten fixed prompts, separate prefill and 63 cached steps. "
             "Median [IQR]. Ratios above one favor the candidate. Block results, CUDA events, "
             "all attempts and telemetry are retained in JSON. This is not sampled generation or TTFT.", "",
             "| Prompt | Candidate | Prefill ms | Decode tok/s | Prefill vs FP16 | Decode vs FP16 | "
             "Resident MiB | Peak MiB | Peak growth MiB | Peak saving vs FP16 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        prefill, decode = row["prefill_wall_ms"], row["decode_tok_s"]
        lines.append(f"| {row['prompt_id']} | {row['backend']} | {prefill['median']:.2f} [{prefill['iqr']:.2f}] | "
                     f"{decode['median']:.2f} [{decode['iqr']:.2f}] | {row['prefill_speedup_vs_fp16']:.3f}× | "
                     f"{row['decode_speedup_vs_fp16']:.3f}× | "
                     f"{row['resident_allocated_bytes']['median']/2**20:.1f} | "
                     f"{row['peak_allocated_bytes']/2**20:.1f} | {row['peak_growth_bytes']/2**20:.1f} | "
                     f"{100*row['peak_memory_saving_vs_fp16']:.1f}% |")
    return "\n".join(lines) + "\n"


def campaign(args):
    result = {"label": "teacher-forced model decode", "campaign_id": uuid.uuid4().hex,
              "args": vars(args).copy(), "source_start": source_identity(), "workers": [], "attempts": [],
              "candidate_order": [{"block": b, "candidate": c} for b, c in schedule()]}
    try:
        source = result["source_start"]
        if source is None or (args.expect_aggregate and source["aggregate_sha256"] != args.expect_aggregate):
            raise ValueError("source aggregate differs from --expect-aggregate or checkout is unavailable")
        workload = read_workload(args.workload_file)
        result["workload"] = workload
        # Preserve exact content, and have every child read the campaign's frozen copy.
        worker_dir = args.out_dir / "workers" / result["campaign_id"]
        worker_dir.mkdir(parents=True)
        args.workload_file = worker_dir / "workload.json"
        write_json(args.workload_file, workload)
        tasks = [("preflight", -1, c) for c in CANDIDATES] + [("measure", b, c) for b, c in schedule()]
        env, policy = None, None
        for phase, block, candidate in tasks:
            report_path = worker_dir / f"{phase}_{block}_{candidate}.json"
            print(f"{phase} block={block} candidate={candidate}", flush=True)
            code, report = launch_worker(args, campaign_id=result["campaign_id"], phase=phase,
                                         candidate=candidate, block=block, report_path=report_path,
                                         source=source, workload_hash=workload["sha256"])
            result["workers"].append({"path": str(report_path.resolve()), "returncode": code, "report": report})
            result["attempts"].extend(report.get("attempts", []))
            if code:
                raise ValueError(f"{phase}/{block}/{candidate} worker failed: {report.get('reason', code)}")
            check_worker(report, campaign_id=result["campaign_id"], source=source,
                         workload_hash=workload["sha256"], phase=phase, candidate=candidate,
                         block=block, environment=env, policy=policy)
            env, policy = report["environment_start"], report["matmul_policy"]
        result["summary"], result["blocks"] = summarize_comparison(result["attempts"], workload, args.runs,
                                                                    args.max_attempts, args.threshold)
        result["source_end"] = source_identity()
        if result["source_end"] != source:
            raise ValueError("campaign source changed")
        write_json(args.out_dir / f"{STEM}.json", {**result, "valid": True})
        write_csv(args.out_dir / f"{STEM}.csv", result["attempts"])
        (args.out_dir / f"{STEM}.md").write_text(markdown(result["summary"]))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        result["source_end"] = source_identity()
        result["blocks"] = []
        reason = f"{type(exc).__name__}: {exc}"
        print(f"INVALID: {reason}", file=sys.stderr, flush=True)
        return write_invalid_report(args.out_dir, STEM, reason, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-file", type=Path, default=DEFAULT_WORKLOAD)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    parser.add_argument("--expect-aggregate")
    # Internal subprocess protocol. Each invocation is launched with sys.executable, without a shell.
    parser.add_argument("--_phase", choices=["preflight", "measure"], help=argparse.SUPPRESS)
    parser.add_argument("--_candidate", choices=CANDIDATES, help=argparse.SUPPRESS)
    parser.add_argument("--_block", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--_campaign-id", help=argparse.SUPPRESS)
    parser.add_argument("--_workload-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--_report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.runs < 2 or args.runs % 2 or args.max_attempts < args.runs or args.max_attempts % 2
            or args.warmup < 0 or not 0 <= args.threshold <= 1):
        parser.error("runs and max-attempts must be positive/even, max-attempts >= runs, warmup >= 0, threshold [0,1]")
    if args._phase:
        if (not all((args._candidate, args._campaign_id, args._workload_sha256, args._report,
                     args.expect_aggregate)) or args._block not in ((-1,) if args._phase == "preflight" else (0, 1))):
            parser.error("incomplete internal worker arguments")
        return worker(args)
    return campaign(args)


if __name__ == "__main__":
    sys.exit(main())
