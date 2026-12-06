"""K-PLAN-005 WikiText-2 fidelity with verified cached v1 dispatch."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from pathlib import Path
import sys
import time

import pyarrow.parquet as parquet
import torch
from huggingface_hub import hf_hub_download

from quant.bench.cached_decode import preflight
from quant.bench.fp16_comparison import read_workload, verify_candidate
from quant.bench.telemetry import environment
from quant.cached_fidelity import (CTX, DATASET_REVISION, STRIDE, atomic_json, evaluate_window, load_windows,
                                   save_window, summarize, token_hash, windows)
from quant.data import tokenize_corpus
from quant.decode_validation import _qweight_paths
from quant.decode_workloads import PINNED_REVISION
from quant.loading import MODEL_ID, load_int8_model, load_model
from quant.precision import ieee_fp32_matmul, matmul_policy
from quant.provenance import source_identity, workspace_root

DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"
DEFAULT_WORKLOAD = Path("documentation/artifacts/2026-11-24-k-plan-003/diagnosis/") / "workload_extended_float16_64.json"


@torch.no_grad()
def evaluate(args, directory):
    results_path = directory / "report.json"
    source = source_identity()
    report = {"valid": False, "complete": False, "mode": "pilot" if args.pilot else "full",
              "source_start": source, "completed_windows": 0, "state": "starting"}
    try:
        if not source or (args.expect_aggregate and source["aggregate_sha256"] != args.expect_aggregate):
            raise ValueError("source does not match the requested aggregate")
        checkpoints = directory / "windows"
        if not args.resume and any(checkpoints.glob("*.json")):
            raise ValueError("window checkpoints exist; pass --resume or use a new output directory")
        atomic_json(results_path, report)
        env = environment()
        report["environment"] = env
        fp16, tokenizer = load_model(torch.float16, revision=PINNED_REVISION, attn_implementation="sdpa")
        int8, _ = load_int8_model(torch.float16, revision=PINNED_REVISION, attn_implementation="sdpa")
        verify_candidate(fp16, "fp16", expected_linears=196)
        verify_candidate(int8, "reference", expected_linears=196)
        if fp16.device != int8.device:
            raise ValueError("corpus candidates must reside on the same device")
        corpus_path = Path(hf_hub_download(DATASET, f"{CONFIG}/test-00000-of-00001.parquet",
                                           repo_type="dataset", revision=DATASET_REVISION))
        texts = parquet.read_table(corpus_path, columns=["text"])["text"].to_pylist()
        ids = tokenize_corpus(tokenizer, "\n\n".join(texts))
        plan = list(windows(ids.numel()))
        if (ids.numel(), len(plan)) != (299078, 584):
            raise ValueError(f"unexpected pinned corpus dimensions: {ids.numel()} tokens, {len(plan)} windows")
        if args.pilot:
            plan = plan[:16]
        workload = read_workload(args.workload_file, tokenizer)
        paths = sorted(_qweight_paths(int8).values())
        with ieee_fp32_matmul() as policy:
            identity = {
                "schema_version": 1, "source": source, "dataset": DATASET, "dataset_config": CONFIG,
                "dataset_split": "test", "dataset_revision": DATASET_REVISION, "corpus_tokens": ids.numel(),
                "dataset_parquet_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
                "corpus_token_sha256": token_hash(ids), "context": CTX, "stride": STRIDE,
                "model": MODEL_ID, "checkpoint": PINNED_REVISION, "dtype": "float16", "attention": "sdpa",
                "policy": policy, "preflight_workload_sha256": workload["sha256"],
                "device": {key: env[key] for key in ("gpu_uuid", "driver", "torch", "torch_cuda", "transformers")},
                "mode": report["mode"], "planned_windows": len(plan),
            }
            report["identity"] = identity
            records = load_windows(checkpoints, plan, identity, paths) if args.resume else []
            report["completed_windows"] = len(records)
            starts = directory / "sessions"
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            preflights = {}
            for name, model, backend in (("fp16", fp16, "reference"), ("int8_ref", int8, "reference"),
                                         ("int8_v1", int8, "cuda_v1")):
                checked = preflight(model, workload, backend, torch.float16)
                preflights[name] = checked
                print("preflight", name, checked["checks"], flush=True)
            atomic_json(starts / f"{stamp}.json", {"identity": identity, "environment": env,
                                                  "preflight": preflights, "resume_from": len(records)})
            if not all(p["passed"] for p in preflights.values()):
                raise ValueError("saved-workload FP16 preflight failed")
            report.update(state="scoring", preflight={k: v["checks"] for k, v in preflights.items()})
            atomic_json(results_path, report)
            ids = ids.to(fp16.device)
            for index, window in enumerate(plan[len(records):], start=len(records)):
                start = time.monotonic()
                metrics = evaluate_window(fp16, int8, ids, window, paths)
                if matmul_policy() != policy or source_identity() != source:
                    raise ValueError("source or numerical policy changed during evaluation")
                records.append(save_window(checkpoints, index, window, identity, metrics))
                report["completed_windows"] = len(records)
                print(f"{index + 1}/{len(plan)} windows, targets [{window.first_target},{window.end}), "
                      f"{time.monotonic() - start:.1f}s", flush=True)
            summary = summarize(records, fp16.config.vocab_size)
            if (summary["scored"] != plan[-1].end - 1 or
                    summary["v1_calls"] != sum(w.single_token_calls for w in plan) * len(paths)):
                raise ValueError("invalid aggregate target or dispatch coverage")
        report["source_end"] = source_identity()
        if report["source_end"] != source:
            raise ValueError("source changed during evaluation")
        report.update(valid=True, complete=not args.pilot, state="finished", summary=summary)
        atomic_json(results_path, report)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        report.update(valid=False, complete=False, state="failed",
                      reason=f"{type(exc).__name__}: {exc}", source_end=source_identity())
        report.pop("summary", None)
        atomic_json(results_path, report)
        print(report["reason"], file=sys.stderr, flush=True)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workload-file", type=Path, default=None)
    parser.add_argument("--expect-aggregate")
    parser.add_argument("--pilot", action="store_true", help="score only the first 16 original windows")
    parser.add_argument("--resume", action="store_true", help="reuse the verified contiguous window prefix")
    args = parser.parse_args()
    if args.workload_file is None:
        root = workspace_root()
        if root is None:
            parser.error("--workload-file is required outside a workspace checkout")
        args.workload_file = root / DEFAULT_WORKLOAD
    directory = args.out_dir / ("pilot" if args.pilot else "full")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"an evaluation is already writing to {directory}", file=sys.stderr)
            return 1
        return evaluate(args, directory)


if __name__ == "__main__":
    sys.exit(main())
