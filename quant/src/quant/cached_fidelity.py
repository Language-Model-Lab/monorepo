"""Score the historical sliding windows through real cached decode, with per-window coverage."""

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from quant import gemv
from quant.decode import _check_ids
from quant.decode_validation import UNKNOWN, _qweight_paths, coverage_check
from quant.decode_workloads import content_hash
from quant.surgery import set_backend_

DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CTX, STRIDE = 1024, 512
CACHED = ("fp16", "int8_ref", "int8_v1")
FULL = ("fp16_full", "int8_ref_full")
PAIRS = (("fp16", "int8_ref"), ("fp16", "int8_v1"), ("int8_ref", "int8_v1"),
         ("fp16_full", "int8_ref_full"), ("fp16_full", "fp16"), ("int8_ref_full", "int8_ref"))


@dataclass(frozen=True)
class Window:
    begin: int
    end: int
    first_target: int

    @property
    def prefill(self):
        return self.first_target - self.begin

    @property
    def scored(self):
        return self.end - self.first_target

    @property
    def single_token_calls(self):
        return self.scored - 1 + int(self.prefill == 1)


def windows(tokens, ctx=CTX, stride=STRIDE):
    if tokens < 2 or not 0 < stride < ctx:
        raise ValueError("need two or more tokens and 0 < stride < context")
    prev_end = 1
    for begin in range(0, tokens, stride):
        end = min(begin + ctx, tokens)
        yield Window(begin, end, prev_end)
        if end == tokens:
            break
        prev_end = end


def token_hash(ids):
    return hashlib.sha256(ids.cpu().numpy().astype("<i8", copy=False).tobytes()).hexdigest()


@torch.no_grad()
def cached_window(model, ids, prefill):
    _check_ids("window", ids)
    if not 1 <= prefill < ids.numel():
        raise ValueError("prefill must leave at least one target")
    feed = ids.view(1, -1)
    out = model(input_ids=feed[:, :prefill], use_cache=True, logits_to_keep=1)
    scores = out.logits.new_empty((ids.numel() - prefill, out.logits.shape[-1]))
    scores[0].copy_(out.logits[0, -1])
    cache = out.past_key_values
    for row, query_index in enumerate(range(prefill, ids.numel() - 1), start=1):
        out = model(input_ids=feed[:, query_index:query_index+1], past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        scores[row].copy_(out.logits[0, -1])
    return scores


@contextmanager
def count_variants(model):
    """Attribute the actual wrapper calls by kernel version and weight storage."""
    paths = _qweight_paths(model)
    counts = {"int8_gemv": Counter(), "int8_gemv_v1": Counter()}
    originals = {name: getattr(gemv, name) for name in counts}

    def wrap(name, original):
        def counted(x, qweight, scales, bias=None):
            counts[name][paths.get(qweight.data_ptr(), UNKNOWN)] += 1
            return original(x, qweight, scales, bias)
        return counted

    try:
        for name, original in originals.items():
            setattr(gemv, name, wrap(name, original))
        yield counts
    finally:
        for name, original in originals.items():
            setattr(gemv, name, original)


def check_dispatch(counts, paths=(), steps=0):
    v0 = coverage_check(counts["int8_gemv"], [], 0)
    v1 = coverage_check(counts["int8_gemv_v1"], list(paths) if steps else [], steps)
    if not (v0["passed"] and v1["passed"]):
        raise ValueError(f"incorrect kernel dispatch: v0={v0}, v1={v1}")
    return {"v0": v0["observed_total"], "v1": v1["observed_total"],
            "v1_paths": v1["observed_paths"], "v1_calls_per_path": steps}


def pair_id(a, b):
    return f"{b}_vs_{a}"


def score_logits(logits, targets, pairs=PAIRS, chunk_rows=64):
    """Accumulate statistics over vocabularies in bounded chunks and sync once per metric."""
    if any(rows.ndim != 2 or rows.shape != next(iter(logits.values())).shape
           or rows.shape[0] != targets.numel() for rows in logits.values()):
        raise ValueError("logit rows must align to the same targets and vocabulary")
    nlls = {name: [] for name in logits}
    comparisons = {pair_id(a, b): [] for a, b in pairs}
    for start in range(0, targets.numel(), chunk_rows):
        stop = start + chunk_rows
        batch = {name: rows[start:stop].float() for name, rows in logits.items()}
        target = targets[start:stop, None]
        logp = {name: rows.log_softmax(-1) for name, rows in batch.items()}
        top = {name: rows.argmax(dim=-1) for name, rows in batch.items()}
        for name, lp in logp.items():
            nlls[name].append(torch.stack((-lp.gather(1, target).sum(dtype=torch.float64),
                                          torch.isfinite(lp).all().to(torch.float64))))
        for a, b in pairs:
            kl = (logp[a].exp() * (logp[a] - logp[b])).sum(-1)
            delta = (batch[a] - batch[b]).abs()
            comparisons[pair_id(a, b)].append(torch.stack((
                kl.sum(dtype=torch.float64), kl.max(), (top[a] == top[b]).sum(),
                delta.max(), delta.sum(dtype=torch.float64),
            )))
    models = {}
    for name, values in nlls.items():
        scored_nll, finite_chunks = torch.stack(values).sum(0).tolist()
        if finite_chunks != len(values) or not math.isfinite(scored_nll):
            raise ValueError(f"non-finite logits or likelihood from {name}")
        models[name] = {"nll_sum": scored_nll}
    vs = {}
    for key, chunks in comparisons.items():
        values = torch.stack(chunks)
        total, maximum = values.sum(0).tolist(), values.amax(0).tolist()
        vs[key] = dict(kl_sum=total[0], kl_max=maximum[1], top1_count=int(total[2]),
                       max_abs_logit_diff=maximum[3], abs_logit_diff_sum=total[4])
        if not all(math.isfinite(value) for value in vs[key].values()):
            raise ValueError(f"non-finite comparison for {key}")
    return models, vs


@torch.no_grad()
def evaluate_window(fp16, int8, ids, window, paths):
    batch = ids[window.begin:window.end]
    logits, coverage = {}, {}
    for name, model, backend in (("fp16", fp16, None), ("int8_ref", int8, "reference"),
                                 ("int8_v1", int8, "cuda_v1")):
        if backend is not None:
            set_backend_(model, backend)
        with count_variants(model) as counts:
            logits[name] = cached_window(model, batch, window.prefill)
        coverage[name] = (check_dispatch(counts, paths, window.single_token_calls)
                          if backend == "cuda_v1" else check_dispatch(counts))
    set_backend_(int8, "reference")
    for name, model in (("fp16_full", fp16), ("int8_ref_full", int8)):
        with count_variants(model) as counts:
            out = model(input_ids=batch[None], use_cache=False, logits_to_keep=window.scored + 1)
            logits[name] = out.logits[0, :-1]
        coverage[name] = check_dispatch(counts)
    models, vs = score_logits(logits, batch[window.prefill:])
    return {"scored": window.scored, "coverage": coverage, "models": models, "comparisons": vs}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            json.dump(payload, temp, indent=2, allow_nan=False)
            temp.write("\n")
            temp.flush()
            os.fsync(temp.fileno())
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def save_window(directory, index, window, identity, metrics):
    record = {"index": index, "window": vars(window), "identity": identity, **metrics}
    atomic_json(directory / f"{index:04d}.json", {**record, "sha256": content_hash(record)})
    return record


def _portable_identity(identity):
    if isinstance(identity, dict) and isinstance(identity.get("source"), dict):
        return {**identity, "source": {k: v for k, v in identity["source"].items() if k != "root"}}
    return identity


def load_windows(directory, plan, identity, paths):
    """Recover only a contiguous prefix of correctly attributed checkpoints."""
    records = []
    for index, path in enumerate(sorted(directory.glob("*.json"))):
        if index >= len(plan) or path.name != f"{index:04d}.json":
            raise ValueError("noncontiguous or incompatible window checkpoints")
        record = json.loads(path.read_text())
        digest = record.pop("sha256", None)
        window = plan[index]
        # Verify the original bytes before normalizing historical checkout metadata.
        if (digest != content_hash(record) or _portable_identity(record.get("identity")) != _portable_identity(identity)
                or record.get("index") != index or record.get("window") != vars(window)
                or record.get("scored") != window.scored):
            raise ValueError(f"invalid or incompatible checkpoint {path.name}")
        expected = dict.fromkeys((*CACHED, *FULL), {"v0": 0, "v1": 0, "v1_paths": 0, "v1_calls_per_path": 0})
        expected["int8_v1"] = {"v0": 0, "v1": len(paths) * window.single_token_calls,
                              "v1_paths": len(paths) if window.single_token_calls else 0,
                              "v1_calls_per_path": window.single_token_calls}
        if record.get("coverage") != expected:
            raise ValueError(f"invalid coverage in checkpoint {path.name}")
        records.append(record)
    return records


def summarize(records, vocab_size):
    scored = sum(r["scored"] for r in records)
    if not scored:
        raise ValueError("no scored targets")
    models = {}
    for name in (*CACHED, *FULL):
        nll = math.fsum(r["models"][name]["nll_sum"] for r in records)
        models[name] = {"nll_sum": nll, "mean_nll": nll / scored, "perplexity": math.exp(nll / scored)}
    comparisons = {}
    for a, b in PAIRS:
        key = pair_id(a, b)
        rows = [r["comparisons"][key] for r in records]
        comparisons[key] = {
            "kl_mean": math.fsum(r["kl_sum"] for r in rows) / scored,
            "kl_max": max(r["kl_max"] for r in rows),
            "top1_agreement": sum(r["top1_count"] for r in rows) / scored,
            "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in rows),
            "mean_abs_logit_diff": math.fsum(r["abs_logit_diff_sum"] for r in rows) / (scored * vocab_size),
        }
    return {"scored": scored, "windows": len(records), "models": models, "comparisons": comparisons,
            "v1_calls": sum(r["coverage"]["int8_v1"]["v1"] for r in records)}
