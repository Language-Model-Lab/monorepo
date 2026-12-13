"""Versioned, content-addressed teacher-forced workloads for validation and timing."""

import hashlib
import json
from pathlib import Path

import torch

from quant.data import chat_inputs, load_prompts
from quant.decode import greedy_continuation
from quant.loading import MODEL_ID
from quant.precision import ieee_fp32_matmul

PINNED_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def content_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def prompt_entries(tokenizer, prompt_set):
    return [{**p, "input_ids": chat_inputs(tokenizer, p["text"], enable_thinking=False)["input_ids"][0].tolist()}
            for p in load_prompts(prompt_set)]


def make_workload(model, tokenizer, dtype, revision, tokens=64, prompt_set="extended"):
    if tokens < 2:
        raise ValueError("tokens must be at least 2")
    entries = prompt_entries(tokenizer, prompt_set)
    with ieee_fp32_matmul():
        for entry in entries:
            entry["continuation"] = greedy_continuation(model, torch.tensor(entry["input_ids"]), tokens).tolist()
            entry["sha256"] = content_hash(entry)
    result = {"schema_version": 1, "model_id": MODEL_ID, "revision": revision, "dtype": dtype,
              "tokens": tokens, "prompt_set": prompt_set,
              "chat": {"enable_thinking": False, "add_generation_prompt": True}, "prompts": entries}
    return {**result, "sha256": content_hash(result)}


def read_workload_header(path, *, expected: dict | None = None):
    """Read and integrity-check a saved workload before loading a model or tokenizer."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"replay workload not found: {path}")
    workload = json.loads(path.read_text())
    required = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "chat": {"enable_thinking": False, "add_generation_prompt": True},
    }
    for key, value in required.items():
        if workload.get(key) != value:
            raise ValueError(f"incompatible workload {key}")
    dtype = workload.get("dtype")
    prompt_set = workload.get("prompt_set")
    tokens = workload.get("tokens")
    if dtype not in DTYPES or prompt_set not in ("packaged", "extended") or type(tokens) is not int or tokens < 2:
        raise ValueError("invalid workload header metadata")
    if workload.get("sha256") != content_hash({k: v for k, v in workload.items() if k != "sha256"}):
        raise ValueError("invalid workload hash")
    if expected is not None:
        for key, value in expected.items():
            if value is not None and workload.get(key) != value:
                raise ValueError(f"incompatible workload {key}: got {workload.get(key)!r}, expected {value!r}")
    return workload


def validate_workload(workload, tokenizer, dtype, revision, tokens, prompt_set="extended"):
    expected = {"schema_version": 1, "model_id": MODEL_ID, "revision": revision, "dtype": dtype,
                "tokens": tokens, "prompt_set": prompt_set,
                "chat": {"enable_thinking": False, "add_generation_prompt": True}}
    for key, value in expected.items():
        if workload.get(key) != value:
            raise ValueError(f"incompatible workload {key}")
    if tokens < 2 or workload.get("sha256") != content_hash({k: v for k, v in workload.items() if k != "sha256"}):
        raise ValueError("invalid workload hash or token count")
    entries = workload.get("prompts", [])
    prompts = prompt_entries(tokenizer, prompt_set)
    if len(entries) != len(prompts):
        raise ValueError("incompatible workload prompt count")
    vocab_size = len(tokenizer)
    for entry, prompt in zip(entries, prompts):
        if any(entry.get(k) != v for k, v in prompt.items()):
            raise ValueError("incompatible workload prompt text, ID, or tokenization")
        ids = entry.get("continuation", [])
        if len(ids) != tokens or any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
            raise ValueError("invalid workload continuation")
        if entry.get("sha256") != content_hash({k: v for k, v in entry.items() if k != "sha256"}):
            raise ValueError("invalid workload prompt hash")
    return workload


def load_or_create_workload(path, model, tokenizer, dtype, revision, tokens, prompt_set="extended", *, replay=False):
    path = Path(path)
    if replay or path.exists():
        result = json.loads(path.read_text())
    else:
        result = make_workload(model, tokenizer, dtype, revision, tokens, prompt_set)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    return validate_workload(result, tokenizer, dtype, revision, tokens, prompt_set)


def workload_tensors(workload):
    return ([torch.tensor(p["input_ids"], dtype=torch.int64) for p in workload["prompts"]],
            [torch.tensor(p["continuation"], dtype=torch.int64) for p in workload["prompts"]])
