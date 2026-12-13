import copy

import pytest
import torch

from quant.data import load_prompts
from quant import decode_workloads as workloads
from quant.decode_validation import GATES, run_decode_validation


class Tokenizer:
    def __len__(self):
        return 100


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.setattr(workloads, "prompt_entries", lambda *args: [{"id": "test", "text": "test", "input_ids": [1, 2]}])
    monkeypatch.setattr(workloads, "greedy_continuation", lambda m, p, n: torch.arange(3, 3+n))
    return workloads.make_workload(None, Tokenizer(), "float16", "revision", 4)


def test_extended_prompts_preserve_originals():
    packaged, extended = load_prompts(), load_prompts("extended")
    assert len(packaged) == 8 and len(extended) == 10
    assert extended[:8] == packaged
    assert [p["id"] for p in extended[-2:]] == ["stress_memory", "stress_notes"]


@pytest.mark.parametrize("field,value", [("revision", "other"), ("dtype", "bfloat16"), ("tokens", 5),
                                        ("chat", {}), ("prompt_set", "packaged")])
def test_incompatible_metadata_rejected(frozen, field, value):
    frozen[field] = value
    with pytest.raises(ValueError, match="incompatible"):
        workloads.validate_workload(frozen, Tokenizer(), "float16", "revision", 4)


@pytest.mark.parametrize("change", ["token", "hash", "prompt", "count", "vocab"])
def test_corruption_and_rehashed_wrong_prompts_rejected(frozen, change):
    p = frozen["prompts"][0]
    if change == "token":
        p["continuation"][0] = 9
    elif change == "hash":
        frozen["sha256"] = "wrong"
    elif change == "prompt":
        p["input_ids"][0] = 9
    elif change == "count":
        p["continuation"].pop()
    else:
        p["continuation"][0] = 100
    if change in ("prompt", "count", "vocab"):
        p["sha256"] = workloads.content_hash({k: v for k, v in p.items() if k != "sha256"})
        frozen["sha256"] = workloads.content_hash({k: v for k, v in frozen.items() if k != "sha256"})
    with pytest.raises(ValueError):
        workloads.validate_workload(frozen, Tokenizer(), "float16", "revision", 4)


def test_workload_roundtrip_reuses_exact_tokens(frozen, monkeypatch, tmp_path):
    monkeypatch.setattr(workloads, "make_workload", lambda *args: copy.deepcopy(frozen))
    path = tmp_path / "workload.json"
    first = workloads.load_or_create_workload(path, None, Tokenizer(), "float16", "revision", 4)
    monkeypatch.setattr(workloads, "make_workload", lambda *args: pytest.fail("must replay, not regenerate"))
    second = workloads.load_or_create_workload(path, None, Tokenizer(), "float16", "revision", 4)
    assert first == second
    p, c = workloads.workload_tensors(second)
    assert p[0].tolist() == [1, 2] and c[0].tolist() == [3, 4, 5, 6]


def test_validation_rejects_mismatched_fixed_continuations():
    with pytest.raises(ValueError, match="continuations"):
        run_decode_validation(None, None, [torch.arange(3)], 4, GATES[torch.float16], continuations=[])


def test_missing_replay_is_not_created(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        workloads.load_or_create_workload(path, None, None, "float16", "revision", 4, replay=True)
    assert not path.exists()


def test_read_workload_header_checks_hash_and_expected(frozen, tmp_path):
    import json

    path = tmp_path / "w.json"
    path.write_text(json.dumps(frozen))
    assert workloads.read_workload_header(path, expected={"dtype": "float16", "tokens": 4}) == frozen
    with pytest.raises(ValueError, match="incompatible workload tokens"):
        workloads.read_workload_header(path, expected={"tokens": 16})
    tampered = {**frozen, "sha256": "0" * 64}
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="invalid workload hash"):
        workloads.read_workload_header(path)
