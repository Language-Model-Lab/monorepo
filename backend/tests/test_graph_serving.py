from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import BatchEncoding

from kernel_backend import generation
from kernel_backend.errors import GenerationCancelledError, InvalidHeadError
from kernel_backend.schemas import ExperimentConfiguration, GenerationSettings
from kernel_backend.streaming import TimedTextStreamer


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"]
        return BatchEncoding({"input_ids": torch.tensor([[0, 1]])})

    def decode(self, ids, **kwargs):
        return "".join({2: "hello", 3: " world", 4: "."}.get(int(token), "") for token in ids)


class FakeSession:
    def __init__(self, tokens, eos_ids):
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=eos_ids))
        self.tokens = iter(tokens)
        self.steps = 0

    def next_logits(self):
        logits = torch.full((1, 1, 7), -10.0, dtype=torch.float16)
        logits[0, 0, next(self.tokens)] = 10
        return logits

    def prefill(self, ids):
        return self.next_logits()

    def step(self, token):
        self.steps += 1
        return self.next_logits()


@pytest.mark.parametrize("eos", [5, 6])
def test_graph_stream_preserves_first_token_and_final_flush(eos):
    tokenizer = Tokenizer()
    streamer = TimedTextStreamer(tokenizer, skip_prompt=True)
    settings = GenerationSettings(max_new_tokens=8)
    session = FakeSession([2, 3, eos], [5, 6])
    prompt = torch.tensor([[0, 1]])
    output = generation.graph_generate(
        session, prompt, settings, generation.SentenceBoundaryCriteria(tokenizer, 2, 8),
        generation.TokenTiming(streamer), None, False,
    )
    assert output.tolist() == [[0, 1, 2, 3, eos]]
    assert list(streamer) == ["", "hello ", "", "world"]
    assert streamer.first_text_at is not None
    assert session.steps == 2


@pytest.mark.parametrize(("penalty", "expected"), [(1.0, 1), (1.1, 2)])
def test_exact_capacity_with_one_token_uses_prompt_history_and_no_replay(penalty, expected):
    settings = GenerationSettings(max_new_tokens=1, repetition_penalty=penalty)
    request = ExperimentConfiguration(generation=settings)
    prompt = torch.ones((1, generation.GRAPH_CAPACITY - 1), dtype=torch.long)
    session = FakeSession([], 6)
    session.prefill = Mock(return_value=torch.tensor([[[0, 10, 9.5, 0, 0, 0, 0]]]))
    assert generation.graph_eligible(request, prompt.shape[-1])
    assert not generation.graph_eligible(request, prompt.shape[-1] + 1)
    output = generation.graph_generate(
        session, prompt, settings, generation.SentenceBoundaryCriteria(Tokenizer(), prompt.shape[-1], 1),
        generation.TokenTiming(None), None, False,
    )
    assert output[0, -1].item() == expected
    assert session.steps == 0


@pytest.mark.parametrize(("intervention", "eligible"), [
    (None, True),
    ({"type": "attention", "layers": [0], "head_idxs": [1], "scale": 0.5}, True),
    ({"type": "attention_noise", "layers": [0], "head_idxs": [1], "sigma": 0.1}, False),
    ({"type": "mlp_noise", "layers": [0], "sigma": 0.1}, False),
])
def test_sampled_graph_routing(intervention, eligible):
    configuration = ExperimentConfiguration(
        generation=GenerationSettings(do_sample=True, seed=42),
        intervention=intervention,
    )
    assert generation.graph_eligible(configuration, 10) is eligible
    assert not generation.graph_eligible(configuration, generation.GRAPH_CAPACITY)


def test_invalid_target_takes_precedence_over_capture(monkeypatch):
    request = ExperimentConfiguration(
        generation=GenerationSettings(),
        intervention={"type": "attention", "layers": [0], "head_idxs": [2], "scale": 1},
    )
    model = SimpleNamespace(device="cpu", config=SimpleNamespace(num_hidden_layers=1, num_attention_heads=2))
    capture = Mock()
    monkeypatch.setattr(generation, "capture_session", capture)
    with pytest.raises(InvalidHeadError):
        generation.run_generation(model, Tokenizer(), "example", request, graph_sessions={})
    capture.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_eager_scratch_scope_and_cleanup(monkeypatch, fail):
    events = []

    @contextmanager
    def scratch(model):
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    class Model(torch.nn.Module):
        def forward(self):
            events.append("forward")
            if fail:
                raise ValueError("first forward failed")

    model = Model()
    monkeypatch.setattr(generation, "fp16_prefill_scratch", scratch)
    if fail:
        with pytest.raises(ValueError, match="first forward failed"), generation.eager_scratch_prefill(model):
            model()
        assert events == ["enter", "forward", "exit"]
    else:
        with generation.eager_scratch_prefill(model):
            model()
            model()
        assert events == ["enter", "forward", "exit", "forward"]
    assert not model._forward_pre_hooks
    assert not model._forward_hooks


@pytest.mark.parametrize(("soft_limit", "tokens", "expected", "steps"), [
    (3, [2, 3, 4], [2, 3, 4], 2),
    (4, [2, 3, 2, 3, 4, 2], [2, 3, 2, 3, 4], 4),
    (4, [2, 3, 2, 3, 2, 4], [2, 3, 2, 3, 2], 4),
])
def test_graph_honors_sentence_and_hard_stops(soft_limit, tokens, expected, steps):
    settings = GenerationSettings(max_new_tokens=soft_limit)
    session = FakeSession(tokens, [5, 6])
    prompt = torch.tensor([[0, 1]])
    output = generation.graph_generate(
        session, prompt, settings, generation.SentenceBoundaryCriteria(Tokenizer(), 2, soft_limit),
        generation.TokenTiming(None), None, False,
    )
    assert output.tolist() == [[0, 1] + expected]
    assert session.steps == steps


def test_graph_replay_error_clears_masks_and_keeps_original_cause():
    request = ExperimentConfiguration(generation=GenerationSettings())
    model = SimpleNamespace(device="cpu")
    session = FakeSession([2], [5, 6])
    session.masks = Mock()
    session.step = Mock(side_effect=ValueError("replay failed"))
    sessions = {"fp16": session}
    with pytest.raises(RuntimeError, match="Static decode failed") as error:
        generation.run_generation(model, Tokenizer(), "example", request, graph_sessions=sessions)
    assert isinstance(error.value.__cause__, ValueError)
    assert session.masks.reset.call_count == 2


def test_graph_cancelled_after_prefill_publishes_no_tokens():
    request = ExperimentConfiguration(generation=GenerationSettings())
    abort = Event()
    model = SimpleNamespace(device="cpu")
    session = FakeSession([2], [5, 6])
    session.masks = Mock()
    prefill = session.prefill

    def abort_during_prefill(ids):
        abort.set()
        return prefill(ids)

    session.prefill = abort_during_prefill
    streamer = TimedTextStreamer(Tokenizer(), skip_prompt=True)
    with pytest.raises(GenerationCancelledError):
        generation.run_generation(
            model, Tokenizer(), "example", request, streamer, abort,
            graph_sessions={"fp16": session},
        )
    assert streamer.text_queue.empty()
    assert session.masks.reset.call_count == 2


def test_static_capture_error_uses_existing_http_and_stream_errors(monkeypatch):
    import json

    from fastapi.testclient import TestClient

    from kernel_backend import api
    from kernel_backend import model as model_module
    from kernel_backend.worker import GPUWorker

    worker = GPUWorker(pilot=False)
    model = SimpleNamespace(device="cpu")
    monkeypatch.setattr(model_module, "load_model", lambda name: (model, Tokenizer()))
    worker.start()
    monkeypatch.setattr(worker, "graph_pilot", True)
    monkeypatch.setattr(api, "get_worker", lambda: worker)
    capture = Mock(side_effect=ValueError("capture failed"))
    monkeypatch.setattr(generation, "capture_session", capture)
    config = ExperimentConfiguration(generation=GenerationSettings()).model_dump()
    payload = {"prompt": "test", "configuration_a": config, "configuration_b": config}
    try:
        client = TestClient(api.app)
        assert client.post("/generate", json=payload).status_code == 500
        response = client.post("/generate/stream", json=payload)
        assert response.status_code == 200
        events = [json.loads(line) for line in response.text.splitlines()]
        assert [(event["condition"], event["error_type"]) for event in events] == [("a", "runtime_error")]
        assert capture.call_count == 2
        assert not worker.graph_sessions
    finally:
        worker.close()


def test_sampling_processors_and_zero_cutoffs():
    settings = GenerationSettings(do_sample=True, temperature=0.5, top_p=0, top_k=0)
    processors = generation.graph_logits_processors(settings)
    assert [type(processor).__name__ for processor in processors] == [
        "RepetitionPenaltyLogitsProcessor", "TemperatureLogitsWarper", "TopPLogitsWarper",
        "ValidateSamplingScores",
    ]
    scores = processors(torch.tensor([[0]]), torch.tensor([[4.0, 3.9, 2.0]]))
    assert scores.softmax(-1).tolist() == [[0.0, 1.0, 0.0]]


@pytest.mark.parametrize(("top_k", "top_p"), [(0, 0), (3, 0.75), (0, 1)])
def test_graph_sampling_probabilities_match_transformers(top_k, top_p):
    from transformers import GenerationConfig, GenerationMixin

    settings = GenerationSettings(do_sample=True, top_k=top_k, top_p=top_p)
    config = GenerationConfig(
        do_sample=True, top_k=top_k, top_p=top_p, temperature=settings.temperature,
        repetition_penalty=settings.repetition_penalty,
    )
    model = GenerationMixin()
    model.config = SimpleNamespace(is_encoder_decoder=False)
    eager = model._get_logits_processor(config, input_ids_seq_length=2)
    graph = generation.graph_logits_processors(settings)
    scores = torch.tensor([[3.5, -0.5, 3.0, 2.0, -0.1]])
    history = torch.tensor([[0, 1]])
    assert torch.equal(
        eager(history, scores.clone()).softmax(-1), graph(history, scores.clone()).softmax(-1),
    )


def test_graph_seed_is_repeatable_and_isolated():
    def run(seed):
        session = FakeSession([], [])
        logits = torch.zeros((1, 1, 32))
        session.prefill = session.step = lambda _: logits
        return generation.graph_generate(
            session, torch.tensor([[0]]),
            GenerationSettings(max_new_tokens=16, do_sample=True, seed=seed, top_p=1, top_k=0),
            lambda *_: False, generation.TokenTiming(None), None, False,
        )

    original = torch.get_rng_state()
    first = run(42)
    assert not torch.equal(first, run(43))
    assert torch.equal(first, run(42))
    assert torch.equal(original, torch.get_rng_state())


def test_eager_seed_restores_rng_after_cancellation():
    settings = GenerationSettings(do_sample=True, seed=42)
    original = torch.get_rng_state()
    with pytest.raises(GenerationCancelledError), generation.seeded_eager_sampling(settings, torch.device("cpu")):
        first = torch.rand(12)
        raise GenerationCancelledError("cancelled")
    assert torch.equal(original, torch.get_rng_state())
    with generation.seeded_eager_sampling(settings, torch.device("cpu")):
        assert torch.equal(first, torch.rand(12))
    assert torch.equal(original, torch.get_rng_state())


@pytest.mark.parametrize("seed", [True, 42.0, "42", -1, 1 << 53])
def test_seed_validation(seed):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        GenerationSettings(seed=seed)
    assert GenerationSettings(seed=(1 << 53) - 1).seed == (1 << 53) - 1


@pytest.mark.parametrize("endpoint", ["/generate", "/generate/stream"])
def test_nonfinite_scale_returns_422(endpoint):
    import json

    from fastapi.testclient import TestClient

    from kernel_backend.api import app

    config = {
        "generation": {},
        "intervention": {"type": "mlp", "layers": [0], "scale": float("inf")},
    }
    body = json.dumps({"prompt": "test", "configuration_a": config, "configuration_b": config})
    response = TestClient(app).post(endpoint, content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "finite_number"


@pytest.mark.parametrize("endpoint", ["/generate", "/generate/stream"])
def test_out_of_range_scale_returns_422(endpoint):
    from fastapi.testclient import TestClient

    from kernel_backend.api import app

    config = {"generation": {"do_sample": True},
              "intervention": {"type": "mlp", "layers": [0], "scale": 1e40}}
    response = TestClient(app).post(
        endpoint, json={"prompt": "test", "configuration_a": config, "configuration_b": config},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("values", [[float("nan"), 0], [float("inf"), 0], [-float("inf")] * 2])
def test_invalid_sampling_scores_raise_before_multinomial(monkeypatch, values):
    session = FakeSession([], [])
    session.prefill = Mock(return_value=torch.tensor([[values]]))
    sample = Mock()
    monkeypatch.setattr(torch, "multinomial", sample)
    with pytest.raises(RuntimeError, match="Invalid sampling scores"):
        generation.graph_generate(
            session, torch.tensor([[0]]),
            GenerationSettings(do_sample=True, top_k=0, top_p=1),
            lambda *_: False, generation.TokenTiming(None), None, False,
        )
    sample.assert_not_called()


def test_sampling_score_guard_accepts_masked_tokens():
    scores = torch.tensor([[1.0, -float("inf")]])
    assert generation.ValidateSamplingScores()(None, scores) is scores
