from kernel_backend.schemas import (
    GenerationSettings,
    InterventionSettings,
    GenerateRequest,
    GenerateResponse,
    ExperimentConfiguration,
    MLPScalingSettings,
    AttentionScalingSettings
    )
from kernel_backend.generation import GenerationResult
import torch
from kernel_backend import generation
from unittest.mock import MagicMock
import pytest

class FakeTokenizer:
    def __init__(self, decoded_text):
        self.decoded_text = decoded_text

    def decode(self, sequence, skip_special_tokens=True):
        return self.decoded_text

def test_SentenceBoundaryCriteria_good_end_char():
    fake_tokenizer = FakeTokenizer("This is a complete sentence.")
    criteria = generation.SentenceBoundaryCriteria(
        tokenizer=fake_tokenizer,
        prompt_length=3,
        soft_limit=5,
        )

    input_ids = torch.tensor([[10, 20, 30, 101, 102, 103, 104, 105]])
    result = criteria(input_ids, scores=None)
    assert result == True

def test_SentenceBoundaryCriteria_short_input():
    fake_tokenizer = FakeTokenizer("This is a complete sentence.")
    criteria = generation.SentenceBoundaryCriteria(
        tokenizer=fake_tokenizer,
        prompt_length=3,
        soft_limit=5,
        )

    input_ids = torch.tensor([[10, 20, 30, 101, 102, 103, 104]])
    result = criteria(input_ids, scores=None)
    assert result == False

def test_SentenceBoundaryCriteria_no_end_char():
    fake_tokenizer = FakeTokenizer("This is an incomplete sentence")
    criteria = generation.SentenceBoundaryCriteria(
        tokenizer=fake_tokenizer,
        prompt_length=3,
        soft_limit=5,
        )
    input_ids = torch.tensor([[10, 20, 30, 101, 102, 103, 104, 105]])
    result = criteria(input_ids, scores=None)
    assert result == False

    input_ids = torch.tensor([[10, 20, 30, 101, 102, 103, 104]])
    result = criteria(input_ids, scores=None)
    assert result == False

def test_run_generation_no_intervention(monkeypatch):
    model = MagicMock()
    tokenizer = MagicMock()
    streamer = MagicMock()
    prompt = "test"
    generation_settings = GenerationSettings()
    request = ExperimentConfiguration(generation=generation_settings)

    handle = MagicMock()
    
    def fake_generate_text(model, tokenizer, system_prompt, prompt, settings, streamer):
        return GenerationResult(
            generated_text="fake response",
            latency_ms=100.0,
            num_generated_tokens=20,
            tokens_per_second=200.0,
        )

    monkeypatch.setattr(
        generation,
        "generate_text",
        fake_generate_text,
    )

    model_response = generation.run_generation(
                        model=model, 
                        tokenizer=tokenizer,
                        prompt=prompt,
                        request=request,
                        streamer = streamer
                        )

    assert model_response.generated_text == "fake response"
    assert model_response.latency_ms == 100.0
    assert model_response.num_generated_tokens == 20
    assert model_response.tokens_per_second == 200.0

def test_run_generation_mlp_intervention(monkeypatch):
    model = MagicMock()
    tokenizer = MagicMock()
    streamer = MagicMock()
    prompt = "test"
    generation_settings = GenerationSettings()
    intervention_settings = MLPScalingSettings(
                                                type="mlp", 
                                                layers=[0,1,2,3],
                                                proportion=0.5,
                                                seed=42)
    request = ExperimentConfiguration(
                                        generation=generation_settings, 
                                        intervention=intervention_settings
                                        )

    handle = MagicMock()

    def fake_add_mlp_scaling(model, layer_idx, proportion, seed, scale):
        return handle, None, layer_idx, proportion

    def fake_generate_text(model, tokenizer, system_prompt, prompt, settings, streamer):
        return GenerationResult(
            generated_text="fake response",
            latency_ms=100.0,
            num_generated_tokens=20,
            tokens_per_second=200.0,
        )

    monkeypatch.setattr(
        generation,
        "generate_text",
        fake_generate_text,
    )

    monkeypatch.setattr(
        generation,
        "add_mlp_scaling",
        fake_add_mlp_scaling,
    )

    model_response = generation.run_generation(
                        model=model, 
                        tokenizer=tokenizer,
                        prompt=prompt,
                        request=request,
                        streamer=streamer,
                        )

    assert handle.remove.call_count == 4

def test_run_generation_attention_intervention(monkeypatch):
    model = MagicMock()
    tokenizer = MagicMock()
    prompt = "test"
    generation_settings = GenerationSettings()
    intervention_settings = AttentionScalingSettings(
                                                    type="attention", 
                                                    layers=[0,1,2,3],
                                                    head_idxs=[0,1,2])
    request = ExperimentConfiguration(
                                        generation=generation_settings, 
                                        intervention=intervention_settings
                                        )

    handle = MagicMock()

    def fake_add_head_scaling(model, head_indices, layer_idx, scale):
        return handle, head_indices, layer_idx

    def fake_generate_text(model, tokenizer, system_prompt, prompt, settings, streamer):
        return GenerationResult(
            generated_text="fake response",
            latency_ms=100.0,
            num_generated_tokens=20,
            tokens_per_second=200.0,
        )

    monkeypatch.setattr(
        generation,
        "generate_text",
        fake_generate_text,
    )

    monkeypatch.setattr(
        generation,
        "add_head_scaling",
        fake_add_head_scaling,
    )

    model_response = generation.run_generation(
                        model=model, 
                        tokenizer=tokenizer,
                        prompt=prompt,
                        request=request
                        )

    assert handle.remove.call_count == 4

def test_run_generation_finally_behavior(monkeypatch):
    model = MagicMock()
    tokenizer = MagicMock()
    streamer = MagicMock()
    prompt = "test"
    generation_settings = GenerationSettings()
    intervention_settings = AttentionScalingSettings(
                                                    type="attention", 
                                                    layers=[0,1,2,3],
                                                    head_idxs=[0,1,2])
    request = ExperimentConfiguration(
                                        generation=generation_settings, 
                                        intervention=intervention_settings
                                        )

    handle = MagicMock()

    def fake_add_head_scaling(model, head_indices, layer_idx, scale):
        return handle, head_indices, layer_idx

    def fake_generate_text(model, tokenizer, system_prompt, prompt, settings, streamer):
        raise RuntimeError("generation failed")

    monkeypatch.setattr(
        generation,
        "generate_text",
        fake_generate_text,
    )

    monkeypatch.setattr(
        generation,
        "add_head_scaling",
        fake_add_head_scaling,
    )

    with pytest.raises(RuntimeError):    
        generation.run_generation(
                                model=model, 
                                tokenizer=tokenizer,
                                prompt=prompt,
                                request=request,
                                streamer=streamer
                                )
    assert handle.remove.call_count == 4


def test_abort_criteria_tracks_event():
    import threading

    ev = threading.Event()
    criteria = generation.AbortCriteria(ev)
    input_ids = torch.tensor([[1, 2, 3]])

    assert criteria(input_ids, None).tolist() == [False]
    ev.set()
    assert criteria(input_ids, None).tolist() == [True]


def test_run_generation_cancelled_before_start_cleans_hooks(monkeypatch):
    import threading
    from kernel_backend.errors import GenerationCancelledError

    model = MagicMock()
    tokenizer = MagicMock()
    handle = MagicMock()
    monkeypatch.setattr(generation, "add_head_scaling", lambda **kw: (handle, [0], 0))

    ev = threading.Event()
    ev.set()
    request = ExperimentConfiguration(
        generation=GenerationSettings(),
        intervention=AttentionScalingSettings(type="attention", layers=[0], head_idxs=[0]),
    )

    with pytest.raises(GenerationCancelledError):
        generation.run_generation(model, tokenizer, "test", request, abort_event=ev)

    assert handle.remove.call_count == 1





