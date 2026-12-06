import pytest
from unittest.mock import MagicMock
from kernel_backend import streaming
from kernel_backend.generation import GenerationResult
from kernel_backend.schemas import (
    GenerationSettings,
    ExperimentConfiguration
    )

def test_successful_stream(monkeypatch):
    model = MagicMock()
    tokenizer = MagicMock()
    settings = GenerationSettings()
    configuration = ExperimentConfiguration(generation=settings)
    prompt = "I am a user saying something."

    expected_result = GenerationResult(
        generated_text="Hello world!",
        latency_ms=1000.0,
        num_generated_tokens=3,
        tokens_per_second=3.0,
    )

    def fake_run_generation(model, tokenizer, prompt, request, streamer):
        streamer.on_finalized_text("Hello ")
        streamer.on_finalized_text("world")
        streamer.on_finalized_text("!", stream_end=True)
        return expected_result
    
    monkeypatch.setattr(
        streaming,
        "run_generation",
        fake_run_generation,
    )

    items = list(streaming.stream_generation(
                                model=model,
                                tokenizer=tokenizer,
                                prompt=prompt,
                                request=configuration,
                                )
                            )
    
    assert items == ["Hello ", "world", "!", expected_result]

def test_failed_stream(monkeypatch):
    model = MagicMock()
    tokenizer = MagicMock()
    settings = GenerationSettings()
    configuration = ExperimentConfiguration(generation=settings)
    prompt = "I am a user saying something."

    def fake_run_generation(model, tokenizer, prompt, request, streamer):
        raise RuntimeError("Simulated generation failure")
    
    monkeypatch.setattr(
        streaming,
        "run_generation",
        fake_run_generation,
    )

    with pytest.raises(RuntimeError, match="Simulated generation failure"):    
        items = list(streaming.stream_generation(
                                        model=model,
                                        tokenizer=tokenizer,
                                        prompt=prompt,
                                        request=configuration,
                                        )
                                    )

def test_partially_failed_stream(monkeypatch):
    model = MagicMock()
    tokenizer = MagicMock()
    settings = GenerationSettings()
    configuration = ExperimentConfiguration(generation=settings)
    prompt = "I am a user saying something."   

    def fake_run_generation(model, tokenizer, prompt, request, streamer):
        streamer.on_finalized_text("Hello ")
        streamer.on_finalized_text("world")
        raise RuntimeError("Simulated generation failure")
        
    monkeypatch.setattr(
        streaming,
        "run_generation",
        fake_run_generation,
    )

    items = []
    with pytest.raises(RuntimeError, match="Simulated generation failure"):    
        for item in streaming.stream_generation(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            request=configuration,
        ):
            items.append(item)
                                    
    assert items == ["Hello ", "world", ""]
