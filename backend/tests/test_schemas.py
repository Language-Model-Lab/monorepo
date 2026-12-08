from kernel_backend.schemas import (
GenerationSuccess,
GenerationError,
GenerationSettings,
InterventionSettings,
GenerateRequest,
GenerateResponse,
ExperimentConfiguration,
MLPScalingSettings,
AttentionScalingSettings,
MLPNoiseSettings,
AttentionNoiseSettings,
StreamSuccess
)

import pytest
from pydantic import ValidationError

def test_valid_generation_settings():
    settings = GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    assert settings.max_new_tokens == 75
    assert settings.do_sample == False
    assert settings.temperature == 0.5
    assert settings.top_k == 22
    assert settings.top_p == 0.5
    assert settings.repetition_penalty == 1.3
    assert settings.enable_thinking == False


def test_invalid_max_tokens():
    with pytest.raises(ValidationError):
        GenerationSettings(max_new_tokens=200)

def test_invalid_top_p():
    with pytest.raises(ValidationError):
        GenerationSettings(top_p=1.01)

def test_valid_MLP_intervention_settings():
    intervention = MLPScalingSettings(
        type="mlp", 
        layers=[0,1,2],
        proportion=0.45,
        seed=100,
        scale=12,
        )

    assert intervention.type == "mlp"
    assert intervention.layers == [0,1,2]
    assert intervention.proportion == 0.45
    assert intervention.seed == 100
    assert intervention.scale == 12

def test_invalid_MLP_intervention_type():
    with pytest.raises(ValidationError):
        MLPScalingSettings(
            type="mlb", 
            layers=[0,1,2],
        )   

def test_invalid_MLP_intervention_layers():
    with pytest.raises(ValidationError):
        MLPScalingSettings(
            type="mlp", 
            layers=[],
        ) 

def test_invalid_MLP_intervention_repeated_layers():
    with pytest.raises(ValidationError):
        MLPScalingSettings(
            type="mlp", 
            layers=[1,1,2],
        ) 

def test_invalid_MLP_noise_intervention_repeated_layers():
    with pytest.raises(ValidationError):
        MLPNoiseSettings(
            type="mlp_noise", 
            layers=[1,1,2],
        ) 

def test_valid_attention_intervention_settings():
    intervention = AttentionScalingSettings(
        type="attention", 
        layers=[0,1,2],
        head_idxs=[0,3,6],
        scale = 12
        )

    assert intervention.type == "attention"
    assert intervention.layers == [0,1,2]
    assert intervention.head_idxs == [0,3,6]
    assert intervention.scale == 12

def test_invalid_attention_intervention_type():
    with pytest.raises(ValidationError):
        AttentionScalingSettings(
            type="attentio", 
            layers=[0,1,2],
            head_idxs=[0,3,6]
        )  

def test_invalid_attention_intervention_layers():
    with pytest.raises(ValidationError):
        AttentionScalingSettings(
            type="attention", 
            layers=[],
            head_idxs=[0,3,6]
        )  

def test_invalid_attention_intervention_repeated_layers():
    with pytest.raises(ValidationError):
        AttentionScalingSettings(
            type="attention", 
            layers=[1,2,3,3],
            head_idxs=[0,3,6]
        )

def test_invalid_attention_intervention_repeated_heads():
    with pytest.raises(ValidationError):
        AttentionScalingSettings(
            type="attention", 
            layers=[1,2,3],
            head_idxs=[0,3,3,6]
        ) 

def test_valid_request():
    generation_a= GenerationSettings(
        max_new_tokens=75, 
        temperature=0.25, 
        top_k=11, 
        top_p=0.25, 
        repetition_penalty=1.55
        )

    intervention_a=MLPScalingSettings(
        type="mlp", 
        layers=[0,1,2,3],
        proportion=0.25,
        seed=42,
        )

    generation_b= GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    intervention_b=AttentionScalingSettings(
        type="attention", 
        layers=[0,1,2],
        head_idxs=[0,1,2]
        )

    config_a = ExperimentConfiguration(
                generation=generation_a, 
                intervention=intervention_a
                )
    config_b = ExperimentConfiguration(
                generation=generation_b, 
                intervention=intervention_b
                )

    request = GenerateRequest(
        prompt="The capital of France is",
        configuration_a= config_a,
        configuration_b=config_b,
    )

    assert request.prompt == "The capital of France is"
    assert request.configuration_a == config_a
    assert request.configuration_b == config_b

def test_valid_request_no_int():
    generation_a= GenerationSettings(
        max_new_tokens=75, 
        temperature=0.25, 
        top_k=11, 
        top_p=0.25, 
        repetition_penalty=1.55
        )

    generation_b= GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    config_a = ExperimentConfiguration(generation=generation_a)
    config_b = ExperimentConfiguration(generation=generation_b)

    request = GenerateRequest(
        prompt="The capital of France is",
        configuration_a= config_a,
        configuration_b=config_b,
    )

    assert request.prompt == "The capital of France is"
    assert request.configuration_a.intervention is None
    assert request.configuration_b.intervention is None
    assert request.configuration_a == config_a
    assert request.configuration_b == config_b


def test_invalid_request_no_prompt():
    with pytest.raises(ValidationError):
        GenerateRequest(
            prompt="",
            generation= GenerationSettings(
            max_new_tokens=75, 
            temperature=0.5, 
            top_k=22, 
            top_p=0.5, 
            repetition_penalty=1.3
            ),
        )

def test_valid_successful_response():
    success_a = GenerationSuccess(
        state = "success",
        text = "result a",
        latency_ms = 123.123,
        num_generated_tokens = 111,
        tokens_per_second = 321.321
        )
    success_b = GenerationSuccess(
        state = "success",
        text = "result b",
        latency_ms = 456.456,
        num_generated_tokens = 222,
        tokens_per_second = 654.654
        )
    response = GenerateResponse(
        condition_a = success_a,
        condition_b = success_b,
    )

    assert response.condition_a.state == "success"
    assert response.condition_b.state == "success"
    assert response.condition_a.text == "result a"
    assert response.condition_b.text == "result b"
    assert response.condition_a.latency_ms == 123.123
    assert response.condition_b.latency_ms == 456.456
    assert response.condition_a.num_generated_tokens == 111
    assert response.condition_b.num_generated_tokens == 222
    assert response.condition_a.tokens_per_second == 321.321
    assert response.condition_b.tokens_per_second == 654.654

def test_error_response():
    error_a = GenerationError(
        state = "error",
        error_type = "error type 1",
        message = "error a"
        )
    error_b = GenerationError(
        state = "error",
        error_type = "error type 2",
        message = "error b"
        )
    response = GenerateResponse(
        condition_a = error_a,
        condition_b = error_b,
    )

    assert response.condition_a.state == "error"
    assert response.condition_b.state == "error"
    assert response.condition_a.error_type == "error type 1"
    assert response.condition_b.error_type == "error type 2"
    assert response.condition_a.message == "error a"
    assert response.condition_b.message == "error b"

def test_generation_settings_extra_fields():
    with pytest.raises(ValidationError):
        GenerationSettings(
            max_new_tokens=75, 
            temperature=0.5, 
            top_k=22, 
            top_p=0.5, 
            repetition_penalty=1.3,
            extra_field = 22,
            )

def test_MLP_intervention_settings_extra_fields():
    with pytest.raises(ValidationError):
        MLPScalingSettings(
            type="mlp", 
            layers=[0,1,2],
            proportion=0.45,
            seed=100,
            extra_field=23,
        )

def test_attention_intervention_settings_extra_fields():
    with pytest.raises(ValidationError):
        AttentionScalingSettings(
            type="attention", 
            layers=[0,1,2],
            head_idxs=[0,1,2],
            extra_field=23,
        )

def test_request_extra_fields():
    generation= GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    intervention=MLPScalingSettings(
        type="mlp", 
        layers=[0,1,2],
        proportion=0.45,
        seed=100,
        )

    with pytest.raises(ValidationError):
        GenerateRequest(
            prompt="The capital of France is",
            generation= generation,
            intervention=intervention,
            extra_field=25,
            )

def test_success_response_extra_fields():
    with pytest.raises(ValidationError):
        GenerationSuccess(
            state = "success",
            text = "result a",
            latency_ms = 123.123,
            num_generated_tokens = 111,
            tokens_per_second = 321.321,
            extra_field=23
            )

def test_MLP_intervention_discriminator():
    settings = GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    config = ExperimentConfiguration(
        generation=settings,
        intervention={
        "type": "mlp",
        "layers": [0],
        "proportion": 0.25,
        "seed": 42,
    },
    )

    assert isinstance(config.intervention, MLPScalingSettings)

def test_attention_intervention_discriminator():
    settings = GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    config = ExperimentConfiguration(
        generation=settings,
        intervention={
        "type": "attention",
        "layers": [0],
        "head_idxs":[0,2,3]
        },
    )

    assert isinstance(config.intervention, AttentionScalingSettings)

def test_attention_noise_intervention_discriminator():
    settings = GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    config = ExperimentConfiguration(
        generation=settings,
        intervention={
        "type": "attention_noise",
        "layers": [0],
        "head_idxs":[0,2,3],
        "sigma": 2.0,
        "seed": 22,
        },
    )

    assert isinstance(config.intervention, AttentionNoiseSettings)

def test_MLP_noise_intervention_discriminator():
    settings = GenerationSettings(
        max_new_tokens=75, 
        temperature=0.5, 
        top_k=22, 
        top_p=0.5, 
        repetition_penalty=1.3
        )

    config = ExperimentConfiguration(
        generation=settings,
        intervention={
        "type": "mlp_noise",
        "layers": [0,1,2],
        "proportion": 0.25,
        "seed": 42,
        "sigma": 2.0,
        },
        )

    assert isinstance(config.intervention, MLPNoiseSettings)


def test_experiment_configuration_precision_defaults_and_validation():
    default_cfg = ExperimentConfiguration(generation=GenerationSettings())
    assert default_cfg.precision == "fp16"

    int8_cfg = ExperimentConfiguration(generation=GenerationSettings(), precision="int8")
    assert int8_cfg.precision == "int8"

    with pytest.raises(ValidationError):
        ExperimentConfiguration(generation=GenerationSettings(), precision="int4")


def test_generation_and_stream_success_optional_runtime_metadata():
    bare_stream = StreamSuccess(
        condition="a",
        latency_ms=10.0,
        num_generated_tokens=5,
        tokens_per_second=500.0,
    )
    assert bare_stream.model_dump(exclude_none=True) == {
        "type": "success",
        "condition": "a",
        "latency_ms": 10.0,
        "num_generated_tokens": 5,
        "tokens_per_second": 500.0,
    }

    rich_gen = GenerationSuccess(
        state="success",
        text="ok",
        latency_ms=10.0,
        num_generated_tokens=5,
        tokens_per_second=500.0,
        precision="int8",
        kernel="cuda_v1",
        execution_mode="eager",
    )
    assert rich_gen.model_dump(exclude_none=True)["kernel"] == "cuda_v1"

