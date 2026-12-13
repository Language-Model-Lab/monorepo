from typing import Annotated, Literal, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class Capabilities(StrictModel):
    available_precisions: list[Literal["fp16", "int8"]]

class GenerationSuccess(StrictModel):
    state: Literal["success"]
    text: str
    latency_ms: float
    num_generated_tokens: int
    tokens_per_second: float
    precision: Literal["fp16", "int8"] | None = None
    kernel: str | None = None
    execution_mode: str | None = None
    dtype: str | None = None
    ttft_ms: float | None = None
    first_text_ms: float | None = None
    decode_tok_s: float | None = None
    
class GenerationError(StrictModel):
    state: Literal["error"]
    error_type: str
    message: str

class GenerateResponse(StrictModel):   
    condition_a: GenerationSuccess | GenerationError
    condition_b: GenerationSuccess | GenerationError

class GenerateRequest(StrictModel):
    prompt: str = Field(min_length = 1, max_length=2000)
    configuration_a: ExperimentConfiguration
    configuration_b: ExperimentConfiguration

class ExperimentConfiguration(StrictModel):
    generation: GenerationSettings
    system_prompt: str | None = Field(default=None, max_length=500)
    intervention: InterventionSettings | None = None
    precision: Literal["fp16", "int8"] = "fp16"
    
class GenerationSettings(StrictModel):
    seed: Annotated[int, Field(strict=True, ge=0, le=(1 << 53) - 1)] | None = None
    max_new_tokens: int = Field(default=50, ge=1, le=100)
    do_sample: bool = False
    temperature: float = Field(default=0.8, gt=0.0, le=10) 
    top_k: int = Field(default=50, ge=0, le=100)
    top_p: float = Field(default=0.95, ge=0.0, le=1)
    repetition_penalty: float = Field(default=1.1, gt=0.0, le=50)
    enable_thinking: bool = False  


#### Intervention Schemas ####

class LayerInterventionSettings(StrictModel):
    layers: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)

    @field_validator("layers")
    @classmethod
    def layers_must_be_unique(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("layers must contain unique values.")
        return value

class AttentionInterventionSettings(LayerInterventionSettings):
    head_idxs: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)

    @field_validator("head_idxs")
    @classmethod
    def head_idxs_must_be_unique(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("head_idxs must contain unique values.")
        return value

InterventionScale = Annotated[float, Field(ge=-100.0, le=100.0)]


class MLPScalingSettings(LayerInterventionSettings):
    type: Literal["mlp"]
    proportion: float = Field(default=0.25, ge=0.0, le=1.0)
    seed: int = 42
    scale: InterventionScale = 0.0

class AttentionScalingSettings(AttentionInterventionSettings):
    type: Literal["attention"]
    scale: InterventionScale = 0.0

class MLPNoiseSettings(LayerInterventionSettings):
    type: Literal["mlp_noise"]
    proportion: float = Field(default=0.25, ge=0.0, le=1.0)
    seed: int = 42
    sigma: float = Field(gt=0.0)

class AttentionNoiseSettings(AttentionInterventionSettings):
    type: Literal["attention_noise"]
    sigma: float = Field(gt=0.0)
    seed: int = 42
    
InterventionSettings = Annotated[
    MLPScalingSettings
    | AttentionScalingSettings
    | MLPNoiseSettings
    | AttentionNoiseSettings,
    Field(discriminator="type"),
]

#### Streamed Output Schemas ####

class StreamChunk(StrictModel):
    type: Literal["chunk"] = "chunk"
    condition: Literal["a", "b"]
    text: str

class StreamSuccess(StrictModel):
    type: Literal["success"] = "success"
    condition: Literal["a", "b"]
    latency_ms: float
    num_generated_tokens: int
    tokens_per_second: float
    precision: Literal["fp16", "int8"] | None = None
    kernel: str | None = None
    execution_mode: str | None = None
    dtype: str | None = None
    ttft_ms: float | None = None
    first_text_ms: float | None = None
    decode_tok_s: float | None = None

class StreamError(StrictModel):
    type: Literal["error"] = "error"
    condition: Literal["a", "b"]
    error_type: str
    message: str
