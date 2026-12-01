from kernel_backend.interventions import (
            add_head_scaling, 
            add_mlp_scaling,
            add_head_noise,
            add_mlp_noise
            )
import torch
import time
from dataclasses import dataclass
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    StoppingCriteria, 
    StoppingCriteriaList
    )
from kernel_backend.schemas import (
   GenerationSettings,
   InterventionSettings,
   GenerateRequest,
   GenerateResponse,
   ExperimentConfiguration
   )

@dataclass
class GenerationResult:
    generated_text: str
    latency_ms: float
    num_generated_tokens: int
    tokens_per_second: float 

class SentenceBoundaryCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length, soft_limit):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.soft_limit = soft_limit
    def __call__(self, input_ids, scores, **kwargs):
        generated_ids = input_ids[:, self.prompt_length:]

        if generated_ids.shape[1] < self.soft_limit:
            return torch.zeros(
                input_ids.shape[0],
                dtype=torch.bool,
                device=input_ids.device,
                )
        
        stop_conditions = []
        for sequence in generated_ids:
            text = self.tokenizer.decode(sequence, skip_special_tokens=True)
            stop_conditions.append(text.rstrip().endswith(('.', '?', '!')))
        
        return torch.tensor(
                stop_conditions,
                dtype=torch.bool,
                device=input_ids.device,
                )

def run_generation(model, tokenizer, prompt: str, request:ExperimentConfiguration, streamer=None) -> GenerationResult:
    generation_settings = request.generation
    intervention_settings = request.intervention
    handles = []

    try:
        if intervention_settings is not None:
            if intervention_settings.type == "mlp":
                for layer_idx in intervention_settings.layers:
                    layer_seed = intervention_settings.seed + layer_idx
                    handle, _, _, _ = add_mlp_scaling(
                        model=model, 
                        layer_idx=layer_idx, 
                        proportion= intervention_settings.proportion, 
                        seed=layer_seed,
                        scale=intervention_settings.scale
                        )
                    handles.append(handle)
            elif intervention_settings.type == "attention":
                for layer_idx in intervention_settings.layers:
                    handle, _, _ = add_head_scaling(
                        model=model, 
                        layer_idx=layer_idx, 
                        head_indices= intervention_settings.head_idxs, 
                        scale=intervention_settings.scale,
                        )
                    handles.append(handle)
            elif intervention_settings.type == "mlp_noise":
                for layer_idx in intervention_settings.layers:
                    layer_seed = intervention_settings.seed + layer_idx
                    handle, _, _, _, _, _ = add_mlp_noise(
                        model=model, 
                        layer_idx=layer_idx, 
                        proportion= intervention_settings.proportion,
                        sigma= intervention_settings.sigma, 
                        seed=layer_seed,
                        )
                    handles.append(handle)
            elif intervention_settings.type == "attention_noise":
                for layer_idx in intervention_settings.layers:
                    layer_seed = intervention_settings.seed + layer_idx
                    handle, _, _, _, _ = add_head_noise(
                        model=model, 
                        layer_idx=layer_idx, 
                        head_indices= intervention_settings.head_idxs, 
                        sigma= intervention_settings.sigma, 
                        seed=layer_seed,
                        )
                    handles.append(handle)
                        
        model_response = generate_text(
                                model=model, 
                                tokenizer=tokenizer,
                                system_prompt=request.system_prompt,
                                prompt=prompt, 
                                settings=generation_settings,
                                streamer=streamer
                                )
    finally:
        for handle in handles:
            handle.remove()
            
    return model_response
    

def generate_text(model, tokenizer, system_prompt:str|None, prompt:str, settings: GenerationSettings, streamer=None) -> GenerationResult:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=settings.enable_thinking,
    ).to(model.device)

    prompt_length = inputs["input_ids"].shape[-1]

    #Absolute maximum amount of new tokens the model 
    #is allowed to generate.
    hard_limit = int(settings.max_new_tokens*1.25)

    #Custom stopping criteria to encourage stopping generation at 
    #more natural points in sentences, rather than mid-sentence.
    criteria = SentenceBoundaryCriteria(
            tokenizer=tokenizer, 
            prompt_length=prompt_length,
            soft_limit=settings.max_new_tokens
            )

    generation_kwargs = {
        "max_new_tokens": hard_limit,
        "do_sample": settings.do_sample,
        "repetition_penalty": settings.repetition_penalty,
        "stopping_criteria": [criteria]
        }

    if streamer is not None:
        generation_kwargs["streamer"] = streamer

    if settings.do_sample:
        generation_kwargs["temperature"] = settings.temperature
        generation_kwargs["top_k"] = settings.top_k
        generation_kwargs["top_p"] = settings.top_p
    
    ### Generate metrics and output text ###
    device = inputs["input_ids"].device

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()

    output = model.generate(
        **inputs,
        **generation_kwargs,
        )
    
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed_seconds = time.perf_counter() - start
    generated_ids = output[0][prompt_length:]
    num_generated_tokens = generated_ids.shape[-1]
    tokens_per_second = num_generated_tokens / elapsed_seconds

    generated_text = tokenizer.decode(
                generated_ids, 
                skip_special_tokens=True
                ) 

    return GenerationResult(
        generated_text=generated_text,
        latency_ms=elapsed_seconds*1000,
        num_generated_tokens=num_generated_tokens,
        tokens_per_second=tokens_per_second
    )


     