import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_model(model_name: str, device_map: str="auto"):
    total_start = time.perf_counter()
    start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"Tokenizer: {time.perf_counter() - start:.2f}s")
    
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device_map)
    print(f"Model from_pretrained: {time.perf_counter() - start:.2f}s")
    print(f"Total load_model: {time.perf_counter() - total_start:.2f}s")
    
    return model, tokenizer


def load_pilot_models(backend: str = "cuda_v1", device: str = "cuda"):
    """Load pinned FP16 and INT8 models for the opt-in serving pilot."""
    from quant.decode_workloads import PINNED_REVISION
    from quant.loading import BASELINE_DTYPE, load_int8_model, load_model as quant_load_model

    if device == "cuda" and backend in ("cuda", "cuda_v1"):
        from quant.ext import gemv_ext

        gemv_ext()

    # Load INT8 first so transient BF16 weights free before FP16 weights allocate.
    int8_model, tokenizer = load_int8_model(
        dtype=BASELINE_DTYPE,
        backend=backend,
        device=device,
        revision=PINNED_REVISION,
        attn_implementation="sdpa",
    )
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    fp16_model, _ = quant_load_model(
        dtype=BASELINE_DTYPE,
        device=device,
        attn_implementation="sdpa",
        revision=PINNED_REVISION,
    )
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"fp16": fp16_model, "int8": int8_model}, tokenizer
