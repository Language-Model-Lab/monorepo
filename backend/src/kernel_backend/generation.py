import logging
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    StoppingCriteria,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from kernel_backend.errors import GenerationCancelledError
from kernel_backend.interventions import (
    add_head_noise,
    add_head_scaling,
    add_mlp_noise,
    add_mlp_scaling,
    select_mlp_units,
    validate_heads,
)
from kernel_backend.schemas import ExperimentConfiguration, GenerationSettings
from quant.graph_decode import AblationMasks, StaticDecode
from quant.prefill import fp16_prefill_scratch

GRAPH_CAPACITY = 2048
logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    generated_text: str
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


class TokenTiming:
    """Observe host-visible tokens while preserving the streamer's prompt protocol."""

    def __init__(self, streamer):
        self.streamer = streamer
        self.seen_prompt = False
        self.first_token = None
        self.last_token = None
        self.token_count = 0

    def put(self, ids):
        if self.seen_prompt:
            self.last_token = time.perf_counter()
            if self.first_token is None:
                self.first_token = self.last_token
            self.token_count += ids.numel()
        self.seen_prompt = True
        if self.streamer is not None:
            self.streamer.put(ids)

    def end(self):
        if self.streamer is not None:
            self.streamer.end()


def check_abort(abort_event):
    if abort_event is not None and abort_event.is_set():
        raise GenerationCancelledError("Generation cancelled")


@contextmanager
def eager_scratch_prefill(model):
    with ExitStack() as scratch:
        def before_forward(*_):
            scratch.enter_context(fp16_prefill_scratch(model))

        def after_forward(*_):
            scratch.close()
            pre.remove()
            post.remove()

        pre = model.register_forward_pre_hook(before_forward)
        try:
            post = model.register_forward_hook(after_forward, always_call=True)
            try:
                yield
            finally:
                post.remove()
        finally:
            pre.remove()


def prepare_inputs(model, tokenizer, system_prompt, prompt, settings):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=settings.enable_thinking,
    ).to(model.device)


def hard_token_limit(settings):
    return int(settings.max_new_tokens * 1.25)


def graph_eligible(request, prompt_length):
    intervention = request.intervention
    return (
        0 < prompt_length <= GRAPH_CAPACITY - hard_token_limit(request.generation)
        and (intervention is None or intervention.type in ("attention", "mlp"))
    )


def ablation_targets(model, intervention):
    if intervention is None:
        return []
    targets = []
    for layer in intervention.layers:
        if intervention.type == "attention":
            validate_heads(model, layer, intervention.head_idxs)
            targets.append(("head", layer, intervention.head_idxs))
        else:
            units = select_mlp_units(model, layer, intervention.proportion, intervention.seed + layer)
            targets.append(("mlp", layer, units.tolist()))
    return targets


def static_call(operation, *args):
    try:
        return operation(*args)
    except (ValueError, RuntimeError) as exc:
        raise RuntimeError("Static decode failed") from exc


def capture_session(model):
    session = StaticDecode(model, GRAPH_CAPACITY, masks=AblationMasks(model), capture=True)
    session.stream.synchronize()
    return session


def sampling_warpers(settings):
    processors = LogitsProcessorList()
    if settings.temperature != 1.0:
        processors.append(TemperatureLogitsWarper(float(settings.temperature)))
    if settings.top_k != 0:
        processors.append(TopKLogitsWarper(settings.top_k))
    if settings.top_p != 1.0:
        processors.append(TopPLogitsWarper(float(settings.top_p), min_tokens_to_keep=1))
    return processors


class ValidateSamplingScores(LogitsProcessor):
    def __call__(self, input_ids, scores):
        # A finite row maximum permits masked -inf but rejects NaN, +inf,
        # and fully masked rows before CUDA multinomial can assert.
        if not torch.isfinite(scores.amax(dim=-1)).all().item():
            raise RuntimeError("Invalid sampling scores")
        return scores


def graph_logits_processors(settings):
    processors = LogitsProcessorList()
    if settings.repetition_penalty != 1.0:
        processors.append(RepetitionPenaltyLogitsProcessor(float(settings.repetition_penalty)))
    if settings.do_sample:
        processors.extend(sampling_warpers(settings))
        processors.append(ValidateSamplingScores())
    return processors


@contextmanager
def seeded_eager_sampling(settings, device):
    if not settings.do_sample or settings.seed is None:
        yield
        return
    generators = [torch.default_generator]
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        generators.append(torch.cuda.default_generators[index])
    states = [generator.get_state() for generator in generators]
    try:
        for generator in generators:
            generator.manual_seed(settings.seed)
        yield
    finally:
        for generator, state in zip(generators, states):
            generator.set_state(state)


def graph_generate(session, input_ids, settings, criteria, streamer, abort_event, use_scratch):
    model = session.model
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    processors = graph_logits_processors(settings)
    generator = None
    if settings.do_sample:
        generator = torch.Generator(device=input_ids.device)
        if settings.seed is None:
            generator.seed()
        else:
            generator.manual_seed(settings.seed)
    limit = hard_token_limit(settings)
    streamer.put(input_ids.cpu())
    check_abort(abort_event)
    with fp16_prefill_scratch(model) if use_scratch else nullcontext():
        logits = static_call(session.prefill, input_ids[0])
    for index in range(limit):
        check_abort(abort_event)
        scores = logits[:, -1, :].to(dtype=torch.float32, copy=True)
        scores = processors(input_ids, scores)
        if generator is None:
            token = scores.argmax(dim=-1)
        else:
            token = torch.multinomial(scores.softmax(dim=-1), 1, generator=generator).squeeze(1)
        input_ids = torch.cat((input_ids, token[:, None]), dim=-1)
        stop = bool(criteria(input_ids, None))
        host_token = token.cpu()
        check_abort(abort_event)
        streamer.put(host_token)
        if stop or host_token.item() in eos_ids or index + 1 == limit:
            break
        check_abort(abort_event)
        logits = static_call(session.step, token)
    check_abort(abort_event)
    streamer.end()
    return input_ids


class AbortCriteria(StoppingCriteria):
    def __init__(self, abort_event: threading.Event):
        self.abort_event = abort_event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full(
            (input_ids.shape[0],),
            self.abort_event.is_set(),
            dtype=torch.bool,
            device=input_ids.device,
        )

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

def run_generation(
    model,
    tokenizer,
    prompt: str,
    request: ExperimentConfiguration,
    streamer=None,
    abort_event: threading.Event | None = None,
    *,
    graph_sessions: dict[str, StaticDecode] | None = None,
) -> GenerationResult:
    generation_settings = request.generation
    intervention_settings = request.intervention
    handles = []
    inputs = None
    use_scratch = graph_sessions is not None and request.precision == "int8"

    if graph_sessions is not None:
        check_abort(abort_event)
        inputs = prepare_inputs(model, tokenizer, request.system_prompt, prompt, generation_settings)
        if graph_eligible(request, inputs["input_ids"].shape[-1]):
            targets = ablation_targets(model, intervention_settings)
            check_abort(abort_event)
            session = graph_sessions.get(request.precision)
            if session is None:
                start = time.perf_counter()
                session = static_call(capture_session, model)
                graph_sessions[request.precision] = session
                logger.info(
                    "Captured %s graph at capacity %d in %.1f ms",
                    request.precision, GRAPH_CAPACITY, (time.perf_counter() - start) * 1000,
                )
            try:
                session.masks.reset()
                if intervention_settings is not None and intervention_settings.scale != 1:
                    for kind, layer, indices in targets:
                        session.masks.set(kind, layer, indices, scale=intervention_settings.scale)
                return generate_text(
                    model, tokenizer, request.system_prompt, prompt, generation_settings,
                    streamer, abort_event, inputs=inputs, session=session, use_scratch=use_scratch,
                )
            finally:
                session.masks.reset()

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
                        
        generate_kwargs = {
            "model": model,
            "tokenizer": tokenizer,
            "system_prompt": request.system_prompt,
            "prompt": prompt,
            "settings": generation_settings,
            "streamer": streamer,
        }
        if abort_event is not None:
            generate_kwargs["abort_event"] = abort_event
        if inputs is not None:
            generate_kwargs.update(inputs=inputs, use_scratch=use_scratch)

        model_response = generate_text(**generate_kwargs)
    finally:
        for handle in handles:
            handle.remove()
            
    return model_response
    

def generate_text(
    model,
    tokenizer,
    system_prompt: str | None,
    prompt: str,
    settings: GenerationSettings,
    streamer=None,
    abort_event: threading.Event | None = None,
    *,
    inputs=None,
    session: StaticDecode | None = None,
    use_scratch: bool = False,
) -> GenerationResult:
    check_abort(abort_event)
    if inputs is None:
        inputs = prepare_inputs(model, tokenizer, system_prompt, prompt, settings)

    prompt_length = inputs["input_ids"].shape[-1]

    #Absolute maximum amount of new tokens the model 
    #is allowed to generate.
    hard_limit = hard_token_limit(settings)

    #Custom stopping criteria to encourage stopping generation at 
    #more natural points in sentences, rather than mid-sentence.
    criteria = SentenceBoundaryCriteria(
            tokenizer=tokenizer, 
            prompt_length=prompt_length,
            soft_limit=settings.max_new_tokens
            )
    stopping_criteria = [criteria]
    if abort_event is not None:
        stopping_criteria.append(AbortCriteria(abort_event))

    generation_kwargs = {
        "max_new_tokens": hard_limit,
        "do_sample": settings.do_sample,
        "repetition_penalty": settings.repetition_penalty,
        "stopping_criteria": stopping_criteria,
        }

    timing = TokenTiming(streamer)
    generation_kwargs["streamer"] = timing

    if settings.do_sample and session is None:
        # Transformers runs custom processors before its built-in warpers.
        # Supply both the warpers and guard as custom processors to check last.
        processors = sampling_warpers(settings)
        processors.append(ValidateSamplingScores())
        generation_kwargs.update(temperature=1.0, top_k=0, top_p=1.0, logits_processor=processors)
    
    ### Generate metrics and output text ###
    device = inputs["input_ids"].device

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()

    with torch.inference_mode():
        if session is not None:
            output = graph_generate(
                session, inputs["input_ids"], settings, criteria, timing, abort_event, use_scratch,
            )
        else:
            scratch = eager_scratch_prefill(model) if use_scratch else nullcontext()
            with seeded_eager_sampling(settings, device), scratch:
                output = model.generate(**inputs, **generation_kwargs)
    
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed_seconds = time.perf_counter() - start
    check_abort(abort_event)
    generated_ids = output[0][prompt_length:]
    num_generated_tokens = generated_ids.shape[-1]
    tokens_per_second = num_generated_tokens / elapsed_seconds if elapsed_seconds > 0 else 0.0

    generated_text = tokenizer.decode(
                generated_ids, 
                skip_special_tokens=True
                ) 

    first_text = getattr(streamer, "first_text_at", None)
    decode_tok_s = None
    if timing.first_token is not None and timing.token_count > 1:
        decode_seconds = timing.last_token - timing.first_token
        if decode_seconds > 0:
            decode_tok_s = (timing.token_count - 1) / decode_seconds

    return GenerationResult(
        generated_text=generated_text,
        latency_ms=elapsed_seconds*1000,
        num_generated_tokens=num_generated_tokens,
        tokens_per_second=tokens_per_second,
        execution_mode="graph" if session is not None else None,
        ttft_ms=None if timing.first_token is None else (timing.first_token - start) * 1000,
        first_text_ms=None if first_text is None else (first_text - start) * 1000,
        decode_tok_s=decode_tok_s,
    )
