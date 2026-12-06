from threading import Thread
from kernel_backend.generation import run_generation, GenerationResult
from kernel_backend.schemas import ExperimentConfiguration
from transformers import TextIteratorStreamer
from collections.abc import Iterator

def stream_generation(model, tokenizer, prompt: str, request:ExperimentConfiguration) -> Iterator[str | GenerationResult]:
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        )
    
    result_holder = {}

    def generation_wrapper():
        try:
            #raise RuntimeError("Simulated generation failure")
            result_holder["result"] = run_generation(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                request=request,
                streamer=streamer,
                )
        except Exception as e:
            result_holder['error'] = e
            streamer.on_finalized_text("", stream_end=True)
    
    thread = Thread(target=generation_wrapper)
    thread.start()

    try:
        for chunk in streamer:
            yield chunk
    finally:
        thread.join()

    if 'error' in result_holder:
        raise result_holder['error']
    
    yield result_holder['result']

