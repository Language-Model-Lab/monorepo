from collections.abc import Iterator
from concurrent.futures import CancelledError
import inspect
import queue
import time
from threading import Event, Thread

from transformers import TextIteratorStreamer

from kernel_backend.errors import GenerationCancelledError
from kernel_backend.generation import GenerationResult, run_generation
from kernel_backend.schemas import ExperimentConfiguration


class TimedTextStreamer(TextIteratorStreamer):
    first_text_at: float | None = None

    def on_finalized_text(self, text, stream_end=False):
        if text and self.first_text_at is None:
            self.first_text_at = time.perf_counter()
        super().on_finalized_text(text, stream_end=stream_end)


def _call_run_generation(
    model,
    tokenizer,
    prompt: str,
    request: ExperimentConfiguration,
    streamer,
    abort_event: Event | None,
    graph_sessions=None,
):
    kwargs = {"streamer": streamer}
    if abort_event is not None and "abort_event" in inspect.signature(run_generation).parameters:
        kwargs["abort_event"] = abort_event
    if graph_sessions is not None:
        kwargs["graph_sessions"] = graph_sessions
    return run_generation(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        request=request,
        **kwargs,
    )


def stream_generation(
    model,
    tokenizer,
    prompt: str,
    request: ExperimentConfiguration,
    abort_event: Event | None = None,
    worker=None,
) -> Iterator[str | GenerationResult]:
    streamer = TimedTextStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=0.05 if abort_event is not None or worker is not None else None,
    )

    result_holder = {}

    def generation_wrapper():
        try:
            result_holder["result"] = _call_run_generation(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                request=request,
                streamer=streamer,
                abort_event=abort_event,
                graph_sessions=worker.graph_sessions if worker is not None and worker.graph_pilot else None,
            )
        except Exception as exc:
            result_holder["error"] = exc
            streamer.on_finalized_text("", stream_end=True)

    future = None
    thread = None
    if worker is not None:
        future = worker.submit(generation_wrapper)
    else:
        thread = Thread(target=generation_wrapper)
        thread.start()

    aborted = False
    try:
        while True:
            if abort_event is not None and abort_event.is_set():
                aborted = True
                break
            try:
                chunk = next(streamer)
            except queue.Empty:
                if future is not None and future.done() and (
                    future.cancelled() or future.exception() is not None
                ):
                    break
                continue
            except StopIteration:
                break
            yield chunk
    except GeneratorExit:
        aborted = True
        if abort_event is not None:
            abort_event.set()
        raise
    finally:
        if abort_event is not None and aborted:
            abort_event.set()
        if future is not None:
            if abort_event is not None and abort_event.is_set():
                future.cancel()
            try:
                future.result()
            except CancelledError:
                if abort_event is None or not abort_event.is_set():
                    raise
        elif thread is not None:
            thread.join()

    if aborted or (abort_event is not None and abort_event.is_set()):
        return

    if "error" in result_holder:
        raise result_holder["error"]

    yield result_holder["result"]
