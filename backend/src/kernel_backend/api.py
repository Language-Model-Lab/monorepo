from concurrent.futures import CancelledError
from contextlib import asynccontextmanager, closing
import inspect
import logging
import math
import os
import threading

import anyio
import torch
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from kernel_backend.errors import (
    GenerationCancelledError,
    InvalidHeadError,
    InvalidLayerError,
    UnsupportedPrecisionError,
    WorkerClosedError,
)
from kernel_backend.generation import GenerationResult, generate_text, run_generation
from kernel_backend.schemas import (
    Capabilities,
    ExperimentConfiguration,
    GenerateRequest,
    GenerateResponse,
    GenerationError,
    GenerationSuccess,
    StreamChunk,
    StreamError,
    StreamSuccess,
)
from kernel_backend.streaming import stream_generation
from kernel_backend.worker import GPUWorker

logger = logging.getLogger(__name__)

_ORIG_RUN_GENERATION = run_generation
_ORIG_STREAM_GENERATION = stream_generation

# Concurrency management lock across both endpoints
generation_lock = threading.Lock()
_worker_lock = threading.Lock()
_worker: GPUWorker | None = None


def get_worker() -> GPUWorker:
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = GPUWorker()
        return _worker


def _close_worker(worker: GPUWorker) -> None:
    global _worker
    worker.close()
    with _worker_lock:
        if _worker is worker:
            _worker = None


def reset_worker() -> None:
    with _worker_lock:
        worker = _worker
    if worker is not None:
        _close_worker(worker)


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = get_worker()
    worker.start()
    app.state.worker = worker
    try:
        yield
    finally:
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(_close_worker, worker)


def _allowed_origins() -> list[str]:
    defaults = [
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ]
    extra = os.environ.get("KERNEL_BACKEND_CORS_ORIGINS", "")
    for origin in extra.split(","):
        cleaned = origin.strip()
        if cleaned and cleaned not in defaults:
            defaults.append(cleaned)
    return defaults


app = FastAPI(lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_response(request, exc):
    # Pydantic can echo a nonfinite input, which JSONResponse cannot encode.
    detail = jsonable_encoder(
        exc.errors(), custom_encoder={float: lambda value: value if math.isfinite(value) else str(value)},
    )
    return JSONResponse(status_code=422, content={"detail": detail})


app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/capabilities", response_model=Capabilities)
def capabilities():
    with _worker_lock:
        worker = _worker
    try:
        if worker is None:
            raise WorkerClosedError("Generation worker is not started")
        return Capabilities(available_precisions=worker.available_precisions())
    except WorkerClosedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _call_condition_run(model, tokenizer, prompt: str, configuration: ExperimentConfiguration):
    return run_generation(model, tokenizer, prompt, configuration)


def _attach_runtime_metadata(
    result: GenerationResult,
    precision: str,
    kernel: str,
    execution_mode: str,
    model,
) -> GenerationResult:
    if result.precision is None:
        result.precision = precision  # type: ignore[assignment]
    if result.kernel is None:
        result.kernel = kernel
    if result.execution_mode is None:
        result.execution_mode = execution_mode
    dtype = getattr(model, "dtype", None)
    if isinstance(dtype, torch.dtype) and dtype in (torch.float16, torch.bfloat16, torch.float32):
        result.dtype = str(dtype).removeprefix("torch.")
    return result


def _run_condition_on_worker(
    worker: GPUWorker,
    prompt: str,
    configuration: ExperimentConfiguration,
) -> GenerationResult:
    model, tokenizer, kernel, execution_mode = worker.resolve_model(configuration.precision)
    use_real_runner = run_generation is _ORIG_RUN_GENERATION

    def _task():
        if use_real_runner and worker.graph_pilot:
            result = run_generation(model, tokenizer, prompt, configuration, graph_sessions=worker.graph_sessions)
        else:
            result = _call_condition_run(model, tokenizer, prompt, configuration)
        if use_real_runner:
            _attach_runtime_metadata(result, configuration.precision, kernel, execution_mode, model)
        return result

    return worker.submit(_task).result()


def _build_stream_iterator(
    worker: GPUWorker,
    prompt: str,
    configuration: ExperimentConfiguration,
    abort_event: threading.Event,
):
    model, tokenizer, kernel, execution_mode = worker.resolve_model(configuration.precision)
    if stream_generation is _ORIG_STREAM_GENERATION:
        iterator = stream_generation(
            model,
            tokenizer,
            prompt,
            configuration,
            abort_event=abort_event,
            worker=worker,
        )
        enrich = True
    else:
        kwargs = {}
        if "abort_event" in inspect.signature(stream_generation).parameters:
            kwargs["abort_event"] = abort_event
        iterator = stream_generation(model, tokenizer, prompt, configuration, **kwargs)
        enrich = False

    def _wrapped():
        with closing(iterator):
            for item in iterator:
                if isinstance(item, GenerationResult) and enrich:
                    _attach_runtime_metadata(item, configuration.precision, kernel, execution_mode, model)
                yield item

    return _wrapped()


@app.post(
    "/generate",
    response_model=GenerateResponse,
    response_model_exclude_none=True,
)
def generate(request: GenerateRequest):
    prompt = request.prompt
    configuration_a = request.configuration_a
    configuration_b = request.configuration_b
    worker = get_worker()

    responses = []
    with generation_lock:
        for label, configuration in (("A", configuration_a), ("B", configuration_b)):
            try:
                result = _run_condition_on_worker(worker, prompt, configuration)
                responses.append(
                    GenerationSuccess(
                        state="success",
                        text=result.generated_text,
                        latency_ms=result.latency_ms,
                        num_generated_tokens=result.num_generated_tokens,
                        tokens_per_second=result.tokens_per_second,
                        precision=result.precision,
                        kernel=result.kernel,
                        execution_mode=result.execution_mode,
                        dtype=result.dtype,
                        ttft_ms=result.ttft_ms,
                        first_text_ms=result.first_text_ms,
                        decode_tok_s=result.decode_tok_s,
                    )
                )
            except InvalidLayerError as exc:
                responses.append(
                    GenerationError(
                        state="error",
                        error_type="invalid_layer",
                        message=str(exc),
                    )
                )
            except InvalidHeadError as exc:
                responses.append(
                    GenerationError(
                        state="error",
                        error_type="invalid_head",
                        message=str(exc),
                    )
                )
            except UnsupportedPrecisionError as exc:
                responses.append(
                    GenerationError(
                        state="error",
                        error_type="unsupported_precision",
                        message=str(exc),
                    )
                )
            except (RuntimeError, CancelledError) as exc:
                logger.exception("Generation failed during condition %s", label)
                raise HTTPException(
                    status_code=500,
                    detail=f"Configuration {label}: model generation failed.",
                ) from exc

    return GenerateResponse(
        condition_a=responses[0],
        condition_b=responses[1],
    )


class ClosingStreamingResponse(StreamingResponse):
    def __init__(self, content, abort_event: threading.Event, **kwargs):
        self.generator = content
        self.abort_event = abort_event
        super().__init__(content, **kwargs)

    async def __call__(self, scope, receive, send):
        class SendDisconnected(Exception):
            pass

        try:
            async with anyio.create_task_group() as group:
                def abort():
                    self.abort_event.set()
                    group.cancel_scope.cancel()

                async def watch_disconnect():
                    await self.listen_for_disconnect(receive)
                    abort()

                async def send_or_abort(message):
                    try:
                        await send(message)
                    except OSError as exc:
                        abort()
                        raise SendDisconnected from exc

                async def send_response():
                    try:
                        await self.stream_response(send_or_abort)
                    except SendDisconnected:
                        pass
                    finally:
                        abort()

                group.start_soon(watch_disconnect)
                group.start_soon(send_response)
                try:
                    await anyio.sleep_forever()
                finally:
                    abort()
        finally:
            self.abort_event.set()
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self.generator.close)


def _acquire_generation_lock(abort_event: threading.Event) -> bool:
    while not abort_event.is_set():
        if generation_lock.acquire(timeout=0.05):
            if not abort_event.is_set():
                return True
            generation_lock.release()
    return False


@app.post(
    "/generate/stream",
    summary="Stream an A/B generation experiment",
    description=(
        "Executes conditions A and B sequentially and returns "
        "newline-delimited JSON (NDJSON) events. Each condition "
        "produces text chunks followed by a success or error event "
        "containing metrics or an error message, respectively. "
        "Configuration errors allow the next condition to execute, "
        "while internal runtime errors terminate the experiment."
    ),
    response_class=StreamingResponse,
)
def generate_stream(request: GenerateRequest) -> StreamingResponse:
    prompt = request.prompt
    configuration_a = request.configuration_a
    configuration_b = request.configuration_b
    worker = get_worker()
    abort_event = threading.Event()

    def event_generator():
        if not _acquire_generation_lock(abort_event):
            return
        try:
            for condition, configuration in (
                ("a", configuration_a),
                ("b", configuration_b),
            ):
                if abort_event.is_set():
                    return
                try:
                    result = _build_stream_iterator(worker, prompt, configuration, abort_event)

                    with closing(result):
                        for chunk in result:
                            if abort_event.is_set():
                                return
                            if isinstance(chunk, GenerationResult):
                                event = StreamSuccess(
                                    condition=condition,
                                    latency_ms=chunk.latency_ms,
                                    num_generated_tokens=chunk.num_generated_tokens,
                                    tokens_per_second=chunk.tokens_per_second,
                                    precision=chunk.precision,
                                    kernel=chunk.kernel,
                                    execution_mode=chunk.execution_mode,
                                    dtype=chunk.dtype,
                                    ttft_ms=chunk.ttft_ms,
                                    first_text_ms=chunk.first_text_ms,
                                    decode_tok_s=chunk.decode_tok_s,
                                )
                            else:
                                if not chunk:
                                    continue

                                event = StreamChunk(
                                    condition=condition,
                                    text=chunk,
                                )

                            yield event.model_dump_json(exclude_none=True) + "\n"

                except InvalidLayerError as exc:
                    event = StreamError(
                        condition=condition,
                        error_type="invalid_layer",
                        message=str(exc),
                    )
                    yield event.model_dump_json(exclude_none=True) + "\n"

                except InvalidHeadError as exc:
                    event = StreamError(
                        condition=condition,
                        error_type="invalid_head",
                        message=str(exc),
                    )
                    yield event.model_dump_json(exclude_none=True) + "\n"

                except UnsupportedPrecisionError as exc:
                    event = StreamError(
                        condition=condition,
                        error_type="unsupported_precision",
                        message=str(exc),
                    )
                    yield event.model_dump_json(exclude_none=True) + "\n"

                except GenerationCancelledError:
                    return

                except (RuntimeError, CancelledError):
                    if abort_event.is_set():
                        return
                    logger.exception(
                        f"Generation failed during condition {condition.upper()}"
                    )
                    event = StreamError(
                        condition=condition,
                        error_type="runtime_error",
                        message=f"Generation failed due to an internal error during condition {condition.upper()}.",
                    )
                    yield event.model_dump_json(exclude_none=True) + "\n"
                    return
        finally:
            generation_lock.release()

    return ClosingStreamingResponse(
        event_generator(),
        abort_event=abort_event,
        media_type="application/x-ndjson",
    )
