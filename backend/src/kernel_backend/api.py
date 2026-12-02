from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from kernel_backend.streaming import stream_generation
from kernel_backend.generation import GenerationResult 
from kernel_backend.errors import InvalidLayerError, InvalidHeadError
from kernel_backend.schemas import (
                                    GenerateRequest, 
                                    GenerateResponse, 
                                    GenerationError, 
                                    GenerationSuccess,
                                    StreamChunk,
                                    StreamSuccess,
                                    StreamError
                                    )
from kernel_backend.model import load_model
from kernel_backend.generation import generate_text, run_generation
import threading
from contextlib import closing
import anyio
from starlette.concurrency import run_in_threadpool
import logging

logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

#Concurrency management lock
generation_lock = threading.Lock()

#Load model only once when backend is started
model, tokenizer = load_model("Qwen/Qwen3-0.6B")

@app.post("/generate", response_model=GenerateResponse)
def generate(request:GenerateRequest):

    prompt = request.prompt
    configuration_a = request.configuration_a
    configuration_b = request.configuration_b

    #### START LOCK HERE #####
    with generation_lock:
        #Generate text using first configuration
        try:
            result_a = run_generation(model, tokenizer, prompt, configuration_a)

            response_a = GenerationSuccess(
                state = "success",
                text = result_a.generated_text,
                latency_ms= result_a.latency_ms,
                num_generated_tokens = result_a.num_generated_tokens,
                tokens_per_second = result_a.tokens_per_second
                )

        except InvalidLayerError as exc:
            response_a = GenerationError(
                state = "error",
                error_type = "invalid_layer",
                message = str(exc)
                )
        
        except InvalidHeadError as exc:
            response_a = GenerationError(
                state = "error",
                error_type = "invalid_head",
                message = str(exc)
                )

        except RuntimeError as exc:
            raise HTTPException(
                status_code=500,
                detail="Configuration A: model generation failed.",
            ) from exc
        
        #Generate text using second configuration
        try:
            result_b = run_generation(model, tokenizer, prompt, configuration_b)

            response_b = GenerationSuccess(
                state = "success",
                text = result_b.generated_text,
                latency_ms= result_b.latency_ms,
                num_generated_tokens = result_b.num_generated_tokens,
                tokens_per_second = result_b.tokens_per_second
                )

        except InvalidLayerError as exc:
            response_b = GenerationError(
                state = "error",
                error_type = "invalid_layer",
                message = str(exc)
                )
        
        except InvalidHeadError as exc:
            response_b = GenerationError(
                state = "error",
                error_type = "invalid_head",
                message = str(exc)
                )

        except RuntimeError as exc:
            raise HTTPException(
                status_code=500,
                detail="Configuration B: model generation failed.",
            ) from exc
    #### RELEASE LOCK HERE #####

    return GenerateResponse(
        condition_a = response_a,
        condition_b = response_b,
    )

#The following class is needed to explicit closing behavior for
#interrupted requests using a StreamingResponse.
#We need to ensure locks are released and processes terminated
#in case connection is interrupted mid-stream.
#Otherwise, subsequent requests hang indefinitely.

class ClosingStreamingResponse(StreamingResponse):
    def __init__(self, content, **kwargs):
        self.generator = content
        super().__init__(content, **kwargs)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self.generator.close)

#Streamed output API endpoint.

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

    def event_generator():
        with generation_lock:            
            for condition, configuration in (
                ("a", configuration_a),
                ("b", configuration_b),
            ):
                try:
                    result = stream_generation(model, tokenizer, prompt, configuration)

                    with closing(result):
                        for chunk in result:
                            if isinstance(chunk, GenerationResult):
                                event = StreamSuccess(
                                    condition=condition,
                                    latency_ms=chunk.latency_ms,
                                    num_generated_tokens=chunk.num_generated_tokens,
                                    tokens_per_second=chunk.tokens_per_second,
                                )
                            else:
                                if not chunk:
                                    continue

                                event = StreamChunk(
                                    condition=condition,
                                    text=chunk
                                )

                            yield event.model_dump_json() + "\n"

                except InvalidLayerError as exc:
                    event = StreamError(
                        condition=condition,
                        error_type="invalid_layer",
                        message=str(exc)
                    )
                    yield event.model_dump_json() + "\n"
                        
                except InvalidHeadError as exc:
                    event = StreamError(
                        condition=condition,
                        error_type="invalid_head",
                        message=str(exc)
                    )
                    yield event.model_dump_json() + "\n"
        
                except RuntimeError:
                    logger.exception(
                        f"Generation failed during condition {condition.upper()}"
                    )
                    event = StreamError(
                        condition=condition,
                        error_type="runtime_error",
                        message=f"Generation failed due to an internal error during condition {condition.upper()}."
                    )
                    yield event.model_dump_json() + "\n"
                    return

    return ClosingStreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
    )