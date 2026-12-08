import concurrent.futures
import os
import queue
import threading
from contextlib import nullcontext
from typing import Any

import torch

from kernel_backend import model as model_module
from kernel_backend.errors import UnsupportedPrecisionError, WorkerClosedError

_STOP = object()
_PILOT_TRUTHY = {"1", "true", "yes", "on"}


def pilot_enabled() -> bool:
    return os.environ.get("KERNEL_BACKEND_INT8_PILOT", "").strip().lower() in _PILOT_TRUTHY


class GPUWorker:
    """Single lifespan-managed GPU worker owning models, CUDA stream, and graph state."""

    def __init__(self, pilot: bool | None = None):
        self.pilot_override = pilot
        self.pilot = False
        self.graph_pilot = False
        self._lock = threading.Lock()
        self._started = False
        self._closing = False
        self._closed = threading.Event()
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self.stream: torch.cuda.Stream | None = None
        self.models: dict[str, tuple[Any, str, str]] = {}
        self.tokenizer: Any = None
        self.graph_sessions: dict[str, Any] = {}
        self.resident_cuda_bytes: int | None = None

    @property
    def is_started(self) -> bool:
        with self._lock:
            return self._started and not self._closing

    def start(self) -> None:
        with self._lock:
            self._check_open()
            if self._started:
                return
            self.pilot = pilot_enabled() if self.pilot_override is None else bool(self.pilot_override)
            if self.pilot:
                models, tokenizer = model_module.load_pilot_models()
                self.models = {
                    "fp16": (models["fp16"], "fp16", "eager"),
                    "int8": (models["int8"], "cuda_v1", "eager"),
                }
                self.tokenizer = tokenizer
            else:
                model, tokenizer = model_module.load_model("Qwen/Qwen3-0.6B")
                self.models = {"fp16": (model, "transformers", "eager")}
                self.tokenizer = tokenizer

            self.stream = self._create_stream()
            self.graph_pilot = (
                self.pilot
                and self.stream is not None
                and os.environ.get("KERNEL_BACKEND_GRAPH_PILOT", "").strip().lower() in _PILOT_TRUTHY
            )
            if self.stream is not None and torch.cuda.is_available():
                self.resident_cuda_bytes = torch.cuda.memory_allocated()
            else:
                self.resident_cuda_bytes = None

            self._queue = queue.Queue()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="kernel-backend-gpu-worker",
                daemon=True,
            )
            self._thread.start()
            self._started = True

    def _check_open(self) -> None:
        if self._closing:
            raise WorkerClosedError("Generation worker is shutting down or closed")

    def available_precisions(self):
        with self._lock:
            self._check_open()
            if not self._started:
                raise WorkerClosedError("Generation worker is not started")
            return list(self.models)

    def _create_stream(self) -> torch.cuda.Stream | None:
        if not torch.cuda.is_available():
            return None
        for model, _, _ in self.models.values():
            device = getattr(model, "device", None)
            if isinstance(device, torch.device) and device.type == "cuda":
                return torch.cuda.Stream(device=device)
        return None

    def _run_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                if self.stream is not None:
                    self.stream.synchronize()
                return
            fn, args, kwargs, future = item
            with self._lock:
                closing = self._closing
                run = not closing and future.set_running_or_notify_cancel()
            if closing:
                future.cancel()
            if run:
                ctx = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
                try:
                    with ctx:
                        result = fn(*args, **kwargs)
                except BaseException as exc:
                    future.set_exception(exc)
                else:
                    future.set_result(result)

    def resolve_model(self, precision: str) -> tuple[Any, Any, str, str]:
        self.start()
        with self._lock:
            self._check_open()
            entry = self.models.get(precision)
            if entry is None:
                raise UnsupportedPrecisionError(
                    f"Precision {precision!r} is unavailable unless KERNEL_BACKEND_INT8_PILOT=1 is enabled."
                )
            model, kernel, execution_mode = entry
            return model, self.tokenizer, kernel, execution_mode

    def submit(self, fn, *args, **kwargs) -> concurrent.futures.Future:
        self.start()
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            self._check_open()
            self._queue.put((fn, args, kwargs, future))
        return future

    def close(self) -> None:
        with self._lock:
            thread = self._thread
            if thread is threading.current_thread():
                raise RuntimeError("The generation worker cannot close itself")
            closing = self._closing
            self._closing = True
            pending = []
            if not closing and thread is not None:
                while True:
                    try:
                        _, _, _, future = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    pending.append(future)
                self._queue.put(_STOP)
        if closing:
            self._closed.wait()
            return
        for future in pending:
            future.cancel()
        if thread is not None:
            thread.join()
        with self._lock:
            self._thread = None
            self.stream = None
            self.graph_sessions.clear()
            self.models.clear()
            self.tokenizer = None
            self.resident_cuda_bytes = None
            self._started = False
            self._closed.set()
