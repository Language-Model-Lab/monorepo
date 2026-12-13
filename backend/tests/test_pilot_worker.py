import json
from concurrent.futures import CancelledError, Future
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from kernel_backend import api, generation, interventions
from kernel_backend import model as model_module
from kernel_backend.errors import WorkerClosedError
from kernel_backend.worker import GPUWorker
from kernel_backend.schemas import (
    AttentionScalingSettings,
    ExperimentConfiguration,
    GenerationSettings,
)


def _tiny_qwen_like_model(tag: str):
    class OutProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 4, bias=False)

        def forward(self, x):
            return self.linear(x)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 2
            self.o_proj = OutProj()

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer()])

    class FakeModel(nn.Module):
        def __init__(self, label):
            super().__init__()
            self.label = label
            self.device = torch.device("cpu")
            self.model = Inner()
            self.config = SimpleNamespace(
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=4,
            )

    return FakeModel(tag)


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return FakeBatch({"input_ids": torch.tensor([[10, 20]])})

    def decode(self, ids, skip_special_tokens=True):
        return "tok " * int(len(ids))


def test_lifespan_pilot_routes_precisions_and_uses_single_worker_thread(monkeypatch):
    api.reset_worker()
    monkeypatch.setenv("KERNEL_BACKEND_INT8_PILOT", "1")

    fp16_model = _tiny_qwen_like_model("fp16")
    int8_model = _tiny_qwen_like_model("int8")
    fp16_model.dtype = int8_model.dtype = torch.float16
    tokenizer = FakeTokenizer()
    load_calls = 0

    def fake_load_pilot_models(backend="cuda_v1", device="cuda"):
        nonlocal load_calls
        load_calls += 1
        return {"fp16": fp16_model, "int8": int8_model}, tokenizer

    monkeypatch.setattr(model_module, "load_pilot_models", fake_load_pilot_models)

    worker_threads = []
    seen_models = []

    def fake_generate_text(model, tokenizer, system_prompt, prompt, settings, streamer=None, abort_event=None):
        worker_threads.append(threading.get_ident())
        seen_models.append(model.label)
        if streamer is not None:
            streamer.on_finalized_text(f"{model.label} chunk", stream_end=True)
        return generation.GenerationResult(
            generated_text=f"{model.label} reply",
            latency_ms=12.0,
            num_generated_tokens=2,
            tokens_per_second=166.7,
        )

    monkeypatch.setattr(generation, "generate_text", fake_generate_text)

    try:
        with TestClient(api.app) as client:
            assert client.get("/capabilities").json() == {"available_precisions": ["fp16", "int8"]}
            payload = {
                "prompt": "Compare fp16 and int8",
                "configuration_a": ExperimentConfiguration(
                    precision="fp16", generation=GenerationSettings()
                ).model_dump(),
                "configuration_b": ExperimentConfiguration(
                    precision="int8", generation=GenerationSettings()
                ).model_dump(),
            }
            resp = client.post("/generate", json=payload)
            assert resp.status_code == 200
            data = resp.json()
            assert data["condition_a"]["text"] == "fp16 reply"
            assert data["condition_a"]["precision"] == "fp16"
            assert data["condition_a"]["kernel"] == "fp16"
            assert data["condition_a"]["execution_mode"] == "eager"
            assert data["condition_b"]["text"] == "int8 reply"
            assert data["condition_b"]["precision"] == "int8"
            assert data["condition_b"]["kernel"] == "cuda_v1"
            assert data["condition_b"]["execution_mode"] == "eager"
            assert [data[key]["dtype"] for key in ("condition_a", "condition_b")] == ["float16", "float16"]

            stream_resp = client.post("/generate/stream", json=payload)
            assert stream_resp.status_code == 200
            events = [json.loads(line) for line in stream_resp.text.splitlines()]
            success_events = [e for e in events if e["type"] == "success"]
            assert [(e["condition"], e["precision"], e["kernel"], e["execution_mode"]) for e in success_events] == [
                ("a", "fp16", "fp16", "eager"),
                ("b", "int8", "cuda_v1", "eager"),
            ]
            assert [e["dtype"] for e in success_events] == ["float16", "float16"]
    finally:
        monkeypatch.delenv("KERNEL_BACKEND_INT8_PILOT", raising=False)
        api.reset_worker()

    assert load_calls == 1
    assert seen_models == ["fp16", "int8", "fp16", "int8"]
    assert len(set(worker_threads)) == 1
    assert client.get("/capabilities").status_code == 503


def test_int8_rejected_cleanly_when_pilot_disabled(monkeypatch):
    api.reset_worker()
    monkeypatch.delenv("KERNEL_BACKEND_INT8_PILOT", raising=False)
    fp16_model = _tiny_qwen_like_model("fp16")
    fp16_model.dtype = torch.bfloat16
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(model_module, "load_model", lambda *a, **kw: (fp16_model, tokenizer))
    monkeypatch.setattr(
        generation,
        "generate_text",
        lambda model, tokenizer, system_prompt, prompt, settings, streamer=None, abort_event=None: (
            streamer.on_finalized_text("ok", stream_end=True) if streamer else None,
            generation.GenerationResult("ok", 10.0, 1, 100.0),
        )[1],
    )

    try:
        with TestClient(api.app) as client:
            assert client.get("/capabilities").json() == {"available_precisions": ["fp16"]}
            payload = {
                "prompt": "test",
                "configuration_a": ExperimentConfiguration(
                    precision="fp16", generation=GenerationSettings()
                ).model_dump(),
                "configuration_b": ExperimentConfiguration(
                    precision="int8", generation=GenerationSettings()
                ).model_dump(),
            }
            resp = client.post("/generate", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            assert body["condition_a"]["state"] == "success"
            assert body["condition_a"]["precision"] == "fp16"
            assert body["condition_a"]["kernel"] == "transformers"
            assert body["condition_a"]["dtype"] == "bfloat16"
            assert body["condition_b"]["state"] == "error"
            assert body["condition_b"]["error_type"] == "unsupported_precision"

            stream_resp = client.post("/generate/stream", json=payload)
            events = [json.loads(line) for line in stream_resp.text.splitlines()]
            assert next(e for e in events if e["type"] == "success")["dtype"] == "bfloat16"
            assert events[-1]["type"] == "error"
            assert events[-1]["condition"] == "b"
            assert events[-1]["error_type"] == "unsupported_precision"
    finally:
        api.reset_worker()


def test_worker_shutdown_drains_queue_and_retains_resources(monkeypatch):
    model = _tiny_qwen_like_model("fp16")
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(model_module, "load_model", lambda *args: (model, tokenizer))
    worker = GPUWorker(pilot=False)
    active_started = threading.Event()
    release = threading.Event()
    queued_cancelled = threading.Event()

    def active_job():
        active_started.set()
        assert release.wait(4)
        assert worker.models["fp16"][0] is model
        return "finished"

    def queued_job():
        pytest.fail("An unstarted task executed during shutdown")

    active = worker.submit(active_job)
    assert active_started.wait(2)
    worker.graph_sessions["session"] = object()
    queued = worker.submit(queued_job)
    queued.add_done_callback(lambda _: queued_cancelled.set())
    first_close = threading.Thread(target=worker.close)
    second_close = threading.Thread(target=worker.close)
    first_close.start()
    try:
        assert queued_cancelled.wait(2)
        second_close.start()
        with pytest.raises(CancelledError):
            queued.result(timeout=1)
        with pytest.raises(WorkerClosedError):
            worker.submit(queued_job)
        assert worker.models["fp16"][0] is model
        assert worker.tokenizer is tokenizer
        assert worker.graph_sessions
        assert first_close.is_alive() and second_close.is_alive()
    finally:
        release.set()
        first_close.join(3)
        if second_close.ident is not None:
            second_close.join(3)
    assert active.result(timeout=1) == "finished"
    assert not first_close.is_alive() and not second_close.is_alive()
    assert not worker.models and not worker.graph_sessions
    assert worker.tokenizer is None and worker.stream is None
    with pytest.raises(WorkerClosedError):
        worker.start()


def test_capabilities_do_not_load_a_model_and_lifespan_recreates_worker(monkeypatch):
    api.reset_worker()
    monkeypatch.delenv("KERNEL_BACKEND_INT8_PILOT", raising=False)
    loads = []

    def load(*args):
        loads.append(args)
        model = _tiny_qwen_like_model("fp16")
        model.dtype = SimpleNamespace()
        return model, FakeTokenizer()

    monkeypatch.setattr(model_module, "load_model", load)
    def fake_generate_text(**kwargs):
        if kwargs["streamer"] is not None:
            kwargs["streamer"].on_finalized_text("ok", stream_end=True)
        return generation.GenerationResult("ok", 10.0, 1, 100.0)

    monkeypatch.setattr(generation, "generate_text", fake_generate_text)
    assert TestClient(api.app).get("/capabilities").status_code == 503
    assert not loads
    with TestClient(api.app) as client:
        first = api.get_worker()
        assert client.get("/capabilities").status_code == 200
        payload = {"prompt": "test", "configuration_a": {"generation": {}},
                   "configuration_b": {"generation": {}}}
        result = client.post("/generate", json=payload).json()
        assert result["condition_a"]["state"] == "success"
        assert "dtype" not in result["condition_a"]
        events = [json.loads(line) for line in client.post("/generate/stream", json=payload).text.splitlines()]
        successes = [e for e in events if e["type"] == "success"]
        assert len(successes) == 2
        assert all("dtype" not in e for e in successes)
    with TestClient(api.app) as client:
        assert api.get_worker() is not first
        assert client.get("/capabilities").status_code == 200
    assert len(loads) == 2


def test_cancelled_worker_future_uses_endpoint_error_contract(monkeypatch):
    api.reset_worker()
    monkeypatch.delenv("KERNEL_BACKEND_INT8_PILOT", raising=False)
    monkeypatch.setattr(model_module, "load_model", lambda *args: (
        _tiny_qwen_like_model("fp16"), FakeTokenizer()
    ))

    def submit_cancelled(self, *args, **kwargs):
        future = Future()
        future.cancel()
        return future

    monkeypatch.setattr(GPUWorker, "submit", submit_cancelled)
    payload = {"prompt": "test", "configuration_a": {"generation": {}},
               "configuration_b": {"generation": {}}}
    with TestClient(api.app) as client:
        assert client.post("/generate", json=payload).status_code == 500
        events = [json.loads(line) for line in client.post("/generate/stream", json=payload).text.splitlines()]
        assert [(e["type"], e["condition"], e["error_type"]) for e in events] == [
            ("error", "a", "runtime_error")
        ]


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("disconnect_at", ["prefill", "chunk", "queue", "send"])
def test_disconnect_aborts_generation_cleans_hooks_and_recovers(monkeypatch, spec_version, disconnect_at):
    import anyio

    api.reset_worker()
    monkeypatch.delenv("KERNEL_BACKEND_INT8_PILOT", raising=False)

    fp16_model = _tiny_qwen_like_model("fp16")
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(model_module, "load_model", lambda *a, **kw: (fp16_model, tokenizer))

    steps_generated = 0
    condition_b_started = False
    aborted_cleanly = threading.Event()
    producer_started = threading.Event()
    wait_started = threading.Event()

    def fake_generate_text(model, tokenizer, system_prompt, prompt, settings, streamer=None, abort_event=None):
        nonlocal steps_generated, condition_b_started
        if prompt == "long":
            if system_prompt == "cond_b":
                condition_b_started = True
                raise AssertionError("Condition B must not start after disconnect")
            producer_started.set()
            if disconnect_at == "prefill":
                if abort_event is not None and abort_event.wait(timeout=2):
                    aborted_cleanly.set()
                    raise generation.GenerationCancelledError("aborted during prefill")
                if streamer is not None:
                    streamer.on_finalized_text("", stream_end=True)
                raise AssertionError("prefill never observed the disconnect")
            for step in range(25):
                if abort_event is not None and abort_event.is_set():
                    aborted_cleanly.set()
                    if streamer is not None:
                        streamer.on_finalized_text("", stream_end=True)
                    raise generation.GenerationCancelledError("aborted")
                steps_generated += 1
                if streamer is not None:
                    streamer.on_finalized_text(f"t{step} ", stream_end=False)
                if abort_event is not None and step >= 1:
                    if abort_event.wait(timeout=0.1):
                        aborted_cleanly.set()
                        streamer.on_finalized_text("", stream_end=True)
                        raise generation.GenerationCancelledError("aborted")
                else:
                    time.sleep(0.02)
            if streamer is not None:
                streamer.on_finalized_text("", stream_end=True)
            return generation.GenerationResult("full", 500.0, 25, 50.0)

        return generation.GenerationResult("recovered", 5.0, 1, 200.0)

    monkeypatch.setattr(generation, "generate_text", fake_generate_text)

    long_payload = json.dumps(
        {
            "prompt": "long",
            "configuration_a": ExperimentConfiguration(
                generation=GenerationSettings(max_new_tokens=25),
                intervention=AttentionScalingSettings(type="attention", layers=[0], head_idxs=[0]),
            ).model_dump(),
            "configuration_b": ExperimentConfiguration(
                generation=GenerationSettings(max_new_tokens=25),
                system_prompt="cond_b",
            ).model_dump(),
        }
    ).encode("utf-8")

    async def _run_asgi_disconnect():
        worker = api.get_worker()
        worker.start()
        try:
            body_sent = False
            first_chunk_seen = anyio.Event()
            received_chunks = []

            async def receive():
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": long_payload, "more_body": False}
                if disconnect_at == "send":
                    await anyio.sleep_forever()
                elif disconnect_at in ("prefill", "queue"):
                    marker = producer_started if disconnect_at == "prefill" else wait_started
                    assert await anyio.to_thread.run_sync(marker.wait, 2)
                else:
                    await first_chunk_seen.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    if disconnect_at == "send":
                        raise BrokenPipeError("peer disappeared")
                    received_chunks.append(message["body"].decode("utf-8"))
                    first_chunk_seen.set()

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": spec_version},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/generate/stream",
                "raw_path": b"/generate/stream",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(long_payload)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }
            if disconnect_at == "queue":
                acquire = api._acquire_generation_lock

                def observed_acquire(abort_event):
                    wait_started.set()
                    return acquire(abort_event)

                monkeypatch.setattr(api, "_acquire_generation_lock", observed_acquire)
                api.generation_lock.acquire()
            try:
                with anyio.fail_after(4):
                    await api.app(scope, receive, send)
            finally:
                if disconnect_at == "queue":
                    api.generation_lock.release()
            if disconnect_at == "chunk":
                assert received_chunks
                assert json.loads(received_chunks[0])["condition"] == "a"
            elif disconnect_at in ("prefill", "queue"):
                assert not received_chunks
            if disconnect_at == "queue":
                assert not producer_started.is_set()
            else:
                assert aborted_cleanly.is_set()
            assert steps_generated < 25
            assert not condition_b_started

            o_proj = fp16_model.model.layers[0].self_attn.o_proj
            assert len(o_proj._forward_pre_hooks) == 0

            # Follow-up request executes on the exact same live worker without reset.
            followup_payload = json.dumps(
                {
                    "prompt": "recover",
                    "configuration_a": ExperimentConfiguration(generation=GenerationSettings()).model_dump(),
                    "configuration_b": ExperimentConfiguration(generation=GenerationSettings()).model_dump(),
                }
            ).encode("utf-8")
            followup_body_sent = False
            followup_chunks = []

            async def receive_followup():
                nonlocal followup_body_sent
                if not followup_body_sent:
                    followup_body_sent = True
                    return {"type": "http.request", "body": followup_payload, "more_body": False}
                return {"type": "http.disconnect"}

            async def send_followup(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    followup_chunks.append(message["body"].decode("utf-8"))

            followup_scope = {**scope, "path": "/generate", "raw_path": b"/generate", "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(followup_payload)).encode("ascii")),
            ]}
            await api.app(followup_scope, receive_followup, send_followup)
            followup_json = json.loads("".join(followup_chunks))
            assert followup_json["condition_a"]["text"] == "recovered"
            assert followup_json["condition_b"]["text"] == "recovered"
        finally:
            api.reset_worker()

    try:
        anyio.run(_run_asgi_disconnect)
    finally:
        api.reset_worker()
