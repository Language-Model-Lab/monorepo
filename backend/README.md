# Backend

The installable `kernel_backend` package implements the FastAPI API, model loading,
generation helpers, and attention/MLP interventions.

## Layout

- `src/kernel_backend/api.py`: FastAPI endpoints (`POST /generate`, `POST /generate/stream`) with lifespan worker management.
- `src/kernel_backend/worker.py`: single persistent GPU worker owning models, CUDA stream, and serialization.
- `src/kernel_backend/schemas.py`: request, generation, intervention, and response schemas.
- `src/kernel_backend/model.py`: standard and opt-in FP16/INT8 pilot model loaders.
- `src/kernel_backend/generation.py`: generation and intervention orchestration.
- `src/kernel_backend/interventions.py`: attention head and MLP scaling and noise hooks.
- `src/kernel_backend/errors.py`: custom error classes.
- `tests/`: API endpoint, schema, generation helper, streaming, and intervention tests.
- `JSON_examples/`: sample requests and responses.

## Development

From the repository root, install the workspace:

```bash
uv sync --locked --all-packages --all-groups
```

Start the API from either the repository root or `backend/`:

```bash
uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

To enable the opt-in dual-resident FP16/INT8 (`cuda_v1`) pilot on CUDA:

```bash
KERNEL_BACKEND_INT8_PILOT=1 uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

Set `KERNEL_BACKEND_CORS_ORIGINS` (comma-separated origins) when serving `frontend/` from another host.

The browser uses `GET /capabilities` to discover which precision modes are
available. Successful JSON and NDJSON results include the loaded model's
`dtype` when known. For INT8, this is the activation dtype.

Run backend tests from the repository root:

```bash
uv run --locked --all-packages --all-groups python -m pytest -c backend/pyproject.toml backend/tests -v -ra
```
This suite validates API endpoints using mocked model loading and generation, but does not validate production server startup or real-model API inference.

Or from `backend/`:

```bash
uv run --locked --all-packages --all-groups python -m pytest -v -ra
```

- `KERNEL_BACKEND_INT8_PILOT=1` loads pinned `float16` and INT8 (`cuda_v1`) `Qwen/Qwen3-0.6B` models. Set `KERNEL_BACKEND_GRAPH_PILOT=1` as well to opt into CUDA graphs for greedy and sampled requests with optional attention or MLP scaling. Noise interventions and requests whose rendered prompt and generation budget exceed 2048 tokens use eager generation. With both flags set, INT8 uses FP16 scratch during prefill in either mode.
- Set `generation.seed` to an integer between 0 and 9007199254740991 for repeatable sampling on the same execution path and device. Each condition uses its own sampling sequence.
- Attention and MLP `scale` values must be between `-100` and `100`, inclusive.
- Success responses report the resolved `execution_mode` and optional generation metrics. `ttft_ms` measures the first generated token, `first_text_ms` measures the first nonempty chunk produced for streaming, and `decode_tok_s` measures generation after the first token. These timings exclude queue wait, tokenization, cold capture, and network transit.
- See the [root README](../README.md) for workspace and quant validation commands.
