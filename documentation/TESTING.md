# Tests

- Run each block from the repository root. Subshells keep your shell in the root
after each command. Each suite retains its component's working directory and
pytest configuration, while `uv run` selects the shared environment.

## Frontend

The frontend uses Vitest for automated testing. After installing the frontend dependencies:

```bash
cd frontend
npm test
```

## Backend

```bash
uv run --locked --all-packages --all-groups python -m pytest -c backend/pyproject.toml backend/tests -v -ra
```

From `backend/`, use `uv run --locked --all-packages --all-groups python -m pytest -v -ra`.

- Validates schemas, generation helpers, intervention functions, streamed output, and API endpoint behavior. The expectation is **49 passed**. This suite validates API endpoints using mocked model loading and generation, but does not validate production server startup or real-model API inference.

#### Manual API Testing

Manual testing of the API can be carried out independently of the frontend. 
First, start the API by running the following from the repository root:

```bash
uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

For quick manual tests, in a separate terminal, use the following with the desired prompt and endpoint (streamed output endpoint shown):

```bash
curl -N -X POST http://127.0.0.1:8000/generate/stream \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "Explain why the Earth spins.",
        "configuration_a": {"generation": {}},
        "configuration_b": {"generation": {}}
    }'
```

The `-N` flag disables curl's output buffering.

Alternatively, use the interactive API documentation.

## Quant

### Quant CPU

```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python -m pytest -v -ra
)
```

- Validates quantization, layer replacement, fidelity helpers, and benchmark
utilities. Tests use small randomly initialized models where needed. The default
configuration excludes GPU and real-model tests: **52 passed, 15 deselected**.

### Quant GPU

```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python -m pytest -v -ra -m gpu
)
```

- Validates CUDA timing, streaming reads, and telemetry. It requires a CUDA capable
NVIDIA GPU.
- Extension builds also require a compatible CUDA toolkit/compiler and
host C++ compiler.
- Ninja is included in quant's dependencies.
- CUDA extension sources currently target compute capability 8.9 by default.
- First use may compile an extension. The migration baseline is **9 passed, 58 deselected**; check for skipped tests when validating a machine without CUDA.

### Quant real model

```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python -m pytest -v -ra -m model
)
```

- Validates prompt construction, quantized model surgery, preserved embedding ties,
and generation using the real Qwen3-0.6B checkpoint. 
- Requires a CUDA GPU and model weights, which may be downloaded. 
- The migration baseline is **6 passed, 61 deselected**.
- Record in [independent baselines] and [workspace validation] dedicated documentation

### Quant experiments

- See [quant's README](quant/README.md) for fidelity and performance experiment
commands. Run scripts from `quant/` through the shared environment, for example:

```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python scripts/quant_error_report.py
)
```

*Note:* Preserve results and validation logs separately when they are needed for comparison.
Performance experiments require controlled hardware conditions which means passing tests alone does not establish benchmark equivalence.