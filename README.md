# KernelBackend

A Qwen3-0.6B experimentation project for comparing model behavior across
precisions and interventions. The FastAPI backend exposes generation and
attention/MLP interventions. The quant package provides weight-only INT8
inference and CUDA kernels.

| Path | Role |
| --- | --- |
| [backend/](backend/README.md) | FastAPI app, model loading, generation, and interventions |
| [quant/](quant/README.md) | INT8 model loading, CUDA inference, and validation |
| `notebooks/` | Exploratory model and intervention notebooks |
| [documentation/](documentation/README.md) | Shared design references |

## Set up the workspace

Install [uv](https://docs.astral.sh/uv/) and Python 3.14. Run from the repository root.

```bash
uv sync --locked --all-packages --all-groups
```

Both Python packages use the root `.venv` and `uv.lock`. Use `uv run` to run
workspace commands. After editing a member's `pyproject.toml`, run `uv lock`
from the root, review the lockfile diff, and sync again.

## Start the API

```bash
uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

Use `POST /generate` or open the [interactive API docs](http://127.0.0.1:8000/docs).
Sample requests are in [backend/JSON_examples/](backend/JSON_examples/). Startup
loads the standard Qwen3-0.6B Transformers model and may download its weights
and tokenizer. Quantized serving is planned, and the API's latency fields are
currently placeholders.

## Run tests

Run from the repository root.

```bash
uv run --locked --all-packages --all-groups python -m pytest -c backend/pyproject.toml backend/tests
(cd quant && uv run --locked --all-packages --all-groups python -m pytest)
```

See the [quant README](quant/README.md) for model loading, CUDA setup,
and GPU and real-model tests.
