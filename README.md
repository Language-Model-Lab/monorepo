# Language Model Lab

An AI language model experimentation project combining a browser-based frontend, a FastAPI backend, weight only quantization, and CUDA benchmarking for Qwen3-0.6B.

The repository uses a uv workspace so each Python component declares its own dependencies, while one root `uv.lock` and root `.venv` provide a shared development environment.

## Repository layout

| Path | Role |
|---|---|
| `frontend/` | Browser-based interface for experiments, sending API requests, and displaying outputs. |
| `backend/` | API, generation settings, model loading, and attention/MLP interventions |
| `quant/` | Quantization library, CUDA sources, fidelity checks, and benchmark scripts |
| `notebooks/` | Exploratory model and intervention notebooks |
| [documentation/](documentation/README.md) | Shared design references |

## Set up the workspace

Install [uv](https://docs.astral.sh/uv/) and Python 3.14. Run from the repository root.

```bash
uv sync --locked --all-packages --all-groups
```

- This installs both Python workspace components and their development dependencies into the root `.venv`. 
`--locked` rejects an old lockfile instead of changing it. Run this after cloning or pulling dependency changes.

- Manual environment activation is unnecessary. If an environment from another
checkout is active, you can `deactivate` it first. Use `uv run` to put shared environment tools, including Ninja for CUDA extension builds, on PATH.  

- Verify the interpreter and quant package location:

```bash
uv run --locked --all-packages --all-groups python -c \
  "import sys, quant; print(sys.executable); print(quant.__file__)"
```

Expect the root `.venv/bin/python` and this checkout's
`quant/src/quant/__init__.py`.

## Start the API

```bash
uv run --locked --all-packages --all-groups python -m uvicorn kernel_backend.api:app
```

- The server exposes `POST /generate` and `POST /generate/stream`; interactive API documentation is available at <http://127.0.0.1:8000/docs>. Example requests are in `backend/JSON_examples/`.
Startup loads `Qwen/Qwen3-0.6B` and may download its tokenizer and model weights.
Allow sufficient memory for the model. Device placement is selected automatically.

Set the following environment variables before the same launch command. Both
pilot profiles require a CUDA GPU that supports `cuda_v1`.

| Profile | `KERNEL_BACKEND_INT8_PILOT` | `KERNEL_BACKEND_GRAPH_PILOT` |
| --- | --- | --- |
| Standard startup | Unset | Unset |
| Matched eager baseline | `1` | Unset |
| Graph pilot | `1` | `1` |

Use the matched eager baseline to compare against the graph pilot with the same
pinned models. Each condition reports the kernel and execution mode it used.

## Start the frontend

The frontend is located in `frontend/` and consists of HTML, CSS, and JavaScript, using Vite as the development server. Node.js and npm are required.

From the repository root, install the frontend dependencies and start the development server:

```bash
cd frontend
npm ci
npm run dev
```

By default, Vite serves the frontend at <http://localhost:5173>. The FastAPI backend must be started separately. The frontend sends generation requests to the backend through `POST /generate/stream`. If Vite uses a different port, update the allowed CORS origins in the backend's `api.py` and restart the backend.

For additional information on frontend development, testing, and production builds, see the [frontend README](frontend/README.md).

## Run tests

For detailed descriptions of all tests, please see the [testing README](documentation/TESTING.md).

Run each block from the repository root.

### Frontend

The frontend uses Vitest for automated testing. After installing the frontend dependencies:

```bash
cd frontend
npm test
```

### Backend

```bash
uv run --locked --all-packages --all-groups python -m pytest -c backend/pyproject.toml backend/tests
(cd quant && uv run --locked --all-packages --all-groups python -m pytest)
```

From `backend/`, use `uv run --locked --all-packages --all-groups python -m pytest -v -ra`.

### Quant
#### Quant CPU
```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python -m pytest -v -ra
)
```
#### Quant GPU
```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python -m pytest -v -ra -m gpu
)
```
#### Quant real model
```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python -m pytest -v -ra -m model
)
```
#### Quant experiments
```bash
(
  cd quant &&
  uv run --locked --all-packages --all-groups python scripts/quant_error_report.py
)
```

## Updating Python dependencies

After modifying a component's pyproject.toml, update the workspace lockfile and synchronize the environment from the repository root:

```bash
uv lock
uv sync --locked --all-packages --all-groups
```
