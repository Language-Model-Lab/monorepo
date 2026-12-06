# Quant

`quant` provides weight-only INT8 inference for Qwen3-0.6B. It replaces the
decoder's linear projections while preserving their module paths for hooks
and keeping the tied embedding and output projection in their original
precision.

## Load a model

Sync the workspace using the [root README](../README.md). The example loads
the pinned checkpoint on CUDA, quantizes its weights, and returns a model
and tokenizer.

```python
import torch

from quant.decode_workloads import PINNED_REVISION
from quant.loading import load_int8_model

model, tokenizer = load_int8_model(
    torch.float16,
    backend="cuda_v1",
    revision=PINNED_REVISION,
)
```

| Backend | Role |
| --- | --- |
| `reference` | Default PyTorch path with FP32 arithmetic for INT8 weights |
| `cuda` | Original batch-one CUDA decode kernel |
| `cuda_v1` | Optimized batch-one CUDA decode kernel |

Use `quant.loading.load_model` for the original 16-bit baseline and
`quant.surgery.set_backend_` to switch an existing INT8 model between
execution backends. The FastAPI app currently uses standard Transformers
inference. For integration with arbitrary intervention hooks, use eager
execution. The opt-in `quant.graph_decode.StaticDecode` path uses a batch-one
static cache and tensor masks for graph replay.

## Run quant tests

From `quant/`, use the shared workspace environment.

```bash
uv run --locked --all-packages --all-groups python -m pytest
QUANT_REQUIRE_CUDA=1 uv run --locked --all-packages --all-groups python -m pytest -m 'gpu or model'
```

CUDA tests and kernels require a compatible NVIDIA GPU, CUDA toolkit, and
host C++ compiler. The workspace installs Ninja. First use compiles the
bundled CUDA sources for compute capability 8.9 by default. Real-model tests
also require access to the pinned checkpoint.

Experiment scripts live in [scripts/](scripts/). For repeatable FP16 replay, the
repository includes the [fixed workload](../documentation/artifacts/2026-11-24-k-plan-003/diagnosis/workload_extended_float16_64.json).
