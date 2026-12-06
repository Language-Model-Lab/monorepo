# quant
Performs quantization of Qwen3-0.6B weights (the Kernel portion of project)

src/quant/loading.py loads the 16 bit model with `load_model` and loads the INT8 model with `load_int8_model`, and records the baseline datatype with `BASELINE_DTYPE`

src/quant/data.py loads WikiText-2 raw text for the purpose of evaluation, splits it into token chunks, and builds chat template inputs for the prompts in src/quant/prompts.json

src/quant/quantize.py performs the bulk of the suppression work. it contains symmetric per output channel INT8 quantization and weight error statistics

src/quant/quantized_linear.py consists of `QuantizedLinear`, the drop in replacement for `nn.Linear`. Its `backend` selects how the INT8 weights execute:
- `"reference"` (default): FP32 math, `scales * (x @ q^T) + bias`, cast to the input dtype.
- `"cuda"`: an input with exactly one vector (batch-1 decode) runs the v0 INT8 GEMV kernel; any other input, including prefill, runs the reference arithmetic. It needs CUDA tensors and FP16/BF16 activations, never falls back to CPU, and is inference-only: inputs that require grad are rejected while grad mode is on.
- `"cuda_v1"`: the same dispatch and inference contract, using one warp per output row and aligned 16-byte weight loads. Misaligned rows and tails use scalar loads. `"cuda"` continues to select v0 for comparison.

src/quant/surgery.py then swaps out any linear layers inside the decoders with `QuantizedLinear`. Note: it never touches `lm_head`, which shares its tensor with the embedding. `set_backend_(model, backend)` switches every `QuantizedLinear` between `"reference"` and `"cuda"` in place. It changes only how the INT8 weights execute, not the weights or the model's precision.

src/quant/gemv.py is the Python entry point for the kernels in src/quant/csrc/gemv.cu: `int8_gemv` and `gemv_16bit_control` (the same structure with 16-bit weights). The v0 kernels use one thread per output row with FP32 accumulation; they are correctness baselines and deliberately unoptimized. The extension builds on first use.

`int8_gemv_v1` and `gemv_16bit_control_v1` expose v1 without changing the v0 functions. Both versions retain FP32 accumulation, scale-after-dot arithmetic, and the same tensor boundary checks. `set_backend_(model, "cuda_v1")` selects v1 throughout an INT8 model.

src/quant/decode.py computes teacher-forced logits for a fixed continuation through the KV cache (`cached_decode_logits`) or in one uncached pass (`full_prefix_logits`), plus `greedy_continuation`. Row i is the query position P - 1 + i, which predicts `continuation[i]`.

src/quant/decode_validation.py holds the CUDA decode acceptance gates: comparisons G1-G3 held to the model's measured 16-bit noise, per-path kernel-call coverage, and a per-call local check of every kernel output against the reference expression. src/quant/precision.py provides `ieee_fp32_matmul()`, the explicit FP32 policy for numerical oracles. src/quant/provenance.py provides the source manifest and snapshot used as source identity in evidence runs.

src/quant/fidelity.py compares a reference model with a quantized copy. It has per layer activations, sliding window perplexity and logit agreement, and seeded side by side generation.

src/quant/ext.py JIT-builds the CUDA sources in src/quant/csrc/ (sm_89 by default). src/quant/csrc/bandwidth.cu is the streaming-read kernel used to measure peak DRAM bandwidth.

src/quant/bench/ is the benchmark harness: CUDA-event timing with L2 flushing (timing.py), NVML telemetry in a separate process with run rejection and run-condition metadata (telemetry.py), end-to-end decode timing (e2e.py), and CSV/JSON output to results/bench/ (report.py).

scripts/ contains the experiment scripts. Each one writes its output to results/.

## Usage
```
uv sync
uv run pytest              # fast CPU tests on a tiny random Qwen3
uv run pytest -m gpu       # GPU tests; the first run builds the CUDA extension
uv run pytest -m model     # tests on the real checkpoint (CUDA GPU)
uv run python scripts/inventory.py            # model inventory
uv run python scripts/dtype_check.py          # BF16 vs FP16 baseline decision
uv run python scripts/quant_error_report.py   # INT8 weight error per layer
uv run python scripts/fidelity.py             # FP16 vs INT8-reference fidelity
uv run python scripts/peak_bandwidth.py       # measured peak bandwidth (run before bench_linear)
uv run python scripts/bench_linear.py --backend cublas_fp16   # per-shape batch-1 linear timing
uv run python scripts/bench_e2e.py --precision fp16           # TTFT and decode tok/s at 512/1024/4096
uv run python scripts/validate_cuda_decode.py --dtype float16 # CUDA cached decode vs reference (real model)
uv run python scripts/snapshot_source.py aggregate            # current source identity
```

Set `QUANT_REQUIRE_CUDA=1` for GPU and model test runs used as validation: the run then fails if CUDA is unavailable or a test other than a `multi_gpu` one is skipped. `scripts/check_installed_gemv.py` is meant to be copied out and run from an isolated environment with the wheel installed (see K-PLAN-002 stage 4).

Benchmarks expect AC power and the performance power profile (`powerprofilesctl set performance`); the scripts warn otherwise. To lock clocks, run `sudo nvidia-smi -lgc <MHz>` first, pass `--locked-sm-mhz` to bench_e2e.py, and reset with `sudo nvidia-smi -rgc` afterwards.

## Comparing kernel versions

Run from `quant/`, retaining results in a new directory (the paths below are examples):

```bash
uv run --locked --all-packages --all-groups python scripts/peak_bandwidth.py --out-dir results/bench/comparison
uv run --locked --all-packages --all-groups python scripts/bench_linear.py --backend int8_v1 --peak-file results/bench/comparison/peak_bandwidth.json --out-dir results/bench/comparison
```

Repeat the second command with `cublas_fp16`, `int8_v0`, `fp16_control_v0`, and `fp16_control_v1`.
The linear and peak scripts return nonzero and replace headline reports with invalid diagnostic reports if retries are exhausted. Matched reads must pass independently. Linear comparisons require an explicitly valid peak artifact from the same GPU UUID; historical artifacts without this metadata must be regenerated. Raw attempts, source aggregate, and the peak artifact hash are retained in JSON. These timings include the Python wrapper and output allocation; they are not preallocated kernel-only latency or end-to-end generation speedups. Existing end-to-end reporting remains separate work.

For cached-decode validation use `scripts/validate_cuda_decode.py --backend cuda_v1 --dtype float16 --revision <commit>` (and repeat for BF16). V1 reports have a `_v1` filename suffix. GPU tests and memcheck in `tests/test_gemv.py` exercise both implementations, including alignment fallbacks.

K-PLAN-003 adds an extended set (the original eight prompts plus two retained stress
prompts). Use `--prompt-set extended --tokens 64`; formal validation still defaults
to the eight packaged prompts. Validation saves a hashed workload file containing
exact prompt tokens, fixed continuations, dtype, checkpoint, and chat settings.
`--workload-file` replays and validates an existing workload rather than generating
new tokens. Existing workloads with incompatible metadata or hashes are rejected.

From `quant/`, in the locked environment:

```bash
uv run --locked --all-packages --all-groups python scripts/diagnose_bf16_decode.py --out-dir results/diagnosis
uv run --locked --all-packages --all-groups python scripts/bench_cached_decode.py --dtype float16 --out-dir results/cached
uv run --locked --all-packages --all-groups python scripts/bench_cached_decode.py --dtype bfloat16 --out-dir results/cached
```

The diagnostic command replays the November 11 stress continuations and records
reference-only SDPA repeats, disabled BF16 reduced-precision reduction, eager
attention, and an FP16 control. All five diagnostic executions replay the same
saved BF16 continuations, including the FP16 control; FP16 benchmark workloads
separately retain their own reference-generated continuations. It preserves baseline gate failures (exit 1),
distinguishes execution errors (exit 2), and restores hooks and numerical settings.
Its default historical evidence path requires the repository checkout.

The controlled benchmark defaults to the pinned Qwen3 revision, all ten prompts,
64 continuation tokens (63 cached steps), and ten accepted runs after two warmups
for each of `reference`, `cuda`, and `cuda_v1`. It uses one resident quantized
model, rotates backend order, and starts every run with a fresh cache. Prefill
wall time and decode wall time are reported separately, with CUDA-event timings
and peak allocated memory in JSON. Inputs are preloaded; token sampling, validation
hooks, compilation, and transfers are outside timing. Results describe teacher-forced
model decode, not sampled generation or TTFT. No artificial queue-ahead delay is
used in this runtime benchmark.

Every backend must pass the existing numerical and dispatch checks on the exact
workload before timing begins. Failed preflight or exhausted telemetry retries
returns nonzero and replaces prior summaries with an invalid report. All attempts,
telemetry, source start/end identities, workload hash, and checkpoint metadata are
retained. BF16 failure does not prevent a separate FP16 run. Use
`--expect-aggregate <sha256>` with a frozen snapshot for evidence runs.

## Original FP16 versus INT8 model comparison

K-PLAN-004 adds a separate command; the existing benchmarks keep their defaults.
From `quant/`:

```bash
uv run --locked --all-packages --all-groups python scripts/bench_fp16_comparison.py --out-dir results/fp16-comparison --expect-aggregate <sha256>
```

This compares original FP16 weights with INT8 `reference`, `cuda` (v0), and
`cuda_v1`, all with FP16 activations, SDPA, and the pinned checkpoint. It reuses
K-PLAN-003's retained ten-prompt, 64-token FP16 workload; `--workload-file` can
select another compatible saved workload. Missing/incompatible workloads fail
instead of generating tokens. Every candidate processes identical continuation
IDs, regardless of which tokens it would select itself.
CUDA extensions are explicitly prepared outside timing even with `--warmup 0`.

All four correctness preflights complete before measurement. The original FP16
model must pass the existing FP16 cached/full-prefix G2 gate with zero custom
kernel calls; INT8 paths retain their existing gates and exact coverage checks.
Cross-model quantization differences are not kernel-equivalence failures.

Measurement uses eight fresh processes: `fp16`, `reference`, `cuda`, `cuda_v1`,
then the reverse order. Only one model is resident during each measurement.
Defaults are ten accepted runs per prompt/candidate, split five per block, with
two warmups per prompt/load and ten attempts per block (`--max-attempts 20` total).
Run counts and attempt budgets must be even. Wall and CUDA-event timings retain
the existing separate prefill/63-step teacher-forced decode boundaries.

Reports include all attempts, raw telemetry, block and combined medians/IQRs,
latency ratios against FP16, resident allocated memory before any forward pass,
full-run peak allocated memory, and growth above the resident allocation. These
are PyTorch allocated bytes, not total driver-resident GPU memory. Inputs,
workspaces, cache growth, and temporaries contribute to peak growth. All workers
must match checkpoint, workload, source, GPU UUID, dependencies, and numerical
policy. Failed preflight, exhausted retries, or identity drift invalidates the
whole comparison and replaces stale summaries. No speedup is required.

See [the K-PLAN-004 evidence record](../documentation/integration/fp16-comparison-validation.md)
for results and limitations. BF16 finding K3-005 remains open.

## Cached WikiText-2 fidelity and BF16 attention trace

From `quant/`, run these in the locked environment with CUDA available:

```bash
uv run --locked --all-packages --all-groups python scripts/eval_cached_fidelity.py --pilot --out-dir results/cuda-fidelity
uv run --locked --all-packages --all-groups python scripts/eval_cached_fidelity.py --out-dir results/cuda-fidelity
uv run --locked --all-packages --all-groups python scripts/trace_bf16_attention.py --out-dir results/bf16-trace
```

The corpus command uses the pinned Qwen3 checkpoint, the pinned WikiText-2 raw
test split, and the retained FP16 workload for preflight. It scores identical
targets across original FP16, INT8 reference, and INT8 v1 with fresh caches per
window. Whole-window FP16 and INT8-reference controls use the same scoring
positions. It records dispatch by kernel version and projection, and reports
perplexity and pairwise logit metrics. The pilot scores the first 16 windows in
its own output directory. The full run takes several GPU hours and saves a
checkpoint after every verified window. Use `--resume` to reuse a contiguous
prefix with matching source, model, corpus, device, and numerical policy.

The BF16 command replays the retained stress pair and traces selected query
and visible key/value states. Reports include causal shape and explicit FP32
attention controls. Exit 1 means the trace completed and the stress gates
failed. Exit 2 means execution could not complete. Use `--expect-aggregate`
for frozen source evidence and `--workload-file` to select a compatible saved
workload for either command.

## Installed runtime resources

The wheel bundles `src/quant/prompts.json` and CUDA source files under
`src/quant/csrc/`. Prompt loading and JIT compilation locate these using
`importlib.resources`, so they also work outside the source checkout. CUDA
compilation still requires a compatible toolkit, host compiler, GPU, and Ninja;
the wheel contains source files rather than precompiled CUDA extensions.

Experiment scripts and generated `results/` remain checkout-oriented and are not
wheel resources. Run the documented scripts from `quant/`.
