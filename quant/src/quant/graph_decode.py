"""Single-session Qwen3 decode with a static cache and graph-safe masks."""

from contextlib import contextmanager
from ctypes import c_float
from types import MappingProxyType

import torch
from transformers import AttentionInterface, AttentionMaskInterface, StaticCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

from quant.attention import gqa_decode_attention
from quant.quantized_linear import QuantizedLinear


_STATIC_ATTENTION = "quant_static_gqa"


def _static_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                      *, quant_static_cache=None, **kwargs):
    if quant_static_cache is not None and query.shape[2] == 1:
        layer = quant_static_cache.layers[module.layer_idx]
        if key is not layer.keys or value is not layer.values or attention_mask is not None:
            raise RuntimeError("static attention requires its session's unmasked cache tensors")
        if query.dtype in (torch.float16, torch.bfloat16):
            return gqa_decode_attention(query, key, value, layer.cumulative_length, scaling), None
        attention_mask = torch.arange(key.shape[2], device=key.device) < layer.cumulative_length
        attention_mask = attention_mask.view(1, 1, 1, -1)
    return sdpa_attention_forward(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
    )


AttentionInterface.register(_STATIC_ATTENTION, _static_attention)
AttentionMaskInterface.register(_STATIC_ATTENTION, sdpa_mask)


class AblationMasks:
    """Mutable gates for query-head outputs, KV groups, and MLP channels."""

    def __init__(self, model):
        self.model = model
        config = model.config
        self.head_dim = config.head_dim
        device = model.device
        self.stream = torch.cuda.current_stream(device)
        self.gates = MappingProxyType({
            kind: torch.ones((len(model.model.layers), width), device=device, dtype=torch.float32)
            for kind, width in (("head", config.num_attention_heads * self.head_dim),
                                ("kv", config.num_key_value_heads * self.head_dim),
                                ("mlp", config.intermediate_size))
        })

    def set(self, kind, layer, indices, *, enabled=False, scale=None):
        self._check_stream()
        indices = tuple(indices)
        gate = self.gates[kind]
        width = 1 if kind == "mlp" else self.head_dim
        if not 0 <= layer < gate.shape[0] or any(not 0 <= i < gate.shape[1] // width for i in indices):
            raise IndexError("ablation layer or component out of range")
        # Use the same FP32 rounding as activation multiplication, including overflow.
        value = int(enabled) if scale is None else c_float(scale).value
        for index in indices:
            gate[layer, index * width:(index + 1) * width].fill_(value)

    def reset(self):
        self._check_stream()
        for gate in self.gates.values():
            gate.fill_(1)

    def _check_stream(self):
        if torch.cuda.current_stream(self.model.device) != self.stream:
            raise RuntimeError("ablation masks must be updated on their owning CUDA stream")

    @contextmanager
    def apply(self):
        handles = []
        try:
            for i, layer in enumerate(self.model.model.layers):
                head = self.gates["head"][i]
                kv = self.gates["kv"][i]
                mlp = self.gates["mlp"][i]
                handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
                    lambda _, args, gate=head: ((args[0] * gate).to(args[0].dtype), *args[1:])))
                handles.append(layer.self_attn.v_proj.register_forward_hook(
                    lambda _, args, output, gate=kv: (output * gate).to(output.dtype)))
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(
                    lambda _, args, gate=mlp: ((args[0] * gate).to(args[0].dtype), *args[1:])))
            yield
        finally:
            for handle in handles:
                handle.remove()


class StaticDecode:
    """Owns stable buffers for one batch-one decode stream and cache capacity.

    Use `prefill` before each sequence. Apply changed ablations before prefill so
    the cache is built under the new intervention. Returned graph logits share
    storage with subsequent replays; clone them when retaining multiple steps.
    The model uses a named attention implementation that delegates regular
    forwards to SDPA. Each session passes its own cache only for its forwards.
    """

    @torch.inference_mode()
    def __init__(self, model, capacity, *, masks=None, capture=False):
        if model.device.type != "cuda" or model.training or model.config.model_type != "qwen3":
            raise ValueError("static decode requires an eval-mode CUDA Qwen3 model")
        if model.config._attn_implementation not in ("sdpa", _STATIC_ATTENTION) or any(
                kind != "full_attention" for kind in model.config.layer_types):
            raise ValueError("static decode requires Qwen3 full attention with SDPA")
        if capacity < 2 or (masks is not None and masks.model is not model):
            raise ValueError("invalid cache capacity or ablation mask owner")
        self.model, self.capacity, self.masks = model, capacity, masks
        self.stream = torch.cuda.current_stream(model.device)
        if masks is not None and masks.stream != self.stream:
            raise ValueError("ablation masks and decode must use the same CUDA stream")
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.position = torch.zeros((1, 1), dtype=torch.long, device=model.device)
        self.token = torch.zeros_like(self.position)
        self.key_positions = torch.arange(capacity, device=model.device)
        self.length = None
        self.graph = None
        self._module_hooks = tuple((m._forward_hooks, m._forward_pre_hooks) for m in model.modules())
        self._backends = tuple((m, m.backend) for m in model.modules() if isinstance(m, QuantizedLinear))
        if model.config._attn_implementation == "sdpa":
            model.set_attn_implementation(_STATIC_ATTENTION)
        if capture:
            self._capture()

    def _check_stream(self):
        if torch.cuda.current_stream(self.model.device) != self.stream:
            raise RuntimeError("static decode must run on its owning CUDA stream")

    def _check_hooks(self):
        if any(forward or pre for forward, pre in self._module_hooks):
            raise RuntimeError("use eager decode for external forward hooks")

    def _check_attention(self):
        if self.model.config._attn_implementation != _STATIC_ATTENTION:
            raise RuntimeError("static decode requires its configured attention implementation")

    def _forward(self, ids, positions):
        return self.model(input_ids=ids, position_ids=positions, attention_mask={"full_attention": None},
                          past_key_values=self.cache, use_cache=True, logits_to_keep=1,
                          quant_static_cache=self.cache).logits

    def _step(self):
        logits = self._forward(self.token, self.position)
        self.position.add_(1)
        return logits

    @contextmanager
    def _masked(self):
        if self.masks is None:
            yield
        else:
            with self.masks.apply():
                yield

    def _capture(self):
        self._check_hooks()
        self._check_attention()
        with torch.cuda.device(self.model.device):
            side = torch.cuda.Stream(device=self.model.device)
            side.wait_stream(self.stream)
            with torch.cuda.stream(side), self._masked():
                self._step()
                self.cache.reset()
                self.position.zero_()
                self._step()
                self.cache.reset()
                self.position.zero_()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    self.output = self._step()
            self.stream.wait_stream(side)

    @torch.inference_mode()
    def prefill(self, ids):
        self._check_stream()
        self._check_attention()
        if self.graph is not None:
            self._check_hooks()
            if any(layer.backend != backend for layer, backend in self._backends):
                raise RuntimeError("recapture static decode after changing the linear backend")
        if (ids.ndim != 1 or not 0 < ids.numel() < self.capacity or ids.device != self.model.device
                or ids.dtype != torch.long):
            raise ValueError("expected a one-dimensional prompt on the model device within cache capacity")
        self.length = None
        self.cache.reset()
        with self._masked():
            result = self._forward(ids[None], self.key_positions[:ids.numel()][None])
        self.position.fill_(ids.numel())
        self.length = ids.numel()
        return result

    @torch.inference_mode()
    def step(self, token):
        self._check_stream()
        if self.length is None or self.length >= self.capacity:
            raise RuntimeError("prefill is required and the cache must have room for another token")
        if token.numel() != 1 or token.device != self.model.device or token.dtype != torch.long:
            raise ValueError("expected one int64 token on the model device")
        self.token.copy_(token.reshape(1, 1))
        if self.graph is None:
            self._check_attention()
            with self._masked():
                result = self._step()
        else:
            self.graph.replay()
            result = self.output
        self.length += 1
        return result
