from kernel_backend import interventions
from kernel_backend.errors import InvalidLayerError, InvalidHeadError
import pytest
from unittest.mock import MagicMock
import torch
import torch.nn as nn
from types import SimpleNamespace

class TinyDownProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2, bias=False)
        self.last_input = None

    def forward(self, x):
        self.last_input = x.clone()
        return self.linear(x)

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = TinyDownProj()

class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = TinyMLP()
        self.self_attn = TinyAttention()

class TinyInnerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyLayer()])

class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyInnerModel()
        self.config = SimpleNamespace(
            num_hidden_layers=1,
            intermediate_size=4,
            num_attention_heads=4
        )

class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = 2
        self.o_proj = TinyOutProj()

class TinyOutProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 4, bias=False)
        self.last_input = None

    def forward(self, x):
        self.last_input = x.clone()
        return self.linear(x)

def test_head_scaling():
    model = TinyModel()

    handle, head_indices, layer_idx = interventions.add_head_scaling(
                                                model=model, 
                                                head_indices= [0,2], 
                                                layer_idx= 0,
                                                scale=0.0)
    assert len(head_indices) == 2
    
    x = torch.tensor([[1., 2., 3., 4., 5., 6., 7., 8.]])
    model.model.layers[0].self_attn.o_proj(x)
    modified = model.model.layers[0].self_attn.o_proj.last_input
    handle.remove()

    assert torch.all(modified[..., [0,1,4,5]] == 0)
    assert torch.equal(modified[..., [2,3,6,7]], x[..., [2,3,6,7]])

def test_mlp_scaling():
    model = TinyModel()

    handle, indices, layer_idx, proportion = interventions.add_mlp_scaling(
                                            model=model, 
                                            layer_idx=0, 
                                            proportion=0.5,
                                            scale=0.0 
                                            )
    assert len(indices) == 2
    
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    model.model.layers[0].mlp.down_proj(x)
    modified = model.model.layers[0].mlp.down_proj.last_input
    handle.remove()

    assert torch.all(modified[..., indices] == 0)

    mask = torch.ones(x.shape[-1], dtype=torch.bool)
    mask[indices] = False

    assert torch.equal(modified[..., mask], x[..., mask])

    
def test_head_scaling_invalid_head():
    model = TinyModel()

    with pytest.raises(InvalidHeadError):
        handle, head_indices, layer_idx = interventions.add_head_scaling(
                                                    model=model, 
                                                    head_indices= [999], 
                                                    layer_idx= 0,
                                                    scale=0.0)

def test_mlp_scaling_invalid_layer():
    model = TinyModel()

    with pytest.raises(InvalidLayerError):
        handle, indices, layer_idx, proportion = interventions.add_mlp_scaling(
                                                model=model, 
                                                layer_idx=999, 
                                                proportion=0.5,
                                                scale=0.0 
                                                )


def _tiny_quantized_model():
    from quant.quantized_linear import QuantizedLinear

    class CaptureQuantLinear(QuantizedLinear):
        def __init__(self, in_features, out_features):
            super().__init__(in_features, out_features, bias=False, backend="reference", bias_dtype=torch.float32)
            self.qweight.copy_(torch.ones_like(self.qweight))
            self.scales.fill_(0.1)
            self.last_input = None

        def forward(self, x):
            self.last_input = x.clone()
            return super().forward(x)

    model = TinyModel()
    model.model.layers[0].self_attn.o_proj = CaptureQuantLinear(8, 4)
    model.model.layers[0].mlp.down_proj = CaptureQuantLinear(4, 2)
    return model


def test_head_noise_on_quantized_linear_seeded_and_advances():
    model = _tiny_quantized_model()
    assert not hasattr(model.model.layers[0].self_attn.o_proj, "weight")

    x = torch.zeros((1, 8), dtype=torch.float32)
    h1, _, _, _, _ = interventions.add_head_noise(model, head_indices=[0, 2], layer_idx=0, sigma=0.5, seed=11)
    try:
        model.model.layers[0].self_attn.o_proj(x)
        step1 = model.model.layers[0].self_attn.o_proj.last_input.clone()
        model.model.layers[0].self_attn.o_proj(x)
        step2 = model.model.layers[0].self_attn.o_proj.last_input.clone()
    finally:
        h1.remove()

    assert torch.any(step1[..., [0, 1, 4, 5]] != 0)
    assert torch.all(step1[..., [2, 3, 6, 7]] == 0)
    assert not torch.equal(step1, step2)

    h2, _, _, _, _ = interventions.add_head_noise(model, head_indices=[0, 2], layer_idx=0, sigma=0.5, seed=11)
    try:
        model.model.layers[0].self_attn.o_proj(x)
        replay = model.model.layers[0].self_attn.o_proj.last_input.clone()
    finally:
        h2.remove()

    assert torch.equal(step1, replay)


def test_mlp_noise_on_quantized_linear_seeded_and_advances():
    model = _tiny_quantized_model()
    assert not hasattr(model.model.layers[0].mlp.down_proj, "weight")

    x = torch.zeros((1, 4), dtype=torch.float32)
    h1, indices, _, _, _, _ = interventions.add_mlp_noise(
        model, layer_idx=0, proportion=0.5, sigma=0.5, seed=21
    )
    try:
        model.model.layers[0].mlp.down_proj(x)
        step1 = model.model.layers[0].mlp.down_proj.last_input.clone()
        model.model.layers[0].mlp.down_proj(x)
        step2 = model.model.layers[0].mlp.down_proj.last_input.clone()
    finally:
        h1.remove()

    assert len(indices) == 2
    assert torch.any(step1[..., indices] != 0)
    assert not torch.equal(step1, step2)

    h2, _, _, _, _, _ = interventions.add_mlp_noise(
        model, layer_idx=0, proportion=0.5, sigma=0.5, seed=21
    )
    try:
        model.model.layers[0].mlp.down_proj(x)
        replay = model.model.layers[0].mlp.down_proj.last_input.clone()
    finally:
        h2.remove()

    assert torch.equal(step1, replay)



