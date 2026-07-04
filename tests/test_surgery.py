import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import pytest

from gemma_streaming.surgery import (ReGLUMLP, ZeroFracMeter, apply_reglu,
                                     attach_meters, resolve_surgery)


class FakeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=False)
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = FakeMLP()


class FakeModel(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.layers = [FakeLayer() for _ in range(n)]


def test_apply_reglu_swaps_only_named_layers():
    m = FakeModel()
    apply_reglu(m, "layers", (1, 3))
    assert isinstance(m.layers[1].mlp, ReGLUMLP)
    assert not isinstance(m.layers[0].mlp, ReGLUMLP)


def test_zero_frac_meter_measures_relu_zeros():
    m = FakeModel()
    apply_reglu(m, "layers", (0,))
    m.layers[0].mlp.gate_proj.weight = mx.concatenate(
        [mx.ones((2, 4)), -mx.ones((6, 4))], axis=0)  # 6/8 rows zeroed by relu
    meter = attach_meters(m, "layers", (0,))
    out = m.layers[0].mlp(mx.ones((1, 2, 4)))
    mx.eval(out)
    assert abs(meter.mean - 0.75) < 1e-6


def test_metered_mlp_preserves_parameter_keys():
    baseline = FakeModel()
    unoperated = sorted(
        k for k, _ in mlx.utils.tree_flatten(baseline.layers[0].parameters()))

    m = FakeModel()
    apply_reglu(m, "layers", (0,))
    attach_meters(m, "layers", (0,))
    keys = sorted(
        k for k, _ in mlx.utils.tree_flatten(m.layers[0].parameters()))

    assert keys == unoperated
    assert "mlp.gate_proj.weight" in keys
    assert "mlp.up_proj.weight" in keys
    assert "mlp.down_proj.weight" in keys
    assert not any("mlp.inner." in k for k in keys)


def test_resolve_surgery_modes():
    assert resolve_surgery("none", 34) == ()
    assert resolve_surgery("even:4", 34) == (0, 11, 22, 33)
    with pytest.raises(SystemExit):
        resolve_surgery("even:9", 34)   # K > 8 refused
    ranked = resolve_surgery("ranked:8", 34)
    data = json.loads((Path("gemma_streaming/data/surgery_layers.json")).read_text())
    assert list(ranked) == sorted(data["ranked"])
    assert resolve_surgery("ranked:3", 34) == (1, 2, 3)  # top-3 amenable = 2,3,1 -> sorted
