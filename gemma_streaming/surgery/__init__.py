"""GeGLU -> ReGLU: swap gelu for relu inside the gate. Zero weight changes;
K <= 8 layers is the measured free regime (quality deltas in data file)."""
import json
from importlib import resources

import mlx.core as mx
import mlx.nn as nn

MAX_LAYERS = 8


class ReGLUMLP(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.gate_proj = inner.gate_proj
        self.up_proj = inner.up_proj
        self.down_proj = inner.down_proj

    def __call__(self, x):
        return self.down_proj(nn.relu(self.gate_proj(x)) * self.up_proj(x))


def _get_layers(model, layer_attr: str):
    obj = model
    for part in layer_attr.split("."):
        obj = getattr(obj, part)
    return obj


def apply_reglu(model, layer_attr: str, layer_indices: tuple[int, ...]) -> None:
    obj = _get_layers(model, layer_attr)
    for i in layer_indices:
        assert not isinstance(obj[i].mlp, ReGLUMLP), f"layer {i} already operated"
        obj[i].mlp = ReGLUMLP(obj[i].mlp)


class ZeroFracMeter:
    def __init__(self):
        self._sum = 0.0
        self._n = 0

    def record(self, frac: float) -> None:
        self._sum += frac
        self._n += 1

    @property
    def mean(self) -> float:
        return self._sum / self._n if self._n else 0.0


class _MeteredMLP(nn.Module):
    def __init__(self, inner: ReGLUMLP, meter: ZeroFracMeter):
        super().__init__()
        self.gate_proj = inner.gate_proj
        self.up_proj = inner.up_proj
        self.down_proj = inner.down_proj
        self.meter = meter

    def __call__(self, x):
        a = nn.relu(self.gate_proj(x))
        self.meter.record(float((a == 0).astype(mx.float32).mean()))
        return self.down_proj(a * self.up_proj(x))


def attach_meters(model, layer_attr: str, indices: tuple[int, ...]) -> ZeroFracMeter:
    obj = _get_layers(model, layer_attr)
    meter = ZeroFracMeter()
    for i in indices:
        assert isinstance(obj[i].mlp, ReGLUMLP), f"layer {i} not operated"
        obj[i].mlp = _MeteredMLP(obj[i].mlp, meter)
    return meter


def _data() -> dict:
    with resources.files("gemma_streaming").joinpath(
            "data/surgery_layers.json").open() as f:
        return json.load(f)


def resolve_surgery(spec: str | None, num_layers: int) -> tuple[int, ...]:
    if spec in (None, "none"):
        return ()
    mode, _, k_str = spec.partition(":")
    if mode not in ("ranked", "even") or not k_str.isdigit():
        raise SystemExit(f"bad --surgery {spec!r} (use ranked:K, even:K, or none)")
    k = int(k_str)
    if not 1 <= k <= MAX_LAYERS:
        raise SystemExit(
            f"--surgery K={k} refused: K <= {MAX_LAYERS} is the measured free "
            "regime (quality collapses super-linearly beyond it)")
    if mode == "ranked":
        ranked = _data()["ranked"]
        return tuple(sorted(ranked[:k]))
    step = (num_layers - 1) / (k - 1) if k > 1 else 0
    return tuple(round(i * step) for i in range(k))
