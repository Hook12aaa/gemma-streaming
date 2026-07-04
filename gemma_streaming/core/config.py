"""Resolve a model_id into everything streaming needs; no hand-authored state."""
import json
import os
import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

LAYER_KEY = re.compile(r"^(.*?)\.?layers\.(\d+)\.")


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    snapshot_path: str
    num_layers: int
    layer_attr: str


def cache_dir(model_id: str) -> Path:
    root = Path(os.environ.get("GEMMA_STREAMING_CACHE",
                               Path.home() / ".cache" / "gemma-streaming"))
    return root / model_id.replace("/", "--")


def _header(path: Path) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def resolve(model_id: str, snapshot_path: str) -> ModelConfig:
    files = sorted(Path(snapshot_path).glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors under {snapshot_path}")
    prefixes, indices = set(), set()
    for f in files:
        for name in _header(f):
            if name == "__metadata__":
                continue
            if name.startswith(("vision_tower.", "multi_modal_projector.")):
                continue
            m = LAYER_KEY.match(name)
            if m:
                prefixes.add(m.group(1))
                indices.add(int(m.group(2)))
    if len(prefixes) != 1:
        raise SystemExit(
            f"expected one transformer layer stack, found prefixes {sorted(prefixes)}"
            "; this model is not supported")
    prefix = prefixes.pop()
    layer_attr = f"{prefix}.layers" if prefix else "layers"
    return ModelConfig(model_id, str(snapshot_path), max(indices) + 1, layer_attr)


def setup(model_id: str) -> ModelConfig:
    from mlx_lm.utils import _download
    snapshot = _download(model_id)
    if isinstance(snapshot, tuple):
        snapshot = snapshot[0]
    cfg = resolve(model_id, str(snapshot))
    d = cache_dir(model_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    return cfg


def load_config(model_id: str) -> ModelConfig:
    p = cache_dir(model_id) / "config.json"
    if not p.exists():
        raise SystemExit(
            f"no config for {model_id!r}; run: gemma-streaming setup {model_id}")
    return ModelConfig(**json.loads(p.read_text()))
