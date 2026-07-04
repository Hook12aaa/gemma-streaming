"""One-time repack: one safetensors shard per transformer layer."""
from pathlib import Path

import mlx.core as mx

from gemma_streaming.core.config import ModelConfig, cache_dir


def shard_path(cfg: ModelConfig, idx: int) -> Path:
    return cache_dir(cfg.model_id) / "shards" / f"layer_{idx:02d}.safetensors"


def repack(cfg: ModelConfig) -> Path:
    out_dir = cache_dir(cfg.model_id) / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_weights = {}
    for f in sorted(Path(cfg.snapshot_path).glob("*.safetensors")):
        all_weights.update(mx.load(str(f)))  # lazy handles, nothing materialized
    for idx in range(cfg.num_layers):
        out = shard_path(cfg, idx)
        if out.exists():
            continue
        prefix = f"{cfg.layer_attr}.{idx}."
        shard = {k: v for k, v in all_weights.items() if k.startswith(prefix)}
        assert shard, f"no tensors matched prefix {prefix!r}"
        mx.save_safetensors(str(out), shard)
    return out_dir
