"""Who owns which bytes: safetensors headers only, nothing materialized."""
import json
import re
from pathlib import Path

from gemma_streaming.core.config import ModelConfig, _header, cache_dir

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def dissect(cfg: ModelConfig) -> dict:
    tensors: dict[str, int] = {}
    for path in sorted(Path(cfg.snapshot_path).glob("*.safetensors")):
        for name, meta in _header(path).items():
            if name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            tensors[name] = end - begin
    layers: dict[str, int] = {}
    embed = head = other = vision = 0
    for name, nbytes in tensors.items():
        if name.startswith(("vision_tower.", "multi_modal_projector.")):
            vision += nbytes
            continue
        m = LAYER_RE.search(name)
        if m:
            layers[m.group(1)] = layers.get(m.group(1), 0) + nbytes
        elif "embed_tokens" in name:
            embed += nbytes
        elif "lm_head" in name:
            head += nbytes
        else:
            other += nbytes
    return {"layers": layers, "embed_bytes": embed, "head_bytes": head,
            "other_bytes": other, "vision_bytes": vision,
            "total_bytes": sum(tensors.values())}


def dissect_cached(cfg: ModelConfig) -> dict:
    p = cache_dir(cfg.model_id) / "dissection.json"
    if p.exists():
        return json.loads(p.read_text())
    d = dissect(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2))
    return d
