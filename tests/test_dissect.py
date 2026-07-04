from pathlib import Path

from gemma_streaming.core.config import ModelConfig
from gemma_streaming.core.dissect import dissect
from tests.test_config import write_fake_safetensors


def test_dissect_buckets_layers_embed_head_vision(tmp_path):
    names = ["language_model.model.layers.0.mlp.gate_proj.weight",
             "language_model.model.layers.1.mlp.gate_proj.weight",
             "language_model.model.embed_tokens.weight",
             "lm_head.weight",
             "vision_tower.blocks.0.w",
             "language_model.model.norm.weight"]
    write_fake_safetensors(tmp_path / "model.safetensors", names)
    cfg = ModelConfig("fake/m", str(tmp_path), 2, "language_model.model.layers")
    d = dissect(cfg)
    assert set(d["layers"]) == {"0", "1"} and all(v == 4 for v in d["layers"].values())
    assert d["embed_bytes"] == 4 and d["head_bytes"] == 4
    assert d["vision_bytes"] == 4 and d["other_bytes"] == 4
    assert d["total_bytes"] == 24
