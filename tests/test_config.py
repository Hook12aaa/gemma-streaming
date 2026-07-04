import json
import struct
from pathlib import Path

import pytest

from gemma_streaming.core.config import ModelConfig, load_config, resolve


def write_fake_safetensors(path: Path, names: list[str]) -> None:
    header = {n: {"dtype": "F32", "shape": [1], "data_offsets": [i * 4, i * 4 + 4]}
              for i, n in enumerate(names)}
    blob = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(b"\x00" * (4 * len(names)))


def test_resolve_discovers_layer_attr_and_count(tmp_path):
    names = [f"language_model.model.layers.{i}.mlp.gate_proj.weight" for i in range(3)]
    names += ["language_model.model.embed_tokens.weight"]
    write_fake_safetensors(tmp_path / "model.safetensors", names)
    cfg = resolve("fake/model", str(tmp_path))
    assert cfg == ModelConfig("fake/model", str(tmp_path), 3,
                              "language_model.model.layers")


def test_load_config_missing_tells_user_to_setup(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMMA_STREAMING_CACHE", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        load_config("nobody/nothing")
    assert "setup" in str(e.value)
