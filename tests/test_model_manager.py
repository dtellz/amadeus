import json
import struct

import pytest

from app.config import AppConfig, MODEL_REPO_ID
from app.services.model_manager import (
    REQUIRED_FILES,
    WEIGHT_FILES,
    ModelManager,
    ModelOperationError,
    validate_snapshot,
)


def write_safetensors_header(path):
    header = json.dumps({"tensor": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")


def make_snapshot(tmp_path):
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tokenizer.json").write_text("{}")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "minimax_music3"}))
    for name in WEIGHT_FILES:
        write_safetensors_header(tmp_path / name)
    return tmp_path


def test_complete_snapshot_is_validated(tmp_path):
    path = make_snapshot(tmp_path)
    assert validate_snapshot(path) > 0


def test_missing_component_is_named(tmp_path):
    path = make_snapshot(tmp_path)
    (path / "vocoder.safetensors").unlink()
    with pytest.raises(ModelOperationError, match="vocoder.safetensors"):
        validate_snapshot(path)


def test_corrupt_safetensors_header_is_rejected(tmp_path):
    path = make_snapshot(tmp_path)
    (path / "transformer.safetensors").write_bytes(b"partial")
    with pytest.raises(ModelOperationError, match="transformer.safetensors"):
        validate_snapshot(path)


def test_pinned_snapshot_without_main_ref_is_rediscovered(tmp_path):
    cache = tmp_path / "cache"
    snapshot = (
        cache
        / f"models--{MODEL_REPO_ID.replace('/', '--')}"
        / "snapshots"
        / ("a" * 40)
    )
    snapshot.mkdir(parents=True)
    make_snapshot(snapshot)
    config = AppConfig(
        app_host="127.0.0.1",
        app_port=7860,
        app_port_explicit=False,
        backend_port=11235,
        backend_port_explicit=False,
        mlx_serve_bin=None,
        cache_dir=cache,
        output_dir=tmp_path / "output",
        registry_dir=tmp_path / "registry",
        log_level="INFO",
    )
    manager = ModelManager(config, object())
    manager._discover_local_snapshot()
    assert manager.state == "downloaded"
    assert manager.model_path == snapshot.resolve()
