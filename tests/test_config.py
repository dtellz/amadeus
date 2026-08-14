from pathlib import Path

import pytest

from app.config import ConfigError, load_config, validate_loopback_url


def test_config_defaults_are_loopback_and_project_local(monkeypatch):
    for name in (
        "MUSIC3_APP_PORT",
        "MUSIC3_BACKEND_PORT",
        "MLX_SERVE_BIN",
        "MUSIC3_CACHE_DIR",
        "MUSIC3_OUTPUT_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    config = load_config()
    assert config.app_host == "127.0.0.1"
    assert config.app_port == 7860
    assert config.backend_port == 11235
    assert config.output_dir.name == "generations"


def test_config_expands_paths_and_tracks_explicit_ports(monkeypatch, tmp_path):
    monkeypatch.setenv("MUSIC3_APP_PORT", "7999")
    monkeypatch.setenv("MUSIC3_BACKEND_PORT", "11999")
    monkeypatch.setenv("MUSIC3_OUTPUT_DIR", str(tmp_path / "out"))
    config = load_config()
    assert config.app_port_explicit is True
    assert config.backend_port_explicit is True
    assert config.output_dir == (tmp_path / "out").resolve()


@pytest.mark.parametrize("value", ["http://0.0.0.0:1", "http://192.168.1.2:9", "file:///tmp/x"])
def test_non_loopback_backend_urls_are_rejected(value):
    with pytest.raises(ConfigError):
        validate_loopback_url(value)


def test_invalid_port_is_rejected(monkeypatch):
    monkeypatch.setenv("MUSIC3_APP_PORT", "80")
    with pytest.raises(ConfigError):
        load_config()

