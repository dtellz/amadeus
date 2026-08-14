from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO_ID = "ddalcu/MiniMax-Music3-MLX-Serve-8bit"
MODEL_TYPE = "minimax_music3"
MIN_MLX_SERVE_VERSION = (26, 8, 6)
DEFAULT_APP_PORT = 7860
DEFAULT_BACKEND_PORT = 11235


class ConfigError(ValueError):
    pass


def _port(name: str, default: int) -> tuple[int, bool]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default, False
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if not 1024 <= value <= 65535:
        raise ConfigError(f"{name} must be between 1024 and 65535")
    return value, True


def _path(name: str, default: Path | None = None) -> Path | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return Path(raw).expanduser().resolve()


def validate_loopback_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ConfigError("Backend URL must use HTTP(S) on a loopback host")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ConfigError("Backend URL must not contain credentials, query, or fragment")
    return value.rstrip("/")


@dataclass(slots=True)
class AppConfig:
    app_host: str
    app_port: int
    app_port_explicit: bool
    backend_port: int
    backend_port_explicit: bool
    mlx_serve_bin: Path | None
    cache_dir: Path | None
    output_dir: Path
    registry_dir: Path
    log_level: str

    @property
    def backend_url(self) -> str:
        return validate_loopback_url(f"http://127.0.0.1:{self.backend_port}")


def load_config() -> AppConfig:
    app_port, app_explicit = _port("MUSIC3_APP_PORT", DEFAULT_APP_PORT)
    backend_port, backend_explicit = _port(
        "MUSIC3_BACKEND_PORT", DEFAULT_BACKEND_PORT
    )
    output_dir = _path(
        "MUSIC3_OUTPUT_DIR", PROJECT_ROOT / "data" / "generations"
    )
    assert output_dir is not None
    log_level = os.getenv("MUSIC3_LOG_LEVEL", "INFO").upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError("MUSIC3_LOG_LEVEL is not a valid Python log level")
    return AppConfig(
        app_host="127.0.0.1",
        app_port=app_port,
        app_port_explicit=app_explicit,
        backend_port=backend_port,
        backend_port_explicit=backend_explicit,
        mlx_serve_bin=_path("MLX_SERVE_BIN"),
        cache_dir=_path("MUSIC3_CACHE_DIR"),
        output_dir=output_dir,
        registry_dir=PROJECT_ROOT / "data" / "runtime-model-registry",
        log_level=log_level,
    )

