from __future__ import annotations

import logging
import os
import socket

import uvicorn

from app.config import ConfigError, load_config


def _port_is_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _choose_port(host: str, requested: int, explicit: bool) -> int:
    if _port_is_available(host, requested):
        return requested
    if explicit:
        raise ConfigError(f"Configured app port {requested} is already in use")
    for port in range(requested + 1, requested + 21):
        if _port_is_available(host, port):
            return port
    raise ConfigError(f"No free loopback port found in {requested}-{requested + 20}")


def main() -> None:
    config = load_config()
    port = _choose_port(config.app_host, config.app_port, config.app_port_explicit)
    config.app_port = port
    os.environ["MUSIC3_APP_PORT"] = str(port)
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=config.app_host,
        port=port,
        log_level=config.log_level.lower(),
        access_log=True,
    )


if __name__ == "__main__":
    main()
