from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import socket
from pathlib import Path

import httpx
import psutil

from app.config import AppConfig, MIN_MLX_SERVE_VERSION
from app.inference.base import BackendCrashedError, BackendError, ProgressCallback
from app.schemas import GenerationRequest


log = logging.getLogger(__name__)
_VERSION_RE = re.compile(r"^mlx-serve\s+(\d+)\.(\d+)\.(\d+)", re.MULTILINE)


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def discover_mlx_serve(configured: Path | None) -> Path | None:
    if configured is not None:
        return configured if _is_executable(configured) else None
    which = shutil.which("mlx-serve")
    candidates = [
        Path(which) if which else None,
        Path(__file__).resolve().parents[2]
        / ".runtime/mlx-serve-macos-arm64/mlx-serve",
        Path("/Applications/MLX Core.app/Contents/MacOS/mlx-serve"),
        Path.home() / "Applications/MLX Core.app/Contents/MacOS/mlx-serve",
        Path("/opt/homebrew/bin/mlx-serve"),
    ]
    return next((p for p in candidates if p is not None and _is_executable(p)), None)


def parse_version_report(report: str) -> tuple[tuple[int, int, int] | None, str | None]:
    match = _VERSION_RE.search(report)
    version = tuple(map(int, match.groups())) if match else None
    mlx_line = next(
        (line.removeprefix("mlx ").strip() for line in report.splitlines() if line.startswith("mlx ")),
        None,
    )
    return version, mlx_line


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


class MlxServeBackend:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.binary = discover_mlx_serve(config.mlx_serve_bin)
        self.port = config.backend_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.process: asyncio.subprocess.Process | None = None
        self.model_id: str | None = None
        self._log_task: asyncio.Task[None] | None = None
        self._tail: list[str] = []
        self._report: str | None = None
        self._version: tuple[int, int, int] | None = None
        self._mlx_version: str | None = None

    async def inspect(self) -> dict[str, object]:
        if self.binary is None:
            return {
                "available": False,
                "binary": str(self.config.mlx_serve_bin) if self.config.mlx_serve_bin else None,
                "error": "mlx-serve v26.8.6+ was not found",
            }
        try:
            proc = await asyncio.create_subprocess_exec(
                str(self.binary),
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
        except (OSError, asyncio.TimeoutError) as exc:
            return {"available": False, "binary": str(self.binary), "error": str(exc)}
        report = out.decode(errors="replace").strip()
        self._report = report
        self._version, self._mlx_version = parse_version_report(report)
        compatible = (
            proc.returncode == 0
            and self._version is not None
            and self._version >= MIN_MLX_SERVE_VERSION
        )
        return {
            "available": compatible,
            "binary": str(self.binary),
            "version": ".".join(map(str, self._version)) if self._version else None,
            "mlx_version": self._mlx_version,
            "error": None
            if compatible
            else "MiniMax Music3 requires mlx-serve v26.8.6 or newer",
        }

    def _select_port(self) -> None:
        if _port_available(self.port):
            return
        if self.config.backend_port_explicit:
            raise BackendError(f"Configured backend port {self.port} is already in use")
        for candidate in range(self.port + 1, self.port + 21):
            if _port_available(candidate):
                self.port = candidate
                self.base_url = f"http://127.0.0.1:{candidate}"
                return
        raise BackendError("No free loopback backend port was found")

    async def start(self) -> None:
        if self.process is not None and self.process.returncode is None:
            return
        info = await self.inspect()
        if not info.get("available"):
            raise BackendError(str(info.get("error") or "mlx-serve is unavailable"))
        assert self.binary is not None
        self._select_port()
        self.config.registry_dir.mkdir(parents=True, exist_ok=True)
        args = [
            str(self.binary),
            "--serve",
            "--model-dir",
            str(self.config.registry_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--log-file",
            "off",
        ]
        log.info("starting owned mlx-serve child on 127.0.0.1:%d", self.port)
        try:
            self.process = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=False,
            )
        except OSError as exc:
            raise BackendError(f"Could not start mlx-serve: {exc}") from exc
        self._log_task = asyncio.create_task(self._drain_logs())
        deadline = asyncio.get_running_loop().time() + 30
        async with httpx.AsyncClient(timeout=2) as client:
            while asyncio.get_running_loop().time() < deadline:
                self._assert_running()
                try:
                    response = await client.get(f"{self.base_url}/health")
                    if response.is_success:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)
        await self.stop()
        raise BackendError("mlx-serve did not become healthy within 30 seconds")

    async def _drain_logs(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        while line := await process.stdout.readline():
            text = line.decode(errors="replace").rstrip()
            self._tail.append(text)
            del self._tail[:-30]
            log.info("mlx-serve: %s", text)

    def _assert_running(self) -> None:
        if self.process is None or self.process.returncode is not None:
            detail = self._tail[-1] if self._tail else "no runtime log output"
            raise BackendCrashedError(f"mlx-serve is not running ({detail})")

    async def load_model(self, model_path: Path) -> dict[str, object]:
        await self.start()
        self._assert_running()
        timeout = httpx.Timeout(connect=10, read=1800, write=30, pool=10)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                response = await client.post(
                    f"{self.base_url}/v1/load-model",
                    json={"model": str(model_path)},
                )
            except httpx.HTTPError as exc:
                self._assert_running()
                raise BackendError(f"Model load request failed: {exc}") from exc
        if not response.is_success:
            raise BackendError(self._response_error(response, "Model load failed"))
        data = response.json()
        model = data.get("model", {})
        self.model_id = str(model.get("id") or model_path.name)
        return model

    async def unload_model(self) -> None:
        if self.process is None or self.process.returncode is not None or not self.model_id:
            self.model_id = None
            return
        model_id = self.model_id
        async with httpx.AsyncClient(timeout=300) as client:
            try:
                response = await client.post(
                    f"{self.base_url}/v1/unload-model", json={"model": model_id}
                )
            except httpx.HTTPError as exc:
                self._assert_running()
                raise BackendError(f"Model unload request failed: {exc}") from exc
        if not response.is_success:
            raise BackendError(self._response_error(response, "Model unload failed"))
        self.model_id = None

    async def generate_wav(
        self, request: GenerationRequest, progress: ProgressCallback
    ) -> bytes:
        self._assert_running()
        if not self.model_id:
            raise BackendError("The Music3 model is not loaded")
        payload = request.model_dump()
        payload.update({"model": self.model_id, "stream": True})
        timeout = httpx.Timeout(connect=10, read=None, write=60, pool=10)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/v1/audio/music-generations",
                    json=payload,
                ) as response:
                    if not response.is_success:
                        body = (await response.aread()).decode(errors="replace")
                        raise BackendError(self._error_from_body(body, response.status_code))
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            event = json.loads(line[5:].strip())
                        except json.JSONDecodeError as exc:
                            raise BackendError("mlx-serve returned malformed progress data") from exc
                        kind = event.get("type")
                        if kind == "progress":
                            await progress(
                                str(event.get("stage", "working")),
                                int(event.get("step", 0)),
                                int(event.get("total", 0)),
                            )
                        elif kind == "error":
                            raise BackendError(str(event.get("message", "Generation failed")))
                        elif kind == "complete":
                            if event.get("format") != "wav" or not event.get("data"):
                                raise BackendError("mlx-serve returned an invalid completion event")
                            try:
                                return base64.b64decode(event["data"], validate=True)
                            except (ValueError, TypeError) as exc:
                                raise BackendError("mlx-serve returned invalid WAV data") from exc
        except httpx.HTTPError as exc:
            self._assert_running()
            raise BackendError(f"Inference connection failed: {exc}") from exc
        raise BackendError("mlx-serve ended the stream without a WAV")

    @staticmethod
    def _error_from_body(body: str, status: int) -> str:
        try:
            parsed = json.loads(body)
            message = parsed.get("error", {}).get("message") or parsed.get("detail")
        except (json.JSONDecodeError, AttributeError):
            message = None
        return str(message or f"mlx-serve returned HTTP {status}")

    @classmethod
    def _response_error(cls, response: httpx.Response, fallback: str) -> str:
        message = cls._error_from_body(response.text, response.status_code)
        return message if message else fallback

    def process_rss(self) -> int | None:
        if self.process is None or self.process.returncode is not None:
            return None
        try:
            process = psutil.Process(self.process.pid)
            return process.memory_info().rss + sum(
                child.memory_info().rss for child in process.children(recursive=True)
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None

    async def stop(self) -> None:
        process = self.process
        self.process = None
        self.model_id = None
        if process is None or process.returncode is not None:
            return
        log.info("stopping owned mlx-serve child pid=%d", process.pid)
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=10)
        except asyncio.TimeoutError:
            log.warning("owned mlx-serve child did not terminate; killing pid=%d", process.pid)
            process.kill()
            await process.wait()
        if self._log_task is not None:
            await asyncio.gather(self._log_task, return_exceptions=True)
            self._log_task = None
