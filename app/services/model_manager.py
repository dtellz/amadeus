from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import platform
import struct
from pathlib import Path
from typing import Any

import psutil
from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tqdm.auto import tqdm

from app.config import AppConfig, MODEL_REPO_ID, MODEL_TYPE
from app.inference.base import BackendError
from app.inference.mlx_serve import MlxServeBackend


log = logging.getLogger(__name__)
WEIGHT_FILES = (
    "language_model.safetensors",
    "rvq_depth_decoder.safetensors",
    "transformer.safetensors",
    "condition_encoder.safetensors",
    "vocoder.safetensors",
)
REQUIRED_FILES = ("config.json", "tokenizer/tokenizer.json", *WEIGHT_FILES)
ALLOW_PATTERNS = (
    "README.md",
    "LICENSE",
    "config.json",
    "*.safetensors",
    "tokenizer/*",
    "music_tokenizer/*",
)
GENERATION_BUFFER_BYTES = 6 * 1024 * 1024 * 1024


class ModelOperationError(RuntimeError):
    pass


def _validate_safetensors(path: Path) -> None:
    size = path.stat().st_size
    if size < 16:
        raise ModelOperationError(f"{path.name} is truncated")
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len < 2 or header_len > min(size - 8, 100_000_000):
            raise ModelOperationError(f"{path.name} has an invalid safetensors header")
        try:
            header = json.loads(handle.read(header_len))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelOperationError(f"{path.name} has corrupt safetensors metadata") from exc
    if not isinstance(header, dict) or not header:
        raise ModelOperationError(f"{path.name} contains no tensors")


def validate_snapshot(path: Path) -> int:
    path = path.resolve()
    for name in REQUIRED_FILES:
        candidate = path / name
        if not candidate.is_file():
            raise ModelOperationError(f"Model download is incomplete: missing {name}")
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelOperationError("Model config.json is corrupt") from exc
    if config.get("model_type") != MODEL_TYPE:
        raise ModelOperationError("Cached checkpoint is not a MiniMax Music3 mlx-serve pack")
    for name in WEIGHT_FILES:
        _validate_safetensors(path / name)
    return sum((path / name).stat().st_size for name in REQUIRED_FILES)


class ModelManager:
    def __init__(self, config: AppConfig, backend: MlxServeBackend) -> None:
        self.config = config
        self.backend = backend
        self.state = "not_downloaded"
        self.message = "Model has not been downloaded"
        self.error: str | None = None
        self.warning: str | None = None
        self.progress = 0.0
        self.progress_bytes = 0
        self.total_bytes = 0
        self.model_path: Path | None = None
        self.disk_bytes = 0
        self.runtime_info: dict[str, Any] = {}
        self.backend_model: dict[str, Any] = {}
        self.peak_backend_rss = 0
        self._operation_task: asyncio.Task[None] | None = None
        self._operation_lock = asyncio.Lock()

    async def initialize(self) -> None:
        self.runtime_info = await self.backend.inspect()
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            self.error = "MiniMax Music3 MLX requires an Apple Silicon Mac"
        await asyncio.to_thread(self._discover_local_snapshot)

    def _discover_local_snapshot(self) -> None:
        candidates: list[Path] = []
        try:
            value = snapshot_download(
                repo_id=MODEL_REPO_ID,
                cache_dir=str(self.config.cache_dir) if self.config.cache_dir else None,
                allow_patterns=list(ALLOW_PATTERNS),
                local_files_only=True,
            )
            candidates.append(Path(value))
        except LocalEntryNotFoundError:
            # Downloads pinned to a commit do not necessarily create the
            # mutable refs/main file that snapshot_download uses for offline
            # lookup. Scan only this fixed repository's snapshot directory and
            # accept a candidate only after full checkpoint validation.
            pass
        cache_root = self.config.cache_dir or Path(constants.HF_HUB_CACHE)
        repo_cache = (
            Path(cache_root)
            / f"models--{MODEL_REPO_ID.replace('/', '--')}"
            / "snapshots"
        )
        if repo_cache.is_dir():
            candidates.extend(
                sorted(
                    (path for path in repo_cache.iterdir() if path.is_dir()),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
            )
        seen: set[Path] = set()
        for path in candidates:
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            try:
                size = validate_snapshot(path)
            except (ModelOperationError, OSError):
                continue
            self.model_path = path
            self.disk_bytes = size
            if self.state == "not_downloaded":
                self.state = "downloaded"
                self.message = "Downloaded — ready to load"
            return

    async def schedule_download(self) -> None:
        async with self._operation_lock:
            if self._operation_task and not self._operation_task.done():
                raise ModelOperationError("Another model operation is already running")
            if self.state in {"ready", "generating", "loading"}:
                raise ModelOperationError("Unload the model before downloading it again")
            self.state = "downloading"
            self.message = "Preparing model download"
            self.error = None
            self.warning = None
            self.progress = 0.0
            self._operation_task = asyncio.create_task(self._download_worker())

    async def _download_worker(self) -> None:
        try:
            path, size = await asyncio.to_thread(self._download_sync)
            self.model_path = path
            self.disk_bytes = size
            self.progress = 1.0
            self.state = "downloaded"
            self.message = "Downloaded — ready to load"
        except Exception as exc:
            log.exception("model download failed")
            self.state = "error"
            self.error = f"Model download failed: {exc}"
            self.message = "Download failed"

    def _download_sync(self) -> tuple[Path, int]:
        api = HfApi()
        info = api.repo_info(MODEL_REPO_ID, files_metadata=True)
        selected = [
            sibling
            for sibling in info.siblings
            if any(fnmatch.fnmatch(sibling.rfilename, pattern) for pattern in ALLOW_PATTERNS)
        ]
        if not selected:
            raise ModelOperationError("Hugging Face returned no checkpoint files")
        total = sum(int(sibling.size or 0) for sibling in selected)
        self.total_bytes = total
        completed = 0
        root: Path | None = None

        for sibling in selected:
            filename = sibling.rfilename
            file_size = int(sibling.size or 0)
            self.message = f"Downloading {filename}"
            manager = self

            class DownloadProgress(tqdm):
                def __init__(self, *args, **kwargs):
                    self._transfer_n = 0
                    super().__init__(*args, **kwargs)

                def _report(self) -> None:
                    current = max(int(self.n), self._transfer_n)
                    manager.progress_bytes = completed + min(current, file_size)
                    manager.progress = (
                        manager.progress_bytes / total if total else 0.0
                    )

                def update(self, n: int | float = 1) -> bool | None:
                    result = super().update(n)
                    self._report()
                    return result

                # Xet reports transferred and reconstructed bytes separately.
                # Reconstruction can remain at zero for a multi-GB file while
                # network transfer is healthy, so route transfer updates into
                # the application status without double-counting the two bars.
                def update_transfer(self, n: int | float = 1) -> None:
                    self._transfer_n += int(n)
                    self._report()

                def set_transfer_postfix_str(self, *args, **kwargs) -> None:
                    return None

            local = hf_hub_download(
                repo_id=MODEL_REPO_ID,
                filename=filename,
                revision=info.sha,
                cache_dir=str(self.config.cache_dir) if self.config.cache_dir else None,
                tqdm_class=DownloadProgress,
            )
            # Keep the snapshot symlink path intact while locating its root.
            # resolve() here follows the file into `blobs/`, which discards the
            # revision directory even though the cached file is perfectly valid.
            local_path = Path(local)
            parts = local_path.parts
            try:
                snapshot_index = parts.index("snapshots")
            except ValueError as exc:
                raise ModelOperationError("Unexpected Hugging Face cache layout") from exc
            root = Path(*parts[: snapshot_index + 2])
            completed += file_size
            self.progress_bytes = completed
            self.progress = completed / total if total else 1.0

        if root is None:
            raise ModelOperationError("Model snapshot path was not created")
        return root.resolve(), validate_snapshot(root)

    async def schedule_load(self) -> None:
        async with self._operation_lock:
            if self._operation_task and not self._operation_task.done():
                raise ModelOperationError("Another model operation is already running")
            if self.model_path is None:
                self._discover_local_snapshot()
            if self.model_path is None:
                raise ModelOperationError("Download the model before loading it")
            if self.state == "ready":
                return
            if self.state == "generating":
                raise ModelOperationError("Cannot load while generation is active")
            self.state = "loading"
            self.message = "Checking available unified memory"
            self.error = None
            self.warning = None
            self._operation_task = asyncio.create_task(self._load_worker())

    async def _load_worker(self) -> None:
        try:
            if platform.system() != "Darwin" or platform.machine() != "arm64":
                raise ModelOperationError("Apple Silicon and macOS are required")
            assert self.model_path is not None
            self.disk_bytes = await asyncio.to_thread(validate_snapshot, self.model_path)
            available = psutil.virtual_memory().available
            estimated_peak = self.disk_bytes + GENERATION_BUFFER_BYTES
            if available < estimated_peak:
                raise ModelOperationError(
                    "Available memory is below mlx-serve's checkpoint-plus-6-GiB "
                    f"Music3 peak estimate ({_format_bytes(available)} available; "
                    f"about {_format_bytes(estimated_peak)} estimated). Close memory-heavy apps and retry."
                )
            self.message = "Starting the local MLX runtime"
            await self.backend.start()
            self.message = "Loading all Music3 components"
            self.backend_model = await self.backend.load_model(self.model_path)
            self.state = "ready"
            self.message = "Ready"
        except Exception as exc:
            log.exception("model load failed")
            self.state = "error"
            self.error = f"Model load failed: {exc}"
            self.message = "Load failed"

    async def unload(self) -> None:
        async with self._operation_lock:
            if self.state == "generating":
                raise ModelOperationError("Cannot unload while generation is active")
            if self._operation_task and not self._operation_task.done():
                raise ModelOperationError("Another model operation is already running")
            try:
                await self.backend.unload_model()
            except BackendError:
                log.exception("model unload failed")
                raise
            finally:
                self.backend_model = {}
            self.state = "downloaded" if self.model_path else "not_downloaded"
            self.message = "Downloaded — ready to load" if self.model_path else "Not downloaded"
            self.error = None

    def begin_generation(self) -> None:
        if self.state != "ready":
            raise ModelOperationError("The model is not ready")
        self.state = "generating"
        self.message = "Generating"
        self.error = None

    def end_generation(self, error: str | None = None) -> None:
        if error:
            self.state = "error"
            self.error = error
            self.message = "Generation failed"
        else:
            self.state = "ready"
            self.message = "Ready"

    def sample_memory(self) -> None:
        rss = self.backend.process_rss()
        if rss is not None:
            self.peak_backend_rss = max(self.peak_backend_rss, rss)

    def status(self) -> dict[str, Any]:
        memory = psutil.virtual_memory()
        rss = self.backend.process_rss()
        if rss is not None:
            self.peak_backend_rss = max(self.peak_backend_rss, rss)
        return {
            "state": self.state,
            "message": self.message,
            "error": self.error,
            "warning": self.warning,
            "progress": self.progress,
            "progress_bytes": self.progress_bytes,
            "total_bytes": self.total_bytes,
            "model_name": MODEL_REPO_ID,
            "model_path": str(self.model_path) if self.model_path else None,
            "disk_bytes": self.disk_bytes,
            "estimated_peak_bytes": self.disk_bytes + GENERATION_BUFFER_BYTES
            if self.disk_bytes
            else None,
            "system_memory_total": memory.total,
            "system_memory_available": memory.available,
            "backend_rss": rss,
            "backend_peak_rss": self.peak_backend_rss or None,
            "backend_url": self.backend.base_url,
            "backend_owned": self.backend.process is not None,
            "runtime": self.runtime_info,
            "backend_model": self.backend_model,
            "component_unload_supported": False,
        }


def _format_bytes(value: int) -> str:
    return f"{value / (1024**3):.1f} GiB"
