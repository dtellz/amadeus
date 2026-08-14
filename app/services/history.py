from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.schemas import GenerationRequest


log = logging.getLogger(__name__)
SAFE_ID = re.compile(r"^[0-9a-f]{32}$")


class UnsafeGenerationId(ValueError):
    pass


def safe_generation_paths(root: Path, generation_id: str) -> tuple[Path, Path]:
    if not SAFE_ID.fullmatch(generation_id):
        raise UnsafeGenerationId("Invalid generation id")
    resolved_root = root.resolve()
    wav = (resolved_root / f"{generation_id}.wav").resolve()
    metadata = (resolved_root / f"{generation_id}.json").resolve()
    if wav.parent != resolved_root or metadata.parent != resolved_root:
        raise UnsafeGenerationId("Generation path escaped the output directory")
    return wav, metadata


def inspect_wav(data: bytes) -> dict[str, int | float]:
    import io

    with wave.open(io.BytesIO(data), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        return {
            "sample_rate": rate,
            "channels": wav.getnchannels(),
            "sample_width_bits": wav.getsampwidth() * 8,
            "duration_seconds": round(frames / rate, 3) if rate else 0.0,
        }


class HistoryStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in self.root.glob("*.json"):
            if not SAFE_ID.fullmatch(path.stem):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                wav, _ = safe_generation_paths(self.root, path.stem)
                if wav.is_file() and data.get("id") == path.stem:
                    items.append(data)
            except (OSError, json.JSONDecodeError, UnsafeGenerationId):
                log.warning("ignoring invalid generation metadata: %s", path)
        return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)

    def get(self, generation_id: str) -> dict[str, Any] | None:
        wav, metadata = safe_generation_paths(self.root, generation_id)
        if not wav.is_file() or not metadata.is_file():
            return None
        try:
            data = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if data.get("id") == generation_id else None

    def write(
        self,
        generation_id: str,
        wav_bytes: bytes,
        request: GenerationRequest,
        generation_time_seconds: float,
    ) -> dict[str, Any]:
        wav_path, metadata_path = safe_generation_paths(self.root, generation_id)
        audio = inspect_wav(wav_bytes)
        metadata: dict[str, Any] = {
            "id": generation_id,
            "created_at": datetime.now(UTC).isoformat(),
            "prompt": request.prompt,
            "lyrics": request.lyrics,
            "seed": request.seed,
            "requested_duration_seconds": request.duration_seconds,
            "steps": request.steps,
            "generation_time_seconds": round(generation_time_seconds, 3),
            **audio,
            "audio_url": f"/api/generations/{generation_id}/audio",
            "download_url": f"/api/generations/{generation_id}/audio?download=1",
        }
        wav_tmp: str | None = None
        json_tmp: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.root, prefix=f".{generation_id}-", suffix=".wav.tmp", delete=False
            ) as handle:
                wav_tmp = handle.name
                handle.write(wav_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.root,
                prefix=f".{generation_id}-",
                suffix=".json.tmp",
                delete=False,
            ) as handle:
                json_tmp = handle.name
                json.dump(metadata, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(wav_tmp, wav_path)
            wav_tmp = None
            os.replace(json_tmp, metadata_path)
            json_tmp = None
        except OSError:
            log.exception("failed to persist generation %s", generation_id)
            raise
        finally:
            for temporary in (wav_tmp, json_tmp):
                if temporary:
                    Path(temporary).unlink(missing_ok=True)
        return metadata

    def delete(self, generation_id: str) -> bool:
        wav, metadata = safe_generation_paths(self.root, generation_id)
        existed = wav.exists() or metadata.exists()
        wav.unlink(missing_ok=True)
        metadata.unlink(missing_ok=True)
        return existed

    def audio_path(self, generation_id: str) -> Path | None:
        wav, _ = safe_generation_paths(self.root, generation_id)
        return wav if wav.is_file() else None

