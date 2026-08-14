from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

from app.schemas import GenerationRequest


ProgressCallback = Callable[[str, int, int], Awaitable[None]]


class BackendError(RuntimeError):
    """A user-actionable inference backend error."""


class BackendCrashedError(BackendError):
    """The owned runtime process exited unexpectedly."""


class InferenceBackend(Protocol):
    async def inspect(self) -> dict[str, object]: ...

    async def start(self) -> None: ...

    async def load_model(self, model_path: Path) -> dict[str, object]: ...

    async def unload_model(self) -> None: ...

    async def generate_wav(
        self, request: GenerationRequest, progress: ProgressCallback
    ) -> bytes: ...

    async def stop(self) -> None: ...

    def process_rss(self) -> int | None: ...

