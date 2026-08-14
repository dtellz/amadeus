from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.inference.base import BackendError
from app.inference.mlx_serve import MlxServeBackend
from app.schemas import GenerationRequest
from app.services.history import HistoryStore
from app.services.model_manager import ModelManager, ModelOperationError


log = logging.getLogger(__name__)
TERMINAL_STATES = {"completed", "failed"}
STAGE_LABELS = {
    "prefill": "Preparing autoregressive context",
    "frames": "Autoregressive music generation",
    "diffuse": "Flow-matching diffusion",
    "decode": "Audio decoding",
    "writing": "Writing WAV and metadata",
}


class GenerationBusyError(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    request: GenerationRequest
    state: str = "queued"
    stage: str = "queued"
    message: str = "Queued"
    step: int = 0
    total: int = 0
    elapsed_seconds: float = 0.0
    error: str | None = None
    result: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "state": self.state,
            "stage": self.stage,
            "message": self.message,
            "step": self.step,
            "total": self.total,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "error": self.error,
            "result": self.result,
            "request": self.request.model_dump(),
        }


class GenerationService:
    def __init__(
        self,
        backend: MlxServeBackend,
        model_manager: ModelManager,
        history: HistoryStore,
    ) -> None:
        self.backend = backend
        self.model_manager = model_manager
        self.history = history
        self.jobs: dict[str, Job] = {}
        self.active_id: str | None = None
        self._submit_lock = asyncio.Lock()

    async def submit(self, request: GenerationRequest) -> Job:
        async with self._submit_lock:
            if self.active_id is not None:
                active = self.jobs.get(self.active_id)
                if active and active.state not in TERMINAL_STATES:
                    raise GenerationBusyError("A generation is already running")
            if self.model_manager.state != "ready":
                raise ModelOperationError("Load the model before generating")
            job = Job(id=uuid.uuid4().hex, request=request)
            self.jobs[job.id] = job
            self.active_id = job.id
            asyncio.create_task(self._run(job))
            return job

    async def _emit(self, job: Job, event_type: str = "progress") -> None:
        event = {"type": event_type, **job.snapshot()}
        async with job.condition:
            job.events.append(event)
            job.condition.notify_all()

    async def _run(self, job: Job) -> None:
        started = time.monotonic()
        error_message: str | None = None
        try:
            self.model_manager.begin_generation()
            job.state = "running"
            job.message = "Starting local generation"
            await self._emit(job)

            async def on_progress(stage: str, step: int, total: int) -> None:
                job.stage = stage
                job.message = STAGE_LABELS.get(stage, stage.replace("_", " ").title())
                job.step = step
                job.total = total
                job.elapsed_seconds = time.monotonic() - started
                self.model_manager.sample_memory()
                await self._emit(job)

            wav = await self.backend.generate_wav(job.request, on_progress)
            job.stage = "writing"
            job.message = STAGE_LABELS["writing"]
            job.step = 0
            job.total = 1
            job.elapsed_seconds = time.monotonic() - started
            await self._emit(job)
            result = await asyncio.to_thread(
                self.history.write,
                job.id,
                wav,
                job.request,
                time.monotonic() - started,
            )
            del wav
            job.result = result
            job.state = "completed"
            job.stage = "completed"
            job.message = "Generation complete"
            job.step = 1
            job.total = 1
            job.elapsed_seconds = time.monotonic() - started
            await self._emit(job, "completed")
        except Exception as exc:
            error_message = str(exc) or type(exc).__name__
            log.exception("generation %s failed", job.id)
            job.state = "failed"
            job.stage = "error"
            job.message = "Generation failed"
            job.error = error_message
            job.elapsed_seconds = time.monotonic() - started
            await self._emit(job, "error")
        finally:
            self.model_manager.end_generation(error_message)
            async with self._submit_lock:
                if self.active_id == job.id:
                    self.active_id = None

    def get(self, generation_id: str) -> Job | None:
        return self.jobs.get(generation_id)

    async def events(self, generation_id: str):
        job = self.jobs.get(generation_id)
        if job is None:
            return
        index = 0
        while True:
            async with job.condition:
                await job.condition.wait_for(
                    lambda: index < len(job.events)
                    or (job.state in TERMINAL_STATES and index >= len(job.events))
                )
                pending = job.events[index:]
                index = len(job.events)
            for event in pending:
                yield event
            if job.state in TERMINAL_STATES and index >= len(job.events):
                return

