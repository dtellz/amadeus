from __future__ import annotations

import asyncio
import json
import logging
import platform
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import __version__
from app.config import AppConfig, PROJECT_ROOT, load_config
from app.inference.base import BackendError
from app.inference.mlx_serve import MlxServeBackend
from app.schemas import GenerationRequest
from app.services.generation import GenerationBusyError, GenerationService
from app.services.history import HistoryStore, UnsafeGenerationId
from app.services.model_manager import ModelManager, ModelOperationError


log = logging.getLogger(__name__)
templates = Jinja2Templates(directory=str(PROJECT_ROOT / "app" / "templates"))


def _services(request: Request) -> tuple[ModelManager, GenerationService, HistoryStore]:
    return (
        request.app.state.model_manager,
        request.app.state.generations,
        request.app.state.history,
    )


async def _memory_sampler(manager: ModelManager) -> None:
    while True:
        manager.sample_memory()
        await asyncio.sleep(1)


def create_app(config: AppConfig | None = None) -> FastAPI:
    config = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config.output_dir.mkdir(parents=True, exist_ok=True)
        history = HistoryStore(config.output_dir)
        backend = MlxServeBackend(config)
        manager = ModelManager(config, backend)
        generations = GenerationService(backend, manager, history)
        app.state.config = config
        app.state.history = history
        app.state.backend = backend
        app.state.model_manager = manager
        app.state.generations = generations
        await manager.initialize()
        runtime = manager.runtime_info
        log.info("Music3 Local version=%s", __version__)
        log.info(
            "Python=%s macOS=%s architecture=%s",
            platform.python_version(),
            platform.mac_ver()[0],
            platform.machine(),
        )
        log.info(
            "backend=mlx-serve binary=%s version=%s MLX=%s",
            runtime.get("binary"),
            runtime.get("version"),
            runtime.get("mlx_version"),
        )
        log.info("model=%s", manager.model_path or "not downloaded")
        log.info("outputs=%s", config.output_dir)
        log.info("listening=http://127.0.0.1:%d", config.app_port)
        sampler = asyncio.create_task(_memory_sampler(manager))
        try:
            yield
        finally:
            sampler.cancel()
            with suppress(asyncio.CancelledError):
                await sampler
            await backend.stop()

    app = FastAPI(
        title="MiniMax Music3 Local",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "app" / "static"), name="static")

    @app.exception_handler(ModelOperationError)
    async def model_operation_error(_: Request, exc: ModelOperationError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(BackendError)
    async def backend_error(_: Request, exc: BackendError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"app_version": __version__},
        )

    @app.get("/api/status")
    async def api_status(request: Request) -> dict[str, Any]:
        manager, generations, _ = _services(request)
        process = psutil.Process()
        return {
            "app": {
                "version": __version__,
                "python": platform.python_version(),
                "macos": platform.mac_ver()[0],
                "architecture": platform.machine(),
                "url": f"http://127.0.0.1:{config.app_port}",
                "output_path": str(config.output_dir),
                "process_rss": process.memory_info().rss,
            },
            "model": manager.status(),
            "active_generation_id": generations.active_id,
        }

    @app.post("/api/model/download", status_code=status.HTTP_202_ACCEPTED)
    async def download_model(request: Request) -> dict[str, str]:
        manager, _, _ = _services(request)
        await manager.schedule_download()
        return {"status": "downloading"}

    @app.post("/api/model/load", status_code=status.HTTP_202_ACCEPTED)
    async def load_model(request: Request) -> dict[str, str]:
        manager, _, _ = _services(request)
        await manager.schedule_load()
        return {"status": "loading"}

    @app.post("/api/model/unload")
    async def unload_model(request: Request) -> dict[str, str]:
        manager, _, _ = _services(request)
        await manager.unload()
        return {"status": manager.state}

    @app.post("/api/generations", status_code=status.HTTP_202_ACCEPTED)
    async def create_generation(
        payload: GenerationRequest, request: Request
    ) -> dict[str, Any]:
        _, generations, _ = _services(request)
        try:
            job = await generations.submit(payload)
        except GenerationBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return job.snapshot()

    @app.get("/api/generations")
    async def list_generations(request: Request) -> list[dict[str, Any]]:
        _, _, history = _services(request)
        return await asyncio.to_thread(history.list)

    @app.get("/api/generations/{generation_id}")
    async def get_generation(generation_id: str, request: Request) -> dict[str, Any]:
        _, generations, history = _services(request)
        job = generations.get(generation_id)
        if job is not None:
            return job.snapshot()
        try:
            item = await asyncio.to_thread(history.get, generation_id)
        except UnsafeGenerationId as exc:
            raise HTTPException(status_code=404, detail="Generation not found") from exc
        if item is None:
            raise HTTPException(status_code=404, detail="Generation not found")
        return {"id": generation_id, "state": "completed", "result": item}

    @app.get("/api/generations/{generation_id}/events")
    async def generation_events(generation_id: str, request: Request) -> StreamingResponse:
        _, generations, _ = _services(request)
        if generations.get(generation_id) is None:
            raise HTTPException(status_code=404, detail="Generation not found")

        async def stream():
            async for event in generations.events(generation_id):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/generations/{generation_id}/audio")
    async def generation_audio(
        generation_id: str, request: Request, download: bool = False
    ) -> FileResponse:
        _, _, history = _services(request)
        try:
            path = history.audio_path(generation_id)
        except UnsafeGenerationId as exc:
            raise HTTPException(status_code=404, detail="Audio not found") from exc
        if path is None:
            raise HTTPException(status_code=404, detail="Audio not found")
        disposition = "attachment" if download else "inline"
        return FileResponse(
            path,
            media_type="audio/wav",
            filename=f"music3-{generation_id}.wav",
            content_disposition_type=disposition,
        )

    @app.delete("/api/generations/{generation_id}")
    async def delete_generation(generation_id: str, request: Request) -> dict[str, bool]:
        _, generations, history = _services(request)
        if generations.active_id == generation_id:
            raise HTTPException(status_code=409, detail="Cannot delete an active generation")
        try:
            deleted = await asyncio.to_thread(history.delete, generation_id)
        except UnsafeGenerationId as exc:
            raise HTTPException(status_code=404, detail="Generation not found") from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Generation not found")
        return {"deleted": True}

    return app

