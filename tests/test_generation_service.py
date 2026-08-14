import asyncio
import io
import struct
import wave

import pytest

from app.schemas import GenerationRequest
from app.services.generation import GenerationBusyError, GenerationService
from app.services.history import HistoryStore


def make_wav():
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(struct.pack("<hh", 1, -1) * 441)
    return out.getvalue()


class FakeManager:
    def __init__(self):
        self.state = "ready"
        self.error = None

    def begin_generation(self):
        assert self.state == "ready"
        self.state = "generating"

    def end_generation(self, error=None):
        self.state = "error" if error else "ready"
        self.error = error

    def sample_memory(self):
        pass


class BlockingBackend:
    def __init__(self):
        self.release = asyncio.Event()

    async def generate_wav(self, request, progress):
        await progress("prefill", 1, 1)
        await self.release.wait()
        await progress("frames", 25, 25)
        return make_wav()


class FailingBackend:
    async def generate_wav(self, request, progress):
        raise RuntimeError("synthetic backend failure")


async def wait_terminal(job):
    for _ in range(100):
        if job.state in {"completed", "failed"}:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("job did not finish")


@pytest.mark.asyncio
async def test_single_active_generation_and_successful_lifecycle(tmp_path):
    backend = BlockingBackend()
    manager = FakeManager()
    service = GenerationService(backend, manager, HistoryStore(tmp_path))
    request = GenerationRequest(prompt="jazz", lyrics="[Verse]\nhello", duration_seconds=1)
    first = await service.submit(request)
    await asyncio.sleep(0)
    with pytest.raises(GenerationBusyError):
        await service.submit(request)
    backend.release.set()
    await wait_terminal(first)
    assert first.state == "completed"
    assert first.result["sample_rate"] == 44100
    assert manager.state == "ready"


@pytest.mark.asyncio
async def test_backend_failure_reaches_job_and_model_state(tmp_path):
    manager = FakeManager()
    service = GenerationService(FailingBackend(), manager, HistoryStore(tmp_path))
    job = await service.submit(GenerationRequest(prompt="jazz", lyrics="hello"))
    await wait_terminal(job)
    assert job.state == "failed"
    assert "synthetic backend failure" in job.error
    assert manager.state == "error"

