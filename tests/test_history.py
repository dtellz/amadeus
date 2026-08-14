import io
import json
import struct
import wave

import pytest

from app.schemas import GenerationRequest
from app.services.history import HistoryStore, UnsafeGenerationId, safe_generation_paths


def wav_bytes(seconds: float = 0.1, rate: int = 44100) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack("<hh", 200, -200) * int(seconds * rate))
    return output.getvalue()


def test_history_round_trip_writes_adjacent_metadata(tmp_path):
    store = HistoryStore(tmp_path)
    request = GenerationRequest(prompt="soft piano", lyrics="[Verse]\nhello", seed=9)
    generation_id = "a" * 32
    item = store.write(generation_id, wav_bytes(), request, 1.25)
    assert item["sample_rate"] == 44100
    assert item["channels"] == 2
    assert item["sample_width_bits"] == 16
    assert (tmp_path / f"{generation_id}.wav").is_file()
    persisted = json.loads((tmp_path / f"{generation_id}.json").read_text())
    assert persisted["lyrics"] == "[Verse]\nhello"
    assert store.list()[0]["seed"] == 9
    assert store.delete(generation_id) is True
    assert store.list() == []


@pytest.mark.parametrize("value", ["../escape", "a/b", "A" * 32, "abc", "a" * 33])
def test_safe_output_paths_reject_traversal_and_malformed_ids(tmp_path, value):
    with pytest.raises(UnsafeGenerationId):
        safe_generation_paths(tmp_path, value)

