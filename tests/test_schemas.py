import pytest
from pydantic import ValidationError

from app.schemas import GenerationRequest


def test_generation_request_preserves_lyrics_lines_and_normalizes_crlf():
    request = GenerationRequest(
        prompt="warm acoustic pop",
        lyrics="[Verse]\r\nFirst line\r\nSecond line",
        duration_seconds=60,
        seed=7,
        steps=30,
    )
    assert request.lyrics == "[Verse]\nFirst line\nSecond line"


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt", "   "),
        ("lyrics", ""),
        ("duration_seconds", 0),
        ("duration_seconds", 361),
        ("steps", 3),
        ("steps", 101),
        ("seed", -1),
    ],
)
def test_generation_request_rejects_unsupported_ranges(field, value):
    payload = {"prompt": "jazz", "lyrics": "[Verse]\nhello"}
    payload[field] = value
    with pytest.raises(ValidationError):
        GenerationRequest(**payload)

