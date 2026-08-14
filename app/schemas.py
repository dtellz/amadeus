from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=30_000)
    lyrics: str = Field(min_length=1, max_length=100_000)
    duration_seconds: int = Field(default=30, ge=1, le=360)
    seed: int = Field(default=42, ge=0, le=9_223_372_036_854_775_807)
    steps: int = Field(default=30, ge=4, le=100)

    @field_validator("prompt", "lyrics")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.replace("\r\n", "\n").replace("\r", "\n")
        if "\x00" in value:
            raise ValueError("NUL characters are not allowed")
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class ErrorResponse(BaseModel):
    detail: str

