from dataclasses import dataclass


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    language: str | None = None
    duration_seconds: float | None = None
