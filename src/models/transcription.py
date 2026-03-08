from dataclasses import dataclass, field


@dataclass(slots=True)
class WordTimestamp:
    text: str
    start: float | None = None
    end: float | None = None


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    language: str | None = None
    duration_seconds: float | None = None
    words: list[WordTimestamp] = field(default_factory=list)
