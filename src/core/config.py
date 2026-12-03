from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _float_env(name: str, default: float) -> float:
    """A number from .env; empty (as .env.example ships it) means the default."""
    value = (os.getenv(name) or "").strip()
    return float(value) if value else default


def _mic_device() -> str | int | None:
    """MIC_DEVICE from .env: a number is a device index, anything else a name substring."""
    value = (os.getenv("MIC_DEVICE") or "").strip()
    return int(value) if value.isdigit() else (value or None)


@dataclass(slots=True)
class AppConfig:
    # Audio
    sample_rate: int = 16_000
    channels: int = 1
    frame_ms: int = 30
    # Pause allowed mid-question before the turn ends; 500 ms cut people off between words.
    silence_hangover_ms: int = 800
    # Calibration knob: laptop mic arrays speak at ~0.006–0.03 RMS, room noise ~0.001.
    vad_energy_threshold: float = _float_env("VAD_THRESHOLD", 0.008)
    min_speech_ms: int = 250
    max_speech_ms: int = 30_000  # Sarvam's REST STT limit: a turn is closed and sent at 30 s
    # Name substring or index from `python -m sounddevice`; empty = Windows default input.
    mic_device: str | int | None = _mic_device()
    # Off by default: Saaras copes with room noise, and suppression costs CPU and some speech.
    # When on, it runs once per question, not per frame.
    enable_noise_suppression: bool = os.getenv("NOISE_SUPPRESSION", "").strip() == "1"

    # API key (Sarvam powers STT, LLM, embeddings and TTS)
    sarvam_api_key: str | None = (os.getenv("SARVAM_API_KEY") or "").strip() or None

    # STT
    stt_model: str = "saaras:v4"

    # LLM
    llm_model: str = "sarvam-105b-conversations"
    system_instruction: str = (
        "You are a helpful voice assistant. Keep responses concise "
        "(2-3 sentences max) since they will be spoken aloud. "
        "Be conversational and friendly."
    )
    max_response_chars: int = 500
    max_conversation_history: int = 20

    # RAG
    knowledge_dir: str = str(PROJECT_ROOT / "knowledge")
    chroma_persist_dir: str = str(PROJECT_ROOT / "chroma_db")
    embedding_model: str = "embeddinggemma-2"
    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 50
    rag_top_k: int = 3

    # TTS
    tts_model: str = "bulbul:v4-flash"
    tts_speaker: str | None = os.getenv("SARVAM_TTS_SPEAKER")  # None = model default voice

    # Server (localhost only; put a reverse proxy with auth in front to expose it)
    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def frame_size(self) -> int:
        return int(self.sample_rate * (self.frame_ms / 1000))


config = AppConfig()
