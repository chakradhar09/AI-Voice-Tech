from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class AppConfig:
    # Audio
    sample_rate: int = 16_000
    channels: int = 1
    frame_ms: int = 30
    silence_hangover_ms: int = 500
    vad_energy_threshold: float = 0.015
    min_speech_ms: int = 250
    mic_device: str | int | None = None
    enable_noise_suppression: bool = True

    # API keys
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    elevenlabs_api_key: str | None = os.getenv("ELEVENLABS_API_KEY")
    elevenlabs_voice_id: str = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")

    # LLM
    gemini_model: str = "gemini-2.0-flash"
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
    embedding_model: str = "models/gemini-embedding-001"
    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 50
    rag_top_k: int = 3

    # TTS
    tts_model_id: str = "eleven_flash_v2_5"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def frame_size(self) -> int:
        return int(self.sample_rate * (self.frame_ms / 1000))


config = AppConfig()
