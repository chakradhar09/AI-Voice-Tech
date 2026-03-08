import argparse
import sys

# Ensure emoji/unicode prints safely on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(errors="replace")  # type: ignore[attr-defined]

from src.core.config import config
from src.core.pipeline import PipelineEvent, PipelineState, VoicePipeline


STATE_ICONS = {
    PipelineState.IDLE: "IDLE",
    PipelineState.LISTENING: "MIC",
    PipelineState.PROCESSING_AUDIO: "AUDIO",
    PipelineState.TRANSCRIBING: "STT",
    PipelineState.THINKING: "LLM",
    PipelineState.SPEAKING: "TTS",
    PipelineState.ERROR: "ERR",
}


def _on_event(event: PipelineEvent) -> None:
    icon = STATE_ICONS.get(event.state, "?")
    data = event.data

    if event.state == PipelineState.LISTENING:
        info = data.get("info")
        if info == "barge_in":
            print(f"\n[{icon}] [Barge-in detected -- stopped speaking]")
        else:
            print(f"\n[{icon}] Listening...")

    elif event.state == PipelineState.PROCESSING_AUDIO:
        print(f"[{icon}] Speech detected...")

    elif event.state == PipelineState.TRANSCRIBING:
        text = data.get("text")
        if text:
            print(f"[{icon}] You: {text}")

    elif event.state == PipelineState.THINKING:
        response = data.get("response")
        if response:
            print(f"[{icon}] AI: {response}")
        else:
            print(f"[{icon}] Thinking...")

    elif event.state == PipelineState.SPEAKING:
        print(f"[{icon}] Speaking...")


def run_cli() -> None:
    print("=" * 60)
    print("  Real-Time Conversational Voice AI Pipeline")
    print("=" * 60)
    print(f"Sample rate: {config.sample_rate} Hz | Frame: {config.frame_ms} ms")
    print(f"VAD threshold: {config.vad_energy_threshold} | Min speech: {config.min_speech_ms} ms")
    print(f"LLM: {config.gemini_model}")
    print(f"Noise suppression: {'ON' if config.enable_noise_suppression else 'OFF'}")
    print()

    if not config.elevenlabs_api_key:
        print("WARNING: ELEVENLABS_API_KEY not set -- STT/TTS disabled")
    if not config.gemini_api_key:
        print("WARNING: GEMINI_API_KEY not set -- LLM/RAG disabled")

    pipeline = VoicePipeline(config)
    pipeline.add_listener(_on_event)

    chunks = pipeline.load_knowledge()
    if chunks:
        print(f"RAG knowledge loaded: {chunks} chunks")
    else:
        print("No knowledge base documents found in knowledge/")

    print("\nPress Ctrl+C to stop.\n")
    pipeline.start()


def run_server() -> None:
    import uvicorn

    print("Starting web server...")
    print(f"Open http://localhost:{config.port} in your browser")
    uvicorn.run(
        "src.api.app:app",
        host=config.host,
        port=config.port,
        log_level="info",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice AI Pipeline")
    parser.add_argument(
        "mode",
        nargs="?",
        default="cli",
        choices=["cli", "server"],
        help="Run mode: 'cli' for terminal, 'server' for web UI (default: cli)",
    )
    args = parser.parse_args()

    if args.mode == "server":
        run_server()
    else:
        run_cli()


if __name__ == "__main__":
    main()
