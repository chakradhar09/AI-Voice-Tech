from pathlib import Path
import queue
import sys
import time

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16_000
CHANNELS = 1
DURATION_SECONDS = 3
OUTPUT_DIR = Path("recordings")
OUTPUT_FILE = OUTPUT_DIR / "mic_test.wav"


def main() -> int:
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"Audio status: {status}", file=sys.stderr)
        audio_queue.put(indata.copy())

    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Recording will start immediately.")
    print(f"Speak for {DURATION_SECONDS} seconds into your microphone.")

    collected_chunks: list[np.ndarray] = []
    started_at = time.time()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        callback=callback,
        blocksize=int(SAMPLE_RATE * 0.03),
    ):
        while time.time() - started_at < DURATION_SECONDS:
            try:
                chunk = audio_queue.get(timeout=0.5)
                collected_chunks.append(chunk)
            except queue.Empty:
                pass

    if not collected_chunks:
        print("No audio was captured. Check your microphone permissions and device selection.")
        return 1

    audio = np.concatenate(collected_chunks, axis=0)
    sf.write(OUTPUT_FILE, audio, SAMPLE_RATE)

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio))))

    print(f"Saved test recording to: {OUTPUT_FILE}")
    print(f"Captured samples: {audio.shape[0]}")
    print(f"Peak amplitude: {peak:.4f}")
    print(f"RMS amplitude: {rms:.4f}")

    if peak < 0.01:
        print("Audio is very quiet. Increase mic gain or use a different device.")
        return 1

    print("Mic sanity check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
