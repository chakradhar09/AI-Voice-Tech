# Voice AI Tech

A voice assistant for businesses in India. Customers ask questions out loud in their own language; it answers from your documents, by voice, in about two seconds.

It understands speech in 22 Indian languages and English, detects which one was spoken, and replies by voice in 11 of them.

![Demo: a Telugu question answered in Telugu, the timings, then the reply-language setting](docs/demo.gif)

*Recorded live from the running app: a Telugu question, the reply set large while the red ink line speaks, the timings, and the reply-language setting. [Watch the 4K version with sound](docs/demo.mp4).*

![The Talk screen: a Hindi question, the reply set large, and the red ink line that shows it is speaking](docs/letter-ui.jpg)

*The Talk screen. A Hindi question with the reply language fixed to English in Settings. The red line under the reply is the voice: it draws in red while the assistant speaks and in black while it hears you.*

## What it does

- **Speak any of 22 Indian languages or English.** The language is detected automatically, so nobody has to pick one first.
- **Replies in the language you spoke**, or in one you fix in Settings (Hindi, English, Bengali, Gujarati, Kannada, Malayalam, Marathi, Punjabi, Tamil, Telugu, Odia).
- **Answers from your own files.** Drop `.txt` or `.md` files into `knowledge/`; they are embedded and searched on every question.
- **Talk over it to interrupt** (barge-in), as you would with a person.
- **Type instead** when speaking isn't convenient. Typed and spoken turns share one conversation.

## How it works

```mermaid
flowchart LR
    Mic[Host microphone] --> VAD[Speech detector<br/>energy + hysteresis]
    VAD --> STT[Speech to text<br/>Sarvam Saaras v4<br/>language auto-detect]
    STT --> RAG[Search your files<br/>EmbeddingGemma 2 + ChromaDB]
    RAG --> LLM[Write the reply<br/>Sarvam-105B Conversations]
    LLM --> TTS[Make the voice<br/>Sarvam Bulbul v4 Flash]
    TTS --> Speaker[Speaker]
    Speaker -. echo-aware barge-in .-> VAD
    Pipeline((Pipeline)) <-->|WebSocket events| Browser[Browser UI]
```

The pipeline runs on the computer with the microphone. The browser only shows state and sends typed questions; it never uses its own mic.

## Measured

Live calls on a home connection in India, December 2026:

| Step | Time |
|---|---|
| Speech to text (Saaras v4) | 0.55 s |
| Search your files | 0.11 s |
| Write the reply (Sarvam-105B) | 0.30–0.59 s |
| Make the voice (Bulbul v4 Flash) | 0.84 s |
| **End of question to first sound** | **about 1.7–2 s** |

The last row runs from the moment the question is closed (after the 800 ms pause that ends it) to the first sound, including 150 ms of silence the player adds so Windows doesn't clip the first word. The rows are typical values from different turns, so they don't add up exactly.

146 automated tests cover the pipeline, barge-in, the four Sarvam services, the WebSocket API, retrieval and language handling (`pip install -r requirements-dev.txt`, then `pytest`).

## Design decisions

- **One provider for the whole voice loop.** Speech to text, embeddings, the language model and the voice all come from Sarvam, which is built for Indian languages. That means one key, one bill and one place to check latency.
- **Speech detection on the raw mic signal.** Per-frame noise reduction was stripping about 85% of speech energy, so it's gone from the audio loop. It's optional now (`NOISE_SUPPRESSION=1`) and runs once per question.
- **Clicks aren't questions.** A turn needs 250 ms of frames heard as speech, not counting pauses, so a cough or a keyboard click never reaches speech-to-text. A turn closes at 30 s, so steady noise can't keep one open.
- **Hysteresis and an 800 ms pause.** Quiet syllables keep a question going once it has started, so people aren't cut off mid-sentence.
- **Echo-aware barge-in.** The bar for interrupting sits at 2.5 times the reply's own echo level, measured only once the echo is audible (the reply starts with padded silence), so it works on headphones and laptop speakers. The opening words of an interruption are kept.
- **Stop really stops.** Interrupting cancels the turn: a reply still being written never reaches the screen, the speaker or the conversation history, and the next question can start straight away.
- **The reply language is restated in the latest turn.** The model tends to follow the user's script over the system prompt; repeating the instruction per request fixed that without polluting history.
- **One status indicator.** The UI shows every state with a single ink line (listening, hearing, thinking, speaking, muted, failed, disconnected) instead of a dashboard of badges.

## Run it

Needs Python 3.11 and a Sarvam API key (https://dashboard.sarvam.ai). If indexing logs a 404 from `/v2/embeddings`, your Sarvam account may need access to `embeddinggemma-2` enabled; ask Sarvam. The assistant still answers, without your documents.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then put your SARVAM_API_KEY in .env
python main.py server         # web UI at http://localhost:8000
```

`python main.py cli` runs the same pipeline in the terminal.

Optional settings in `.env`:

| Variable | What it does |
|---|---|
| `SARVAM_TTS_SPEAKER` | A Bulbul voice persona; empty uses the model default. |
| `MIC_DEVICE` | Which microphone to listen on: a device number or name from `python -m sounddevice`; empty uses the Windows default. Set this if the default input is an empty headphone jack. |
| `VAD_THRESHOLD` | Speech detector sensitivity (RMS, default `0.008`). Raise it if background noise triggers it; lower it if quiet speech is missed. |
| `NOISE_SUPPRESSION` | `1` runs noise reduction on each question before it is transcribed. Off by default: Saaras handles room noise well, and reduction costs CPU. |

## Privacy and security

- The server listens on `127.0.0.1` only. It rejects requests whose Host isn't `127.0.0.1` or `localhost` (DNS rebinding), the WebSocket refuses browser connections from other sites (origin allowlist), and hidden files are never served.
- Sent to Sarvam's API to be processed: your audio, transcripts and replies, and the text of the files in `knowledge/` (all of it when it's indexed, and the matching passages with each question). Don't put anything there you wouldn't send to Sarvam. Nothing else leaves the machine except font files the browser loads from Google Fonts.
- API keys live in `.env`, which is git-ignored. Never commit it.

## Project layout

```
main.py                 entry point (server or cli)
src/core/pipeline.py    the voice loop: detect, transcribe, search, reply, speak, barge-in
src/services/           Sarvam STT, LLM, TTS and embeddings; VAD; audio capture; RAG
src/api/                FastAPI app, WebSocket events, and the web UI in static/
knowledge/              documents the assistant answers from
tests/                  pytest suite
```
