# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the App

```bash
# Start the web server (all features — recommended)
cd ai-interview
source venv/bin/activate
python app.py          # runs on http://localhost:5001

# CLI-only mode (no web UI, terminal loop)
python main.py
```

The app requires `ANTHROPIC_API_KEY` in `ai-interview/.env`.

## Architecture

There are **two entry points** with different scopes:

- **`main.py`** — original CLI prototype. Fixed 10s recording loop, single `interview` role only, no web UI. Imports a `record_audio()` function that no longer exists in `utils/audio.py` (legacy, broken).
- **`app.py`** — the real app. Flask + Flask-SocketIO server exposing a full web UI.

### Request/response flow (`app.py`)

```
Browser  →  POST /greet      → init conversation + LLM first message + TTS
         →  POST /start      → start mic recording (background thread)
         →  POST /stop       → stop mic, transcribe WAV, LLM correction, return text
         →  POST /respond    → LLM reply + TTS (after user text is confirmed)
         →  POST /suggest    → generate a suggested answer + TTS
         →  POST /review     → LLM reviews last answer
         →  POST /assessment → pass/fail evaluation with scoring
         →  POST /reset      → wipe conversation
```

### Real-time transcription (`/realtime`)

Uses WebSocket (Socket.IO) for streaming ASR:

```
Browser mic → AudioWorklet (PCM f32 16kHz) → socket "rt_pcm" →
  RollingBuffer (3s ring, 800ms window, 200ms step) →
  transcribe_pcm() (faster-whisper, beam_size=1) →
  socket "rt_transcript" → browser accumulates text
```

The `RollingBuffer` in `app.py` handles overlap — every 200ms it emits the last 800ms to Whisper. The browser-side `mergeTranscript()` deduplicates overlapping words so text grows continuously rather than jumping.

### Conversation roles

Four roles are defined in `ROLES` dict in `app.py`. Each maps to a prompt file in `prompts/`:

| Role | Prompt file | Special behaviour |
|------|-------------|-------------------|
| `interview` | `interview.md` | LLM correction pass after Whisper |
| `deep_interview` | `deep_interview.md` | Ordered question set from `prompts/deep_interview_questions.json` |
| `english_tutor` | `english_tutor.md` | No fuzzy/correction post-processing |
| `friend` | `friend.md` | No fuzzy/correction post-processing |

### Utils

- **`utils/stt.py`** — faster-whisper wrapper. `transcribe()` for WAV files (with full normalization), `transcribe_pcm()` for raw numpy arrays (minimal params, low latency). `ROLE_STT_CONFIG` controls which post-processing passes run per role. Add new Whisper misrecognitions to the `CORRECTIONS` dict.
- **`utils/llm.py`** — Anthropic Claude (default) or Ollama. Switch with `PROVIDER = "claude" | "ollama"`. `correct_transcription()` uses `claude-haiku` for a cheap word-fix pass. `generate_response()` uses `claude-sonnet-4-6`.
- **`utils/tts.py`** — Piper TTS (local ONNX). Voice files live in `voices/`. Change `_MODEL_PATH` to swap voice. TTS runs synchronously and blocks until audio finishes playing.
- **`utils/audio.py`** — sounddevice mic capture to WAV. Used only by the `/start`+`/stop` HTTP endpoints; the `/realtime` endpoint bypasses this entirely (browser sends PCM via WebSocket).

## Key Configuration Points

- **Switch LLM backend**: set `PROVIDER` in `utils/llm.py` to `"ollama"` for local inference.
- **Switch TTS voice**: change `_MODEL_PATH` in `utils/tts.py`. Available voices in `voices/`.
- **Whisper model size**: `WhisperModel("small", ...)` in `utils/stt.py`. Options: `tiny`, `base`, `small`, `medium`.
- **Add STT corrections**: append to `CORRECTIONS` dict in `utils/stt.py`.
- **Deep interview questions**: edit `prompts/deep_interview_questions.json`.

## Pages

- `/` — main interview UI
- `/debug` — STT debug tool (compare raw vs normalized Whisper output)
