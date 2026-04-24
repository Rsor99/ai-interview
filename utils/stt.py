import time
import threading
import numpy as np
from faster_whisper import WhisperModel
from rapidfuzz import process, fuzz

# Interview mode — small model for accuracy
_model      = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
_whisper_lock = threading.Lock()

# Real-time mode — base model (better accuracy than tiny, still ~10x real-time on CPU)
_rt_model      = WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
_rt_model_lock = threading.Lock()

# ─────────────────────────────────────────────
# Per-role STT config — edit here to tune
# ─────────────────────────────────────────────
ROLE_STT_CONFIG = {
    "interview": {
        "corrections":    True,   # apply CORRECTIONS dict (known Whisper quirks)
        "fuzzy_phrases":  True,   # fuzzy-match multi-word tech phrases
        "fuzzy_words":    True,   # fuzzy-match single tech words
    },
    "deep_interview": {
        "corrections":    True,
        "fuzzy_phrases":  True,
        "fuzzy_words":    True,
    },
    "english_tutor": {
        "corrections":    False,
        "fuzzy_phrases":  False,
        "fuzzy_words":    False,
    },
    "friend": {
        "corrections":    False,
        "fuzzy_phrases":  False,
        "fuzzy_words":    False,
    },
}

_DEFAULT_CONFIG = ROLE_STT_CONFIG["interview"]

# ─────────────────────────────────────────────
# Tech term lists
# ─────────────────────────────────────────────
TECH_TERMS = [
    "dot net", "asp dot net", "next js",
    "react", "angular", "redis", "rabbit mq", "kafka",
    "sql", "mysql", "postgres", "mongodb",
    "cqrs", "mediatr", "xunit", "linq",
    "async", "await", "api", "http", "https",
    "cache", "endpoint", "database", "ef core",
    "ioc", "di", "gc",
]

# Known Whisper misrecognitions that fuzzy matching can't reliably catch
CORRECTIONS = {
    "rapid m kill": "rabbit mq",
    "rapid mq":     "rabbit mq",
    "rapid m q":    "rabbit mq",
    "rabbit m kill":"rabbit mq",
    "rabbit m q":   "rabbit mq",
    "rabbit m cute":"rabbit mq",
    "c q r s":      "cqrs",
    "media tr":     "mediatr",
    "x unit":       "xunit",
    "i o c":        "ioc",
    "next dot js":  "next js",
    "post gres":    "postgres",
    "post grass":   "postgres",
    "post gress":   "postgres",
    "my sequel":    "mysql",
    "re dis":       "redis",
    "red is":       "redis",
}

PHRASES = [
    "dot net", "asp dot net", "next js", "rabbit mq",
    "entity framework", "azure service bus", "outbox pattern",
    "dependency injection", "configure await", "dead letter", "ef core",
]

_SINGLE_WORD_TERMS = [t for t in TECH_TERMS if " " not in t]

# ─────────────────────────────────────────────
# Fix functions
# ─────────────────────────────────────────────
def _apply_corrections(text: str) -> str:
    for wrong, correct in CORRECTIONS.items():
        text = text.replace(wrong, correct)
    return text


def fuzzy_fix_word(word: str) -> str:
    if len(word) < 3:
        return word
    result = process.extractOne(word, _SINGLE_WORD_TERMS, scorer=fuzz.ratio)
    if result and result[1] > 85:
        return result[0]
    return word


def fuzzy_fix_phrase(text: str) -> str:
    words = text.split()
    for phrase in PHRASES:
        phrase_words = phrase.split()
        phrase_len = len(phrase_words)
        for window in range(phrase_len, phrase_len + 4):
            i = 0
            while i <= len(words) - window:
                chunk = " ".join(words[i:i + window])
                if fuzz.ratio(chunk, phrase) > 80:
                    words[i:i + window] = phrase_words
                    i += len(phrase_words)
                else:
                    i += 1
    return " ".join(words)


# ─────────────────────────────────────────────
# Main normalize — driven by config
# ─────────────────────────────────────────────
def normalize_text(text: str, config: dict = None) -> str:
    if config is None:
        config = _DEFAULT_CONFIG
    text = text.lower()
    if config.get("corrections"):
        text = _apply_corrections(text)
    if config.get("fuzzy_phrases"):
        text = fuzzy_fix_phrase(text)
    if config.get("fuzzy_words"):
        words = text.split()
        text = " ".join(fuzzy_fix_word(w) for w in words)
    return text


def _run_whisper(file_path: str) -> str:
    with _whisper_lock:
        segments, _ = _model.transcribe(
            file_path,
            language="en",
            beam_size=2,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300),
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(segment.text.strip() for segment in segments)


def transcribe_pcm(audio: np.ndarray, initial_prompt: str = "") -> str:
    """
    Transcribe a raw 16 kHz f32 numpy array for real-time use.
    Uses the tiny model (separate lock — runs concurrently with file transcription).

    Fixes applied:
    1. RMS energy gate   — skip Whisper entirely if audio is silence
    2. no_speech_prob    — discard segments Whisper thinks are not speech
    3. initial_prompt    — pass last committed sentence for consistency
    4. temperature=0     — deterministic, fewer hallucinations
    """
    # 1. RMS energy gate — cheapest check, eliminates most silence hallucinations
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 0.008:
        return ""

    with _rt_model_lock:
        segments, _ = _rt_model.transcribe(
            audio,
            language="en",
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=200),
            without_timestamps=True,
            condition_on_previous_text=bool(initial_prompt),
            initial_prompt=initial_prompt if initial_prompt else None,
        )
        # 2. no_speech_prob filter — drop segments Whisper marks as non-speech
        return " ".join(
            s.text.strip() for s in segments if s.no_speech_prob < 0.6
        ).strip()


def transcribe(file_path: str, role: str = "interview") -> str:
    config = ROLE_STT_CONFIG.get(role, _DEFAULT_CONFIG)
    return normalize_text(_run_whisper(file_path), config)


def transcribe_debug(file_path: str, role: str = "interview") -> dict:
    config = ROLE_STT_CONFIG.get(role, _DEFAULT_CONFIG)
    t0 = time.perf_counter()
    raw = _run_whisper(file_path)
    t1 = time.perf_counter()
    normalized = normalize_text(raw, config)
    t2 = time.perf_counter()
    return {
        "raw": raw,
        "normalized": normalized,
        "whisper_ms": round((t1 - t0) * 1000),
        "normalize_ms": round((t2 - t1) * 1000),
    }
