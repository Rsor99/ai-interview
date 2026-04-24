import os
import time
import requests
import anthropic

# ─────────────────────────────────────────────
# Config — change PROVIDER to switch backend
# ─────────────────────────────────────────────
PROVIDER = "claude"   # "claude" | "ollama"

# Claude (Anthropic)
CLAUDE_MODEL = "claude-sonnet-4-6"
CLAUDE_MAX_TOKENS = 400
CLAUDE_TEMPERATURE = 0.3
CLAUDE_MAX_RETRIES = 2
CLAUDE_RETRY_BASE_DELAY_SECONDS = 0.8

# Correction LLM — fast & cheap, used only for word-level STT fixes
CORRECTION_MODEL = "claude-haiku-4-5-20251001"
CORRECTION_MAX_TOKENS = 300
CORRECTION_TEMPERATURE = 0.1

# Ollama (local)
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "phi3:medium"
OLLAMA_OPTIONS = {
    "num_predict": 400,
    "temperature": 0.3,
    "top_p": 0.9,
}

# ─────────────────────────────────────────────
_claude_client = None


def _get_retryable_claude_exceptions() -> tuple[type[BaseException], ...]:
    error_names = (
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
    )
    retryable = []
    for name in error_names:
        cls = getattr(anthropic, name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            retryable.append(cls)
    return tuple(retryable)


_RETRYABLE_CLAUDE_EXCEPTIONS = _get_retryable_claude_exceptions()
_RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


def _is_retryable_claude_error(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    if _RETRYABLE_CLAUDE_EXCEPTIONS and isinstance(error, _RETRYABLE_CLAUDE_EXCEPTIONS):
        return True
    return False

def _get_claude_client():
    global _claude_client
    if _claude_client is None:
        _claude_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _claude_client


def _generate_claude(messages: list[dict]) -> str:
    system_prompt = ""
    chat_messages = []
    for msg in messages:
        if msg["role"] == "system":
            system_prompt = msg["content"]
        else:
            chat_messages.append({"role": msg["role"], "content": msg["content"]})

    for attempt in range(CLAUDE_MAX_RETRIES + 1):
        try:
            response = _get_claude_client().messages.create(
                model=CLAUDE_MODEL,
                max_tokens=CLAUDE_MAX_TOKENS,
                temperature=CLAUDE_TEMPERATURE,
                system=system_prompt,
                messages=chat_messages,
            )

            text_blocks = []
            for block in getattr(response, "content", []):
                text = getattr(block, "text", None)
                if text:
                    text_blocks.append(text)

            if text_blocks:
                return "\n".join(text_blocks).strip()

            raise RuntimeError("Claude returned an empty response.")
        except Exception as error:
            if attempt >= CLAUDE_MAX_RETRIES or not _is_retryable_claude_error(error):
                raise
            delay_seconds = CLAUDE_RETRY_BASE_DELAY_SECONDS * (2 ** attempt)
            time.sleep(delay_seconds)


def _generate_ollama(messages: list[dict]) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": OLLAMA_OPTIONS,
    }
    response = requests.post(OLLAMA_URL, json=payload)
    response.raise_for_status()
    return response.json()["message"]["content"]


def generate_response(messages: list[dict]) -> str:
    if PROVIDER == "claude":
        return _generate_claude(messages)
    return _generate_ollama(messages)


def correct_transcription(text: str, question_context: str = "") -> str:
    """
    Fix individual Whisper-misrecognized words without changing sentence structure.
    Uses a fast/cheap model. Returns corrected text only.
    If correction fails or changes are trivial, returns the original text.
    """
    if not text.strip():
        return text

    context_line = (
        f"\nThe speaker was answering this interview question: {question_context}"
        if question_context else ""
    )

    system_prompt = (
        "You are a speech-to-text correction assistant for a technical interview practice app.\n"
        "The input is a Whisper transcription that may contain misrecognized words caused by accent or pronunciation.\n"
        "Rules:\n"
        "- Fix ONLY individual words that are clearly a Whisper mishearing (e.g. tech terms, proper nouns).\n"
        "- Do NOT rephrase, reorder, or restructure any part of the sentence.\n"
        "- Do NOT add or remove words unless a word is clearly a transcription artifact.\n"
        "- Keep all filler words (um, uh, like, so) as-is.\n"
        "- Return ONLY the corrected sentence. No explanation, no quotes, no prefix."
        + context_line
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]

    if PROVIDER == "ollama":
        # Reuse Ollama with same model — correction is fast enough
        try:
            return _generate_ollama(messages)
        except Exception:
            return text

    # Claude path — use haiku for speed
    try:
        client = _get_claude_client()
        response = client.messages.create(
            model=CORRECTION_MODEL,
            max_tokens=CORRECTION_MAX_TOKENS,
            temperature=CORRECTION_TEMPERATURE,
            system=system_prompt,
            messages=[{"role": "user", "content": text}],
        )
        blocks = [getattr(b, "text", None) for b in getattr(response, "content", [])]
        corrected = "\n".join(b for b in blocks if b).strip()
        return corrected if corrected else text
    except Exception:
        return text
