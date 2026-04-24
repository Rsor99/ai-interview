import io
import os
import re
import wave
import numpy as np
import sounddevice as sd
from piper import PiperVoice
from huggingface_hub import hf_hub_download

_MODEL_PATH = "voices/en_US-ryan-high.onnx"

# HuggingFace repo info for auto-download
_HF_REPO   = "rhasspy/piper-voices"
_HF_FILES  = {
    "voices/en_US-ryan-high.onnx":      "en/en_US/ryan/high/en_US-ryan-high.onnx",
    "voices/en_US-ryan-high.onnx.json": "en/en_US/ryan/high/en_US-ryan-high.onnx.json",
}

def _ensure_voice():
    os.makedirs("voices", exist_ok=True)
    for local_path, hf_path in _HF_FILES.items():
        if not os.path.exists(local_path):
            print(f"Downloading voice model: {local_path} ...")
            downloaded = hf_hub_download(repo_id=_HF_REPO, filename=hf_path)
            os.replace(downloaded, local_path)
            print("Done.")

_ensure_voice()
_voice = PiperVoice.load(_MODEL_PATH)



def normalize_for_tts(text: str) -> str:
    # tech terms
    text = text.replace("ASP.NET", "asp dot net")
    text = text.replace(".NET", "dot net")
    text = text.replace("C#", "C sharp")
    text = text.replace("c#", "C sharp")
    # keep only English letters, digits, spaces, and . , ?
    text = re.sub(r"[^a-zA-Z0-9 .,?]", " ", text)
    # collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def cancel_tts() -> None:
    sd.stop()


def speak(text: str) -> None:
    text = normalize_for_tts(text)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        _voice.synthesize_wav(text, wav_file)

    buf.seek(0)
    with wave.open(buf, "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    audio = np.frombuffer(frames, dtype=np.int16)
    # pad 300ms of silence so the last word isn't cut off
    padding = np.zeros(int(sample_rate * 0.3), dtype=np.int16)
    audio = np.concatenate([audio, padding])
    sd.play(audio, samplerate=sample_rate)
    sd.wait()
