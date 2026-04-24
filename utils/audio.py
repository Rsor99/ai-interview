import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import os
import time as time_module
import threading

AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "audio")
SAMPLE_RATE = 16000

_stop_event = threading.Event()
_chunks = []


def start_recording():
    global _stop_event, _chunks
    _stop_event = threading.Event()
    _chunks = []

    def callback(indata, frames, t, status):
        _chunks.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        _stop_event.wait()

    if not _chunks:
        return None

    audio = np.concatenate(_chunks, axis=0)
    os.makedirs(AUDIO_DIR, exist_ok=True)
    file_path = os.path.join(AUDIO_DIR, f"recording_{int(time_module.time())}.wav")
    write(file_path, SAMPLE_RATE, audio)
    return file_path


def stop_recording():
    _stop_event.set()
