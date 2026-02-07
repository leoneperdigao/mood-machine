"""
Text-to-speech vocal engines.

Each engine converts text → numpy audio array.  The modular design lets you
swap engines without touching the rest of the pipeline.

Supported back-ends:
  * **gtts**     – Google TTS (free, needs internet, natural-sounding)
  * **pyttsx3**  – Offline system TTS (robotic — fits the Headache aesthetic)
  * **silent**   – No vocals, returns silence (for instrumental-only tracks)
"""

from __future__ import annotations

import io
import os
import tempfile
from abc import ABC, abstractmethod

import numpy as np

from mood_machine.synth.core import SAMPLE_RATE


# ========================================================================= #
#  Base class
# ========================================================================= #


class VocalEngine(ABC):
    """Interface that every TTS back-end must implement."""

    @abstractmethod
    def synthesise(self, text: str) -> np.ndarray:
        """Return a mono float64 numpy array of spoken *text* at ``SAMPLE_RATE``."""
        ...


# ========================================================================= #
#  Google TTS (gTTS)
# ========================================================================= #


class GttsTTS(VocalEngine):
    """Google Translate TTS — free, requires internet."""

    def __init__(self, lang: str = "en", slow: bool = True) -> None:
        self.lang = lang
        self.slow = slow

    def synthesise(self, text: str) -> np.ndarray:
        from gtts import gTTS
        from pydub import AudioSegment

        tts = gTTS(text=text, lang=self.lang, slow=self.slow)

        # gTTS writes MP3; convert to numpy via pydub
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
            tmp_path = fp.name
        try:
            tts.save(tmp_path)
            seg = AudioSegment.from_mp3(tmp_path)
            seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
            samples = np.array(seg.get_array_of_samples(), dtype=np.float64) / 32768.0
            return samples
        finally:
            os.unlink(tmp_path)


# ========================================================================= #
#  pyttsx3 — offline / system TTS
# ========================================================================= #


class Pyttsx3TTS(VocalEngine):
    """Offline TTS using the OS speech engine (more robotic = on-brand)."""

    def __init__(self, rate: int = 130) -> None:
        self.rate = rate

    def synthesise(self, text: str) -> np.ndarray:
        import pyttsx3
        from pydub import AudioSegment

        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            tmp_path = fp.name
        try:
            engine.save_to_file(text, tmp_path)
            engine.runAndWait()
            seg = AudioSegment.from_wav(tmp_path)
            seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
            samples = np.array(seg.get_array_of_samples(), dtype=np.float64) / 32768.0
            return samples
        finally:
            os.unlink(tmp_path)


# ========================================================================= #
#  Silent engine (instrumental mode)
# ========================================================================= #


class SilentEngine(VocalEngine):
    """Returns silence — used for instrumental-only renders."""

    def synthesise(self, text: str) -> np.ndarray:
        # ~1 second of silence as a placeholder
        return np.zeros(SAMPLE_RATE, dtype=np.float64)


# ========================================================================= #
#  Factory
# ========================================================================= #


def get_vocal_engine(name: str = "gtts", **kwargs) -> VocalEngine:
    """Instantiate a vocal engine by name.

    Falls back gracefully: gtts → pyttsx3 → silent.
    """
    if name == "gtts":
        try:
            from gtts import gTTS  # noqa: F401
            return GttsTTS(**kwargs)
        except ImportError:
            print("[vocals] gTTS not installed — falling back to pyttsx3")
            name = "pyttsx3"

    if name == "pyttsx3":
        try:
            import pyttsx3  # noqa: F401
            return Pyttsx3TTS(**kwargs)
        except (ImportError, Exception) as exc:
            print(f"[vocals] pyttsx3 unavailable ({exc}) — instrumental mode")
            name = "silent"

    if name == "silent":
        return SilentEngine()

    raise ValueError(f"Unknown vocal engine: {name!r}")
