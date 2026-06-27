"""
Text-to-speech vocal engines.

Each engine converts text -> numpy audio array.  The modular design lets you
swap engines without touching the rest of the pipeline.

Supported back-ends (in preference order):

  * **edge-tts** - Microsoft Edge Neural TTS (free, needs internet, most
    natural — supports British HD voices with emotion auto-detection)
  * **piper**    - Piper offline neural TTS (no internet, good quality,
    runs locally via ``piper-tts`` package)
  * **gtts**     - Google Translate TTS (free, needs internet, robotic)
  * **pyttsx3**  - Offline system TTS (very robotic)
  * **silent**   - No vocals, returns silence (for instrumental-only tracks)

Each engine also declares ``prefers_verse_level = True/False`` so the
pipeline knows whether to send full verses (better for neural TTS that
handles cross-sentence prosody) or split into sentences first.
"""

from __future__ import annotations

import asyncio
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

    # If True, the pipeline sends full verse text (better cross-sentence
    # prosody).  If False, it splits into sentences and sends each one.
    prefers_verse_level: bool = False

    @abstractmethod
    def synthesise(self, text: str) -> np.ndarray:
        """Return a mono float64 numpy array of spoken *text* at ``SAMPLE_RATE``."""
        ...


# ========================================================================= #
#  Edge TTS — Microsoft Neural TTS (free, high-quality, British voices)
# ========================================================================= #


class EdgeTTSEngine(VocalEngine):
    """Microsoft Edge Neural TTS via the ``edge-tts`` package.

    Free, no API key needed.  Supports HD voices with automatic emotion
    detection from text sentiment — ideal for expressive, cynical, venting
    spoken-word lyrics.

    Default voice: ``en-GB-RyanNeural`` (British male, natural intonation,
    auto-adjusts tone to text emotion).
    """

    prefers_verse_level = True  # neural TTS handles cross-sentence prosody

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        rate: str = "-8%",
        pitch: str = "-5Hz",
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch

    def synthesise(self, text: str) -> np.ndarray:
        import edge_tts
        from pydub import AudioSegment

        async def _generate() -> bytes:
            communicate = edge_tts.Communicate(
                text=text,
                voice=self.voice,
                rate=self.rate,
                pitch=self.pitch,
            )
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
                tmp_path = fp.name
            try:
                await communicate.save(tmp_path)
                with open(tmp_path, "rb") as f:
                    return f.read()
            finally:
                os.unlink(tmp_path)

        # Run the async edge-tts in a sync context
        mp3_data = _run_async(_generate())

        # Convert MP3 bytes to numpy
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
            fp.write(mp3_data)
            tmp_path = fp.name
        try:
            seg = AudioSegment.from_mp3(tmp_path)
            seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
            samples = np.array(seg.get_array_of_samples(), dtype=np.float64) / 32768.0
            return samples
        finally:
            os.unlink(tmp_path)


# ========================================================================= #
#  Piper TTS — Offline neural TTS
# ========================================================================= #


class PiperTTSEngine(VocalEngine):
    """Piper neural TTS — fast, fully offline, good quality.

    Uses VITS models.  Default: ``en_GB-aru-medium`` (British male).
    Requires the ``piper-tts`` package and will auto-download the model
    on first use.
    """

    prefers_verse_level = True  # neural TTS handles cross-sentence prosody

    def __init__(
        self,
        model: str = "en_GB-aru-medium",
        speaker: int | None = None,
        length_scale: float = 1.1,
    ) -> None:
        self.model = model
        self.speaker = speaker
        self.length_scale = length_scale
        self._piper = None

    def _get_piper(self):
        """Lazy-init the Piper voice (downloads model on first use)."""
        if self._piper is None:
            from piper import PiperVoice  # type: ignore[import-untyped]

            self._piper = PiperVoice.load(self.model, download=True)
        return self._piper

    def synthesise(self, text: str) -> np.ndarray:
        import wave

        piper = self._get_piper()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            tmp_path = fp.name

        try:
            with wave.open(tmp_path, "wb") as wav_file:
                piper.synthesize(
                    text,
                    wav_file,
                    speaker_id=self.speaker,
                    length_scale=self.length_scale,
                )

            from pydub import AudioSegment

            seg = AudioSegment.from_wav(tmp_path)
            seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
            samples = np.array(seg.get_array_of_samples(), dtype=np.float64) / 32768.0
            return samples
        finally:
            os.unlink(tmp_path)


# ========================================================================= #
#  Google TTS (gTTS) — legacy fallback
# ========================================================================= #


class GttsTTS(VocalEngine):
    """Google Translate TTS — free, requires internet.

    Note: ``slow=False`` is now the default.  The old ``slow=True`` mode
    produces unnaturally flat prosody (language-learner mode) which makes
    downstream humanisation much harder.
    """

    prefers_verse_level = False  # gTTS prosody is flat; sentence-level helps

    def __init__(self, lang: str = "en", slow: bool = False) -> None:
        self.lang = lang
        self.slow = slow

    def synthesise(self, text: str) -> np.ndarray:
        from gtts import gTTS
        from pydub import AudioSegment

        tts = gTTS(text=text, lang=self.lang, slow=self.slow)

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
    """Offline TTS using the OS speech engine (very robotic)."""

    prefers_verse_level = False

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

    prefers_verse_level = True

    def synthesise(self, text: str) -> np.ndarray:
        return np.zeros(SAMPLE_RATE, dtype=np.float64)


# ========================================================================= #
#  Async helper
# ========================================================================= #


def _run_async(coro):
    """Run an async coroutine from sync code, handling existing event loops."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # We're inside an existing event loop (e.g. Jupyter).
        # Use nest_asyncio or create a new thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, coro).result()
    else:
        return asyncio.run(coro)


# ========================================================================= #
#  Factory
# ========================================================================= #

# Fallback chain order (configurable via engine name)
_FALLBACK_CHAIN = ["edge-tts", "piper", "gtts", "pyttsx3", "silent"]


def get_vocal_engine(
    name: str = "edge-tts",
    voice: str | None = None,
    rate: str | None = None,
    **kwargs,
) -> VocalEngine:
    """Instantiate a vocal engine by name.

    Fallback chain: edge-tts -> piper -> gtts -> pyttsx3 -> silent.
    Each engine is tried in order; if unavailable, the next is attempted.

    *voice*/*rate* apply only to edge-tts (other engines ignore them, so they
    never crash when Watts mode falls back).
    """
    if name == "edge-tts":
        try:
            import edge_tts  # noqa: F401

            edge_kwargs = dict(kwargs)
            if voice:
                edge_kwargs["voice"] = voice
            if rate:
                edge_kwargs["rate"] = rate
            return EdgeTTSEngine(**edge_kwargs)
        except ImportError:
            print("[vocals] edge-tts not installed -- falling back to piper")
            name = "piper"

    if name == "piper":
        try:
            from piper import PiperVoice  # noqa: F401  # type: ignore[import-untyped]

            return PiperTTSEngine(**kwargs)
        except ImportError:
            print("[vocals] piper-tts not installed -- falling back to gTTS")
            name = "gtts"

    if name == "gtts":
        try:
            from gtts import gTTS  # noqa: F401

            return GttsTTS(**kwargs)
        except ImportError:
            print("[vocals] gTTS not installed -- falling back to pyttsx3")
            name = "pyttsx3"

    if name == "pyttsx3":
        try:
            import pyttsx3  # noqa: F401

            return Pyttsx3TTS(**kwargs)
        except (ImportError, Exception) as exc:
            print(f"[vocals] pyttsx3 unavailable ({exc}) -- instrumental mode")
            name = "silent"

    if name == "silent":
        return SilentEngine()

    raise ValueError(f"Unknown vocal engine: {name!r}")
