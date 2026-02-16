"""
Text-to-speech vocal engines.

Each engine converts text -> numpy audio array.  The modular design lets you
swap engines without touching the rest of the pipeline.

Supported back-ends (in preference order):

  * **bark**     - Suno Bark generative text-to-audio (local, expressive,
    produces natural breathing/hesitations/artifacts — best for art music)
  * **chatterbox** - Resemble Chatterbox TTS (local, zero-shot voice cloning,
    paralinguistic tags like ``[laugh]``, ``[cough]``)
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
import re
import tempfile
from abc import ABC, abstractmethod

import numpy as np
from scipy.signal import resample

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
#  Bark — Suno generative text-to-audio (expressive, local)
# ========================================================================= #


class BarkEngine(VocalEngine):
    """Suno Bark — generative text-to-audio model.

    Unlike conventional TTS, Bark generates audio *directly* from text without
    a phoneme intermediary.  This means it naturally produces breathing,
    hesitations, and vocal artifacts — the "slightly uncanny" quality ideal
    for Headache-style spoken word.

    Supports inline emotion tags: ``[sad]``, ``[laughs]``, ``[sighs]``.

    Install: ``pip install git+https://github.com/suno-ai/bark.git``

    On Apple Silicon, set ``SUNO_ENABLE_MPS=True`` in environment for GPU
    acceleration (experimental).  Falls back to CPU if MPS is unavailable.
    """

    prefers_verse_level = True  # generative model handles full text better

    # Bark native sample rate
    _BARK_SR = 24_000

    def __init__(
        self,
        speaker: str = "v2/en_speaker_6",
        use_small_models: bool = False,
    ) -> None:
        self.speaker = speaker
        self.use_small_models = use_small_models
        self._loaded = False

    def _ensure_loaded(self) -> None:
        """Lazy-load Bark models on first use."""
        if self._loaded:
            return

        from bark import preload_models  # type: ignore[import-untyped]

        # Configure environment for Apple Silicon if available
        os.environ.setdefault("SUNO_ENABLE_MPS", "True")
        os.environ.setdefault("SUNO_OFFLOAD_CPU", "True")

        if self.use_small_models:
            os.environ["SUNO_USE_SMALL_MODELS"] = "True"

        preload_models()
        self._loaded = True

    def synthesise(self, text: str) -> np.ndarray:
        from bark import generate_audio  # type: ignore[import-untyped]

        self._ensure_loaded()

        audio = generate_audio(
            text,
            history_prompt=self.speaker,
        )

        # Bark outputs at 24kHz — resample to project sample rate
        if self._BARK_SR != SAMPLE_RATE:
            n_out = int(len(audio) * SAMPLE_RATE / self._BARK_SR)
            audio = resample(audio, n_out)

        return audio.astype(np.float64)


# ========================================================================= #
#  Chatterbox — Resemble AI voice cloning TTS (local)
# ========================================================================= #


class ChatterboxEngine(VocalEngine):
    """Resemble Chatterbox — zero-shot voice cloning TTS.

    Clones a voice from a short reference audio clip (~10s WAV) and can
    generate speech in that voice.  Supports paralinguistic tags like
    ``[laugh]``, ``[cough]``, ``[chuckle]`` for natural expressiveness.

    Install: ``pip install chatterbox-tts``

    On Apple Silicon, uses MPS backend with automatic torch.load patching.
    """

    prefers_verse_level = True

    def __init__(
        self,
        voice_reference_path: str | None = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
    ) -> None:
        self.voice_reference_path = voice_reference_path
        self.exaggeration = exaggeration
        self.cfg_weight = cfg_weight
        self._model = None
        self._device: str | None = None

    def _ensure_loaded(self) -> None:
        """Lazy-load the Chatterbox model."""
        if self._model is not None:
            return

        import torch

        # Device selection: MPS (Apple Silicon) > CUDA > CPU
        if torch.backends.mps.is_available():
            self._device = "mps"
        elif torch.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"

        # Monkey-patch torch.load for CUDA->MPS/CPU weight mapping
        if self._device != "cuda":
            _original_load = torch.load

            def _patched_load(*args, **kwargs):
                if "map_location" not in kwargs:
                    kwargs["map_location"] = torch.device(self._device)
                return _original_load(*args, **kwargs)

            torch.load = _patched_load

        from chatterbox.tts import ChatterboxTTS  # type: ignore[import-untyped]

        self._model = ChatterboxTTS.from_pretrained(device=self._device)

    def synthesise(self, text: str) -> np.ndarray:
        self._ensure_loaded()

        kwargs = {
            "exaggeration": self.exaggeration,
            "cfg_weight": self.cfg_weight,
        }
        if self.voice_reference_path:
            kwargs["audio_prompt_path"] = self.voice_reference_path

        wav = self._model.generate(text, **kwargs)

        # Convert torch tensor to numpy
        audio = wav.squeeze().cpu().numpy().astype(np.float64)

        # Resample from model SR to project SR if needed
        model_sr = getattr(self._model, "sr", 24_000)
        if model_sr != SAMPLE_RATE:
            n_out = int(len(audio) * SAMPLE_RATE / model_sr)
            audio = resample(audio, n_out)

        return audio


# ========================================================================= #
#  Edge TTS — Microsoft Neural TTS (free, high-quality, British voices)
# ========================================================================= #


class EdgeTTSEngine(VocalEngine):
    """Microsoft Edge Neural TTS via the ``edge-tts`` package.

    Free, no API key needed.  Supports HD voices with automatic emotion
    detection from text sentiment --- ideal for expressive, cynical, venting
    spoken-word lyrics.

    Default voice: ``en-GB-RyanNeural`` (British male, natural intonation,
    auto-adjusts tone to text emotion).

    Note: the ``edge-tts`` library builds its own SSML internally and
    XML-escapes the text parameter, so we cannot inject raw SSML tags.
    Instead we use punctuation-level text manipulation to coax more
    expressive prosody out of the neural model.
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

    @staticmethod
    def _prepare_text(text: str) -> str:
        """Massage text for more expressive Edge TTS delivery.

        Uses punctuation cues that the neural model naturally responds to:
        - Ellipses get an extra full stop to lengthen the pause
        - Double-dashes become ellipses (longer hesitation than a dash)
        - Newlines become sentence breaks so the model resets prosody
        """
        out = text

        # Double-dash -> ellipsis (natural hesitation)
        out = re.sub(r"\s*--\s*", "... ", out)

        # Ensure ellipses have spacing so model treats them as pauses
        out = re.sub(r"\.\.\.(?!\s)", "... ", out)

        # Turn bare newlines into sentence-ending periods if missing
        lines = out.split("\n")
        processed = []
        for line in lines:
            line = line.strip()
            if line and line[-1] not in ".!?…":
                line += "."
            processed.append(line)
        out = "\n".join(processed)

        return out

    def synthesise(self, text: str) -> np.ndarray:
        import edge_tts
        from pydub import AudioSegment

        prepared = self._prepare_text(text)

        async def _generate() -> bytes:
            communicate = edge_tts.Communicate(
                text=prepared,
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
_FALLBACK_CHAIN = ["bark", "chatterbox", "edge-tts", "piper", "gtts", "pyttsx3", "silent"]


def get_vocal_engine(name: str = "edge-tts", **kwargs) -> VocalEngine:
    """Instantiate a vocal engine by name.

    Fallback chain: bark -> chatterbox -> edge-tts -> piper -> gtts -> pyttsx3 -> silent.
    Each engine is tried in order; if unavailable, the next is attempted.
    """
    if name == "bark":
        try:
            import bark  # noqa: F401  # type: ignore[import-untyped]

            return BarkEngine(**kwargs)
        except ImportError:
            print("[vocals] bark not installed -- falling back to chatterbox")
            name = "chatterbox"

    if name == "chatterbox":
        try:
            from chatterbox.tts import ChatterboxTTS  # noqa: F401  # type: ignore[import-untyped]

            return ChatterboxEngine(**kwargs)
        except ImportError:
            print("[vocals] chatterbox-tts not installed -- falling back to edge-tts")
            name = "edge-tts"

    if name == "edge-tts":
        try:
            import edge_tts  # noqa: F401

            return EdgeTTSEngine(**kwargs)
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
